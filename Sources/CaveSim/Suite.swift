// Experiment suites: several experiment parts, each run on a family of worlds (prereg.md
// "Scale-out": an isolated and a concurrent part on WildTrack with N = 4, 5, 6, 7 devices).
//
//   {"name": "e2_scale",
//    "worlds": {"4": "data/wildtrack/world.json", "5": "data/wildtrack/scale/world_n5.json", …},
//    "parts": [{"name": "isolated", <experiment config>}, {"name": "concurrent", …}]}
//
// Every part runs once per world with its `inputs.world` replaced; results go to
// <out>/<part>/n<N>/, each an ordinary results folder (queries.csv, run_meta.json, …).

import CaveCore
import Foundation

public struct ExperimentSuite: Codable, Sendable {
    public var name: String
    /// number of devices N → world.json
    public var worlds: [String: String]
    public var parts: [ExperimentConfig]

    public static func load(_ url: URL) throws -> ExperimentSuite {
        let s = try JSONDecoder().decode(ExperimentSuite.self, from: Data(contentsOf: url))
        guard !s.parts.isEmpty, Set(s.parts.map(\.name)).count == s.parts.count else {
            throw CaveError.config("\(url.lastPathComponent): parts need distinct names")
        }
        for n in s.worlds.keys where Int(n) == nil { throw CaveError.config("\(url.lastPathComponent): world key \(n) is not a number") }
        return s
    }

    /// Whether a config file is a suite (its top level has `parts`) rather than one experiment.
    public static func isSuite(_ url: URL) -> Bool {
        guard let d = try? Data(contentsOf: url),
              let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return false }
        return o["parts"] != nil
    }

    /// Device counts, ascending.
    public var sizes: [Int] { worlds.keys.compactMap(Int.init).sorted() }

    public func part(_ name: String) throws -> ExperimentConfig {
        guard let p = parts.first(where: { $0.name == name }) else {
            throw CaveError.config("suite \(self.name) has no part \(name) (parts: \(parts.map(\.name).joined(separator: ", ")))")
        }
        return p
    }

    /// The part's experiment with the world of `n` devices.
    public func config(_ part: ExperimentConfig, n: Int) throws -> ExperimentConfig {
        guard let w = worlds[String(n)] else { throw CaveError.config("suite \(name) has no world with \(n) devices") }
        var c = part
        c.inputs.world = w
        c.name = "\(name)_\(part.name)_n\(n)"
        return c
    }
}

/// The prereg's check of the scale-out suite: with N = 4 every part reproduces the matching
/// cells of a reference experiment (`e2_main` for the isolated part, `e3_concurrency` for the
/// concurrent one) exactly.
public enum ScaleCheck {
    /// The reference restricted to the cells `part` covers with the reference's own world.
    /// Throws when `part` is not a sub-grid of `reference`: other inputs (apart from the world
    /// path, compared by the caller), other policies, or other fixed settings.
    public static func referenceCells(part: ExperimentConfig, reference ref: ExperimentConfig,
                                      devices: [DeviceID]) throws -> ExperimentConfig {
        func fail(_ s: String) -> CaveError { CaveError.config("part \(part.name) vs \(ref.name): \(s)") }
        func subset<T: Hashable>(_ a: [T], _ b: [T], _ what: String) throws {
            let missing = a.filter { !b.contains($0) }
            if !missing.isEmpty { throw fail("\(what) \(missing) not in the reference") }
        }
        guard part.mode == ref.mode else { throw fail("mode \(part.mode) ≠ \(ref.mode)") }
        guard ["isolated", "concurrent"].contains(part.mode) else { throw fail("mode \(part.mode) is not checked") }
        let pi = part.inputs, ri = ref.inputs
        guard pi.episodes == ri.episodes, pi.bank == ri.bank, pi.obs_model == ri.obs_model,
              pi.testbed == ri.testbed, pi.cost_init == ri.cost_init else { throw fail("inputs differ") }
        guard part.split == ref.split, part.mu == ref.mu, part.utility == ref.utility, part.alpha == ref.alpha,
              part.network == ref.network, part.max_episodes == ref.max_episodes, part.record_asks == ref.record_asks
        else { throw fail("split, μ, utility, α, network, max_episodes or record_asks differ") }
        guard part.policies == ref.policies else {
            let names = Set(part.policies.map(\.name)).symmetricDifference(ref.policies.map(\.name))
            throw fail(names.isEmpty ? "policy specs or their order differ" : "policies differ: \(names.sorted())")
        }
        try subset(part.lambdas, ref.lambdas, "λ")
        try subset(part.tmax_s, ref.tmax_s, "T_max")
        try subset(part.seeds, ref.seeds, "seeds")
        try subset(part.info, ref.info, "info")
        try subset(part.staleness_ms, ref.staleness_ms, "staleness")
        var r = ref
        r.lambdas = part.lambdas; r.tmax_s = part.tmax_s; r.seeds = part.seeds
        r.info = part.info; r.staleness_ms = part.staleness_ms
        switch part.mode {
        case "isolated":
            try subset(part.askers ?? devices, ref.askers ?? devices, "askers")
            r.askers = part.askers
        default:
            guard let pc = part.concurrency, let rc = ref.concurrency else { throw fail("concurrent mode needs `concurrency`") }
            guard pc.horizon_s == rc.horizon_s, pc.warmup_s == rc.warmup_s else { throw fail("horizon or warm-up differ") }
            let all: ([DeviceID]) -> [DeviceID] = { $0.isEmpty ? devices : $0 }
            try subset(pc.asker_sets.map(all), rc.asker_sets.map(all), "asker sets")
            try subset(pc.rate_per_s, rc.rate_per_s, "rates")
            r.concurrency = pc
        }
        r.name = ref.name
        return r
    }

    /// First line where two result files differ (nil: identical).
    public static func firstDifference(_ a: URL, _ b: URL) throws -> String? {
        let x = try String(contentsOf: a, encoding: .utf8), y = try String(contentsOf: b, encoding: .utf8)
        if x == y { return nil }
        let lx = x.split(separator: "\n", omittingEmptySubsequences: false)
        let ly = y.split(separator: "\n", omittingEmptySubsequences: false)
        for i in 0..<max(lx.count, ly.count) {
            let u = i < lx.count ? String(lx[i]) : "<end>", v = i < ly.count ? String(ly[i]) : "<end>"
            if u != v { return "\(a.lastPathComponent) line \(i + 1): \(u)  ≠  \(v)" }
        }
        return "\(a.lastPathComponent): differ"
    }

    /// Runs `part` (N = 4) and the reference cells, writes both into `dir` and compares the
    /// result files. Returns (rows, differences).
    public static func run(part: ExperimentConfig, partContext: SimContext, reference: ExperimentConfig,
                           referenceContext: SimContext, dir: URL, threads: Int) throws -> (rows: Int, diffs: [String]) {
        let cells = try referenceCells(part: part, reference: reference, devices: referenceContext.world.devices)
        let a = ExperimentRunner(cfg: part, ctx: partContext), b = ExperimentRunner(cfg: cells, ctx: referenceContext)
        a.threads = threads; b.threads = threads
        let da = dir.appendingPathComponent("scale"), db = dir.appendingPathComponent("reference")
        let n = try a.run(out: da)
        _ = try b.run(out: db)
        var files = ["queries.csv"]
        if part.record_asks { files.append("asks.csv") }
        if part.mode != "isolated" { files.append("devices.csv") }
        let diffs = try files.compactMap { try firstDifference(da.appendingPathComponent($0), db.appendingPathComponent($0)) }
        return (n, diffs)
    }
}
