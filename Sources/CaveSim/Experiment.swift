// Declarative experiment runner for Replay (E2, E3, E5, simulator validation).
//
// An experiment is a JSON file (see configs/) that names the inputs, a parameter grid and a
// list of policy specs. Modes:
//   isolated    every (episode, asker, T_max, seed) is simulated on an idle testbed; the main
//               single-asker comparison against the Bayes-optimal reference (E2).
//   sequential  one asker issues the episodes back to back (queues and heat carry over).
//   concurrent  several askers with independent Poisson arrivals (E3).
//   schedule    replays the exact arrival schedule of a real session (simulator validation).
//
// Results stream to CSV in a deterministic order regardless of the number of threads.

import CaveCore
import Foundation

public struct ExperimentConfig: Codable, Sendable {
    public struct Inputs: Codable, Sendable {
        public var episodes: String
        public var bank: String
        public var obs_model: String
        public var testbed: String
        public var world: String
        public var cost_init: String?
    }
    public struct Concurrency: Codable, Sendable {
        /// an empty set (written "all" in a config) stands for every device of the world
        public var asker_sets: [[DeviceID]]
        public var rate_per_s: [Double]
        public var horizon_s: Double = 3600
        public var warmup_s: Double = 60
        public var gap_s: Double = 1                 // sequential mode
        enum CodingKeys: String, CodingKey { case asker_sets, rate_per_s, horizon_s, warmup_s, gap_s }
        struct AskerSet: Decodable {
            var ids: [DeviceID]
            init(from d: Decoder) throws {
                let c = try d.singleValueContainer()
                if let s = try? c.decode(String.self) {
                    guard s == "all" else { throw CaveError.config("asker set \"\(s)\": use a list of ids or \"all\"") }
                    ids = []
                } else {
                    ids = try c.decode([DeviceID].self)
                    guard !ids.isEmpty else { throw CaveError.config("empty asker set: use \"all\" for every device") }
                }
            }
        }
        public init(from d: Decoder) throws {
            let c = try d.container(keyedBy: CodingKeys.self)
            asker_sets = try c.decodeIfPresent([AskerSet].self, forKey: .asker_sets)?.map(\.ids) ?? [[1]]
            rate_per_s = try c.decodeIfPresent([Double].self, forKey: .rate_per_s) ?? [0.2]
            horizon_s = try c.decodeIfPresent(Double.self, forKey: .horizon_s) ?? 3600
            warmup_s = try c.decodeIfPresent(Double.self, forKey: .warmup_s) ?? 60
            gap_s = try c.decodeIfPresent(Double.self, forKey: .gap_s) ?? 1
        }
        public func encode(to e: Encoder) throws {
            var c = e.container(keyedBy: CodingKeys.self)
            var sets = c.nestedUnkeyedContainer(forKey: .asker_sets)
            for s in asker_sets { if s.isEmpty { try sets.encode("all") } else { try sets.encode(s) } }
            try c.encode(rate_per_s, forKey: .rate_per_s); try c.encode(horizon_s, forKey: .horizon_s)
            try c.encode(warmup_s, forKey: .warmup_s); try c.encode(gap_s, forKey: .gap_s)
        }
    }
    public struct ScheduleItem: Codable, Sendable { public var asker: DeviceID; public var at_ms: Double; public var episode: Int }

    public var name: String
    public var inputs: Inputs
    public var split: String = "test"
    public var mode: String = "isolated"
    public var askers: [DeviceID]?
    public var lambdas: [Double] = [0.2]
    public var mu: Double = 0
    public var tmax_s: [Double] = [5]
    public var seeds: [UInt64] = [0]
    public var policies: [PolicySpec]
    public var info: [InfoCondition] = [.piggyback]
    public var staleness_ms: [Double] = [0]
    public var concurrency: Concurrency?
    public var schedule: [ScheduleItem]?
    public var utility: T1Utilities?
    public var alpha: Double?
    public var network: NetworkOverride?
    public var max_episodes: Int?
    public var record_asks: Bool = false

    enum CodingKeys: String, CodingKey {
        case name, inputs, split, mode, askers, lambdas, mu, tmax_s, seeds, policies, info, staleness_ms,
             concurrency, schedule, utility, alpha, network, max_episodes, record_asks
    }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        name = try c.decode(String.self, forKey: .name)
        inputs = try c.decode(Inputs.self, forKey: .inputs)
        split = try c.decodeIfPresent(String.self, forKey: .split) ?? "test"
        mode = try c.decodeIfPresent(String.self, forKey: .mode) ?? "isolated"
        askers = try c.decodeIfPresent([DeviceID].self, forKey: .askers)
        lambdas = try c.decodeIfPresent([Double].self, forKey: .lambdas) ?? [0.2]
        mu = try c.decodeIfPresent(Double.self, forKey: .mu) ?? 0
        tmax_s = try c.decodeIfPresent([Double].self, forKey: .tmax_s) ?? [5]
        seeds = try c.decodeIfPresent([UInt64].self, forKey: .seeds) ?? [0]
        policies = try c.decode([PolicySpec].self, forKey: .policies)
        info = try c.decodeIfPresent([InfoCondition].self, forKey: .info) ?? [.piggyback]
        staleness_ms = try c.decodeIfPresent([Double].self, forKey: .staleness_ms) ?? [0]
        concurrency = try c.decodeIfPresent(Concurrency.self, forKey: .concurrency)
        schedule = try c.decodeIfPresent([ScheduleItem].self, forKey: .schedule)
        utility = try c.decodeIfPresent(T1Utilities.self, forKey: .utility)
        alpha = try c.decodeIfPresent(Double.self, forKey: .alpha)
        network = try c.decodeIfPresent(NetworkOverride.self, forKey: .network)
        max_episodes = try c.decodeIfPresent(Int.self, forKey: .max_episodes)
        record_asks = try c.decodeIfPresent(Bool.self, forKey: .record_asks) ?? false
    }

    public static func load(_ url: URL) throws -> ExperimentConfig {
        try JSONDecoder().decode(ExperimentConfig.self, from: Data(contentsOf: url))
    }
}

/// Loads every input of an experiment.
public func loadContext(_ cfg: ExperimentConfig, base: URL) throws -> SimContext {
    func url(_ p: String) -> URL { p.hasPrefix("/") ? URL(fileURLWithPath: p) : base.appendingPathComponent(p) }
    let worldData = try Data(contentsOf: url(cfg.inputs.world))
    let world = try JSONDecoder().decode(World.self, from: worldData)
    var obs = try ObsModel.load(url(cfg.inputs.obs_model))
    if let a = cfg.alpha { obs = obs.with(alpha: a) }
    guard obs.zones == world.zones else { throw CaveError.config("observation model has \(obs.zones) zones, world has \(world.zones)") }
    let U = UtilityMatrix.t1(zones: world.zones, values: cfg.utility ?? T1Utilities())
    var testbed = try Testbed.load(url(cfg.inputs.testbed))
    if let n = cfg.network { testbed.network = n }
    var ci = try cfg.inputs.cost_init.map { try CostInit.load(url($0)) } ?? testbed.costInit()
    // scale-out worlds: devices marked `copy_of` get their original's profiles (prereg.md "Scale-out")
    let copies = try DeviceCopies.read(worldJSON: worldData)
    if !copies.isEmpty {
        (testbed, ci) = try expand(testbed: testbed, costInit: ci, copies: copies, world: world)
    }
    let bank = try ReplayBank.load(episodes: url(cfg.inputs.episodes), bank: url(cfg.inputs.bank), zones: world.zones)
    return SimContext(world: world, voi: VoIEngine(obs: obs, U: U), costInit: ci, testbed: testbed, bank: bank)
}

/// Testbed and calibration of a world with copies (`copies`: copy id → original id). A copy
/// must run its original's model.
public func expand(testbed: Testbed, costInit: CostInit, copies: [DeviceID: DeviceID],
                   world: World) throws -> (Testbed, CostInit) {
    for (c, o) in copies.sorted(by: { $0.key < $1.key }) {
        guard let p = testbed.device(o) else { throw CaveError.config("device \(c) copies \(o), which is not in the testbed") }
        guard world.modelOf[c] == p.model, world.modelOf[o] == p.model else {
            throw CaveError.config("device \(c) copies \(o) but runs model \(world.modelOf[c] ?? 0), not \(p.model)")
        }
    }
    let pooled = testbed.pooledMedians(copies)
    return (try testbed.withCopies(copies), try costInit.withCopies(copies, pooled: pooled))
}

/// One CSV row: experiment labels + the query record.
struct Row {
    var labels: [String]
    var rec: QueryRecord
    var lambda: Double
    var mu: Double
}

public final class ExperimentRunner: @unchecked Sendable {
    public let cfg: ExperimentConfig
    public let ctx: SimContext
    public let episodes: [Episode]
    public var threads = ProcessInfo.processInfo.activeProcessorCount
    public var progress: (@Sendable (Int, Int) -> Void)?

    public static let labelColumns = ["mode", "policy", "lambda", "mu", "tmax_s", "seed", "info", "staleness_ms",
                                      "asker_set", "rate_per_s", "warmup"]
    public static let recordColumns = ["query", "asker", "episode", "cluster", "split", "truth", "action", "action_name",
                                       "utility", "correct", "start_ms", "elapsed_ms", "bytes", "rounds",
                                       "n_P", "n_T", "n_S", "n_C", "n_Y", "timeouts", "committed_by", "net"]

    public init(cfg: ExperimentConfig, ctx: SimContext) {
        self.cfg = cfg; self.ctx = ctx
        var eps = ctx.bank.episodes.filter { cfg.split == "all" || $0.split == cfg.split }
        eps.sort { $0.id < $1.id }
        if let m = cfg.max_episodes { eps = Array(eps.prefix(m)) }
        episodes = eps
    }

    var askers: [DeviceID] { cfg.askers ?? ctx.world.devices }

    // MARK: work items

    struct Item {
        var episode: Episode?
        var asker: DeviceID?
        var askerSet: [DeviceID] = []
        var rate: Double = 0
        var tmax: Double
        var info: InfoCondition
        var staleness: Double
        var seed: UInt64 = 0
        var policy: PolicySpec?
        var lambda: Double?
    }

    func items() throws -> [Item] {
        var out: [Item] = []
        switch cfg.mode {
        case "isolated":
            for e in episodes { for a in askers { for t in cfg.tmax_s { for i in cfg.info { for st in cfg.staleness_ms {
                out.append(Item(episode: e, asker: a, tmax: t, info: i, staleness: st))
            } } } } }
        case "sequential":
            for a in askers { for t in cfg.tmax_s { for i in cfg.info { for s in cfg.seeds { for p in cfg.policies {
                for l in p.dependsOnLambda ? cfg.lambdas : [cfg.lambdas[0]] {
                    out.append(Item(asker: a, tmax: t, info: i, staleness: 0, seed: s, policy: p, lambda: l))
                }
            } } } } }
        case "concurrent":
            guard let c = cfg.concurrency else { throw CaveError.config("concurrent mode needs `concurrency`") }
            let sets = c.asker_sets.map { $0.isEmpty ? ctx.world.devices : $0 }      // [] = "all"
            for set in sets { for r in c.rate_per_s { for t in cfg.tmax_s { for i in cfg.info {
                for st in cfg.staleness_ms { for s in cfg.seeds { for p in cfg.policies {
                    for l in p.dependsOnLambda ? cfg.lambdas : [cfg.lambdas[0]] {
                        out.append(Item(askerSet: set, rate: r, tmax: t, info: i, staleness: st, seed: s, policy: p, lambda: l))
                    }
                } } } } } } }
        case "schedule":
            guard cfg.schedule != nil else { throw CaveError.config("schedule mode needs `schedule`") }
            for t in cfg.tmax_s { for i in cfg.info { for s in cfg.seeds { for p in cfg.policies {
                out.append(Item(tmax: t, info: i, staleness: 0, seed: s, policy: p, lambda: cfg.lambdas[0]))
            } } } }
        default:
            throw CaveError.config("unknown mode \(cfg.mode)")
        }
        return out
    }

    func settings(_ it: Item) -> SimSettings {
        var s = SimSettings()
        s.info = it.info; s.stalenessMs = it.staleness; s.tmaxMs = it.tmax * 1000
        s.muPerByte = cfg.mu; s.recordAsks = cfg.record_asks
        s.network = cfg.network ?? NetworkOverride()
        return s
    }

    // MARK: execution of one item

    func runItem(_ it: Item) -> (rows: [Row], asks: [(labels: [String], rec: AskRecord)], devices: [(labels: [String], rec: DeviceRecord)]) {
        var rows: [Row] = []
        var asks: [(labels: [String], rec: AskRecord)] = []
        var devs: [(labels: [String], rec: DeviceRecord)] = []
        let st = settings(it)
        func labels(_ p: PolicySpec, _ l: Double, _ seed: UInt64, warmup: Bool = false) -> [String] {
            [cfg.mode, p.name, fmt(l), fmt(cfg.mu), fmt(it.tmax), String(seed), it.info.rawValue, fmt(it.staleness),
             it.askerSet.isEmpty ? String(it.asker ?? 0) : it.askerSet.map(String.init).joined(separator: "+"),
             fmt(it.rate), warmup ? "1" : "0"]
        }
        func emit(_ sim: Simulation, _ p: PolicySpec, _ lambdas: [Double], _ seed: UInt64, warmupMs: Double = -1) {
            for r in sim.queryRecords {
                for l in lambdas {
                    rows.append(Row(labels: labels(p, l, seed, warmup: r.startMs < warmupMs), rec: r, lambda: l, mu: cfg.mu))
                }
            }
            if cfg.record_asks { asks += sim.askRecords.map { (labels(p, lambdas[0], seed), $0) } }
        }

        switch cfg.mode {
        case "isolated":
            let e = it.episode!, a = it.asker!
            for p in cfg.policies {
                if p.kind == .text || p.kind == .alwaysShow {
                    if !ctx.world.canInfer(a) { continue }          // not applicable to model-less askers
                }
                let lambdaRuns: [[Double]] = p.dependsOnLambda ? cfg.lambdas.map { [$0] } : [cfg.lambdas]
                for ls in lambdaRuns {
                    let spec = p.dependsOnLambda ? p.with(lambda: ls[0]) : p
                    let cache = p.kind == .reference ? ReferenceCache() : nil     // shared across seeds
                    for seed in cfg.seeds {
                        let s = SplitMix64.derive(seed, UInt64(e.id), UInt64(a), UInt64(it.tmax * 1000))
                        let sim = Simulation(ctx: ctx, settings: st, seed: s)
                        sim.referenceCache = cache
                        sim.addQuery(at: 0, asker: a, episode: e, spec: spec)
                        sim.run()
                        emit(sim, p, ls, seed)
                    }
                }
            }
        case "sequential":
            let p = it.policy!.dependsOnLambda ? it.policy!.with(lambda: it.lambda!) : it.policy!
            let gap = (cfg.concurrency?.gap_s ?? 1) * 1000
            let sim = Simulation(ctx: ctx, settings: st, seed: SplitMix64.derive(it.seed, UInt64(it.asker!), 0x5E9))
            var order = episodes
            var rng = SplitMix64(seed: SplitMix64.derive(it.seed, 0x0D))
            order.shuffle(using: &rng)
            var idx = 0
            sim.onCommit = { [unowned sim] _ in
                idx += 1
                if idx < order.count { sim.addQuery(at: sim.now + gap, asker: it.asker!, episode: order[idx], spec: p) }
            }
            if !order.isEmpty { sim.addQuery(at: 0, asker: it.asker!, episode: order[0], spec: p) }
            sim.run()
            emit(sim, it.policy!, p.dependsOnLambda ? [it.lambda!] : cfg.lambdas, it.seed)
            devs += sim.deviceRecords(horizonMs: sim.now).map { (labels(it.policy!, it.lambda!, it.seed), $0) }
        case "concurrent":
            let c = cfg.concurrency!
            let p = it.policy!.dependsOnLambda ? it.policy!.with(lambda: it.lambda!) : it.policy!
            let seed = SplitMix64.derive(it.seed, UInt64(it.rate * 1000), SplitMix64.label(it.askerSet.map(String.init).joined()))
            let sim = Simulation(ctx: ctx, settings: st, seed: seed)
            let horizon = c.horizon_s * 1000
            for a in it.askerSet {
                // arrivals and episode draws depend only on (seed, asker, rate): identical across policies
                var rng = SplitMix64(seed: SplitMix64.derive(it.seed, 0xA77, UInt64(a), UInt64(it.rate * 1000)))
                var t = rng.exponential(rate: it.rate / 1000)
                while t < horizon {
                    sim.addQuery(at: t, asker: a, episode: rng.pick(episodes), spec: p)
                    t += rng.exponential(rate: it.rate / 1000)
                }
            }
            sim.run()
            emit(sim, it.policy!, p.dependsOnLambda ? [it.lambda!] : cfg.lambdas, it.seed, warmupMs: c.warmup_s * 1000)
            devs += sim.deviceRecords(horizonMs: max(horizon, sim.now)).map { (labels(it.policy!, it.lambda!, it.seed), $0) }
        case "schedule":
            let p = it.policy!.dependsOnLambda ? it.policy!.with(lambda: it.lambda!) : it.policy!
            let sim = Simulation(ctx: ctx, settings: st, seed: it.seed)
            let byID = Dictionary(ctx.bank.episodes.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
            for s in cfg.schedule! {
                guard let e = byID[s.episode] else { continue }
                sim.addQuery(at: s.at_ms, asker: s.asker, episode: e, spec: p)
            }
            sim.run()
            emit(sim, it.policy!, [it.lambda!], it.seed)
            devs += sim.deviceRecords(horizonMs: sim.now).map { (labels(it.policy!, it.lambda!, it.seed), $0) }
        default: break
        }
        return (rows, asks, devs)
    }

    // MARK: driver

    /// Runs the grid and writes queries.csv (+ asks.csv, devices.csv) into `out`.
    public func run(out: URL) throws -> Int {
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let its = try items()
        let qw = try CSVWriter(out.appendingPathComponent("queries.csv"),
                               header: Self.labelColumns + Self.recordColumns)
        let aw = cfg.record_asks ? try CSVWriter(out.appendingPathComponent("asks.csv"), header: Self.labelColumns +
            ["query", "req", "asker", "owner", "camera", "mode", "n", "sent_ms", "done_ms", "pred_ms", "outcome",
             "timeout", "bytes", "wait_ms", "service_ms"]) : nil
        let dw = cfg.mode == "isolated" ? nil : try CSVWriter(out.appendingPathComponent("devices.csv"),
            header: Self.labelColumns + ["device", "busy_ms", "horizon_ms", "utilization", "jobs", "max_thermal", "mean_queue_at_arrival_ms"])

        final class Sink: @unchecked Sendable {
            let lock = NSLock()
            var done: [Int: ([Row], [([String], AskRecord)], [([String], DeviceRecord)])] = [:]
            var nextWrite = 0, finished = 0, nRows = 0
        }
        let sink = Sink()
        let total = its.count
        let work: @Sendable (Int) -> Void = { i in
            let r = self.runItem(its[i])
            sink.lock.lock(); defer { sink.lock.unlock() }
            sink.done[i] = (r.rows, r.asks.map { ($0.labels, $0.rec) }, r.devices.map { ($0.labels, $0.rec) })
            // write completed items in item order, whatever order they finish in
            while let (rows, asks, devs) = sink.done[sink.nextWrite] {
                for row in rows { qw.write(row.labels + Self.fields(row)); sink.nRows += 1 }
                for (l, a) in asks { aw?.write(l + Self.fields(a)) }
                for (l, d) in devs { dw?.write(l + Self.fields(d)) }
                sink.done[sink.nextWrite] = nil
                sink.nextWrite += 1
            }
            sink.finished += 1
            self.progress?(sink.finished, total)
        }
        if threads <= 1 { for i in 0..<its.count { work(i) } }
        else {
            let q = DispatchQueue(label: "cave.replay", attributes: .concurrent)
            let sem = DispatchSemaphore(value: threads)
            let g = DispatchGroup()
            for i in 0..<its.count {
                sem.wait()
                q.async(group: g) { work(i); sem.signal() }
            }
            g.wait()
        }
        let nRows = sink.nRows
        qw.close(); aw?.close(); dw?.close()
        return nRows
    }

    static func fields(_ row: Row) -> [String] {
        let r = row.rec
        return [String(r.query), String(r.asker), String(r.episode), r.cluster, r.split, String(r.truth), String(r.action),
                r.actionName, fmt(r.utility), r.correct ? "1" : "0", fmt(r.startMs), fmt(r.elapsedMs), fmt(r.bytes),
                String(r.rounds), String(r.asks[.probe] ?? 0), String(r.asks[.think] ?? 0), String(r.asks[.show] ?? 0),
                String(r.asks[.text] ?? 0), String(r.asks[.synth] ?? 0), String(r.timeouts), r.committedBy,
                fmt(r.net(lambdaPerSec: row.lambda, muPerByte: row.mu))]
    }
    static func fields(_ a: AskRecord) -> [String] {
        [String(a.query), String(a.reqID), String(a.asker), String(a.owner), String(a.camera), a.mode.description,
         String(a.n), fmt(a.sentMs), fmt(a.doneMs), fmt(a.predictedMs), String(a.outcome), a.timeout ? "1" : "0",
         fmt(a.bytes), fmt(a.waitMs), fmt(a.serviceMs)]
    }
    static func fields(_ d: DeviceRecord) -> [String] {
        [String(d.device), fmt(d.busyMs), fmt(d.horizonMs), fmt(d.horizonMs > 0 ? d.busyMs / d.horizonMs : 0),
         String(d.jobs), String(d.maxThermal), fmt(d.meanQueueAtArrival)]
    }

    public var itemCount: Int { (try? items().count) ?? 0 }
}

func fmt(_ x: Double) -> String {
    if x == x.rounded() && abs(x) < 1e15 { return String(Int64(x)) }
    return String(format: "%.6g", x)
}

/// Minimal CSV writer (fields are quoted when needed).
final class CSVWriter: @unchecked Sendable {
    let fh: FileHandle
    var buf = ""
    init(_ url: URL, header: [String]) throws {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        fh = try FileHandle(forWritingTo: url)
        write(header)
    }
    func write(_ fields: [String]) {
        buf += fields.map { f in
            f.contains(",") || f.contains("\"") || f.contains("\n") ? "\"" + f.replacingOccurrences(of: "\"", with: "\"\"") + "\"" : f
        }.joined(separator: ",") + "\n"
        if buf.utf8.count > 1 << 20 { flush() }
    }
    func flush() { fh.write(Data(buf.utf8)); buf = "" }
    func close() { flush(); try? fh.close() }
}

/// Path relative to `base` when inside it, otherwise the file name only. Absolute paths are
/// never written to published metadata (they contain the user's account name).
func relativePath(_ url: URL, base: URL) -> String {
    let p = url.standardizedFileURL.path, b = base.standardizedFileURL.path
    return p.hasPrefix(b + "/") ? String(p.dropFirst(b.count + 1)) : url.lastPathComponent
}

/// Run metadata written next to the results, so every result traces back to its config, inputs and commit.
/// `writeResolved`: config.json holds `cfg` itself (one part of a suite, with its world), not a
/// copy of the file at `configURL`.
public func writeRunMeta(out: URL, configURL: URL, cfg: ExperimentConfig, base: URL, extra: [String: String],
                         writeResolved: Bool = false) throws {
    func url(_ p: String) -> URL { p.hasPrefix("/") ? URL(fileURLWithPath: p) : base.appendingPathComponent(p) }
    var inputs: [String: String] = [:]
    var files = [cfg.inputs.episodes, cfg.inputs.bank, cfg.inputs.obs_model, cfg.inputs.testbed, cfg.inputs.world]
    if let c = cfg.inputs.cost_init { files.append(c) }
    for f in files { inputs[f] = (try? SHA256Digest.hex(file: url(f))) ?? "missing" }
    var meta: [String: Any] = [
        "experiment": cfg.name,
        "config_path": relativePath(configURL, base: base),
        "config_sha256": (try? SHA256Digest.hex(file: configURL)) ?? "",
        "inputs_sha256": inputs,
        "created": ISO8601DateFormatter().string(from: Date()),
        "cpus": ProcessInfo.processInfo.activeProcessorCount,
        "os": ProcessInfo.processInfo.operatingSystemVersionString,
    ]
    for (k, v) in extra { meta[k] = v }
    let d = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
    try d.write(to: out.appendingPathComponent("run_meta.json"))
    let copy = out.appendingPathComponent("config.json")
    if writeResolved {
        let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(cfg).write(to: copy)
    } else if copy.standardizedFileURL.path != configURL.standardizedFileURL.path {
        try? FileManager.default.removeItem(at: copy)
        try FileManager.default.copyItem(at: configURL, to: copy)
    }
}
