// cave-replay: command-line front end of the Replay simulator.
//
//   cave-replay run      --config configs/e2_main.json --out data/results/e2_main
//   cave-replay inspect  --config configs/e2_main.json
//   cave-replay bench    --config configs/e2_main.json      (decision time per policy)
//   cave-replay run      --config configs/e2_scale.json --out data/results/e2_scale   (suite: <out>/<part>/n<N>/)
//   cave-replay check-scale --config configs/e2_scale.json --ref configs/e2_main.json --ref configs/e3_concurrency.json
//   cave-replay decide-beliefs --config configs/e2_main.json --out data/wildtrack/decide_beliefs.json
//   cave-replay bench-decide --config configs/e2_main.json --beliefs data/wildtrack/decide_beliefs.json --out data/results/e7_decide/mac.json

import ArgumentParser
import CaveCore
import CaveSim
import Foundation

@main
struct CaveReplay: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "cave-replay",
        abstract: "Replay simulator for CAVE-D experiments (benchmark tracks, concurrency, scale-out, simulator validation).",
        subcommands: [Run.self, Inspect.self, Bench.self, CheckScale.self, DecideBeliefsCmd.self, BenchDecide.self])
}

struct Common: ParsableArguments {
    @Option(help: "Experiment config (JSON).") var config: String
    @Option(help: "Base directory for relative input paths (default: current directory).") var base: String?

    func load() throws -> (ExperimentConfig, SimContext, URL, URL) {
        let cu = URL(fileURLWithPath: config)
        let b = URL(fileURLWithPath: base ?? FileManager.default.currentDirectoryPath)
        let cfg = try ExperimentConfig.load(cu)
        return (cfg, try loadContext(cfg, base: b), cu, b)
    }
}

func gitCommit() -> String {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    p.arguments = ["git", "describe", "--always", "--dirty", "--abbrev=40"]
    let pipe = Pipe(); p.standardOutput = pipe; p.standardError = Pipe()
    do { try p.run(); p.waitUntilExit() } catch { return "unknown" }
    let s = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        .trimmingCharacters(in: .whitespacesAndNewlines)
    return p.terminationStatus == 0 && !s.isEmpty ? s : "unknown"
}

/// The experiments a config file names: itself, or every selected (part, N) of a suite.
struct Selection: ParsableArguments {
    @Option(name: .customLong("part"), help: "Suite configs: run only this part (repeatable).") var parts: [String] = []
    @Option(name: .customLong("n"), help: "Suite configs: run only the world with this many devices (repeatable).") var sizes: [Int] = []

    /// (config, output subfolder (nil: not a suite), run_meta fields of the suite part)
    func experiments(_ common: Common) throws -> [(cfg: ExperimentConfig, sub: String?, extra: [String: String])] {
        let cu = URL(fileURLWithPath: common.config)
        guard ExperimentSuite.isSuite(cu) else {
            guard parts.isEmpty, sizes.isEmpty else { throw CaveError.config("--part / --n apply to suite configs only") }
            return [(try ExperimentConfig.load(cu), nil, [:])]
        }
        let s = try ExperimentSuite.load(cu)
        let ps = try parts.isEmpty ? s.parts : parts.map { try s.part($0) }
        for n in sizes where !s.sizes.contains(n) { throw CaveError.config("suite \(s.name) has no world with \(n) devices") }
        let ns = sizes.isEmpty ? s.sizes : s.sizes.filter { sizes.contains($0) }
        return try ps.flatMap { p in
            try ns.map { n in (try s.config(p, n: n), "\(p.name)/n\(n)", ["suite": s.name, "suite_part": p.name, "n_devices": String(n)]) }
        }
    }
}

struct Run: ParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Run an experiment grid and write CSV results.",
        discussion: "A suite config (with `parts` and `worlds`) runs every part on every world into <out>/<part>/n<N>/.")
    @OptionGroup var common: Common
    @OptionGroup var selection: Selection
    @Option(help: "Output directory.") var out: String
    @Option(help: "Worker threads (default: all cores).") var threads: Int?
    @Option(help: "Override max_episodes (quick runs).") var maxEpisodes: Int?

    func run() throws {
        let cu = URL(fileURLWithPath: common.config)
        let base = URL(fileURLWithPath: common.base ?? FileManager.default.currentDirectoryPath)
        for (cfg0, sub, extra) in try selection.experiments(common) {
            var cfg = cfg0
            if let m = maxEpisodes { cfg.max_episodes = m }
            let ctx = try loadContext(cfg, base: base)
            let runner = ExperimentRunner(cfg: cfg, ctx: ctx)
            if let t = threads { runner.threads = t }
            let total = runner.itemCount
            FileHandle.standardError.write(Data("[\(cfg.name)] \(ctx.world.devices.count) devices, \(runner.episodes.count) episodes, \(total) work items, \(runner.threads) threads\n".utf8))
            let t0 = Date()
            runner.progress = { done, total in
                if done % max(1, total / 20) == 0 || done == total {
                    FileHandle.standardError.write(Data("  \(done)/\(total)  \(Int(Date().timeIntervalSince(t0)))s\n".utf8))
                }
            }
            let outURL = sub.map { URL(fileURLWithPath: out).appendingPathComponent($0) } ?? URL(fileURLWithPath: out)
            let rows = try runner.run(out: outURL)
            try writeRunMeta(out: outURL, configURL: cu, cfg: cfg, base: base,
                             extra: extra.merging(["git": gitCommit(), "rows": String(rows), "threads": String(runner.threads),
                                                   "wall_s": String(format: "%.1f", Date().timeIntervalSince(t0)),
                                                   "episodes": String(runner.episodes.count)]) { a, _ in a },
                             writeResolved: sub != nil)
            print("wrote \(rows) rows to \(sub.map { "\(out)/\($0)" } ?? out)/queries.csv")
        }
    }
}

struct Inspect: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Validate inputs and print the experiment grid (every part and world of a suite).")
    @OptionGroup var common: Common
    @OptionGroup var selection: Selection

    func run() throws {
        let base = URL(fileURLWithPath: common.base ?? FileManager.default.currentDirectoryPath)
        for (cfg, _, _) in try selection.experiments(common) {
            try inspect(cfg, try loadContext(cfg, base: base))
        }
    }

    func inspect(_ cfg: ExperimentConfig, _ ctx: SimContext) throws {
        let runner = ExperimentRunner(cfg: cfg, ctx: ctx)
        print("experiment   \(cfg.name) (\(cfg.mode))")
        print("zones        \(ctx.world.zones)   cameras \(ctx.world.cameras.count)   devices \(ctx.world.devices.map { "\($0):\(ctx.world.modelOf[$0]!)" })")
        print("obs model    \(ctx.voi.obs.keys.count) keys, alpha \(ctx.voi.obs.alpha), tau_p \(ctx.voi.obs.meta.tauProbe)")
        print("episodes     \(runner.episodes.count) in split '\(cfg.split)' (bank has \(ctx.bank.episodes.count))")
        print("policies     \(cfg.policies.map(\.name).joined(separator: ", "))")
        print("work items   \(runner.itemCount)")
        print("testbed      \(ctx.testbed.devices.map { "\($0.id):\($0.name)" }.joined(separator: " "))")
        var missing = Set<String>()
        for d in ctx.world.devices where ctx.testbed.device(d) == nil { missing.insert("testbed device \(d)") }
        for cam in ctx.world.cameras {
            let g = ctx.world.modelOf[ctx.world.owner[cam]!]!
            if g != 0 && !ctx.voi.obs.has(ObsKey(model: g, camera: cam, mode: .think, n: UInt8(ctx.world.m))) {
                missing.insert("obs key \(g)-\(cam)-1-\(ctx.world.m)")
            }
        }
        if missing.isEmpty { print("checks       ok") } else { print("MISSING      \(missing.sorted())") }
    }
}

struct Bench: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Time one decision of every policy on sample episodes.")
    @OptionGroup var common: Common
    @Option(help: "Episodes to time.") var episodes = 20

    func run() throws {
        let (cfg, ctx, _, _) = try common.load()
        let eps = Array(ctx.bank.episodes.prefix(episodes))
        let asker = cfg.askers?.first ?? ctx.world.devices.first!
        for spec0 in cfg.policies {
            let spec = spec0.with(lambda: cfg.lambdas.first ?? 0.2)
            var times: [Double] = []
            for e in eps {
                let sim = Simulation(ctx: ctx, settings: { var s = SimSettings(); s.tmaxMs = (cfg.tmax_s.first ?? 5) * 1000; return s }(), seed: 1)
                let t0 = DispatchTime.now().uptimeNanoseconds
                sim.addQuery(at: 0, asker: asker, episode: e, spec: spec)
                sim.run()
                times.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
            }
            print(String(format: "%-24@ median %8.2f ms   p95 %8.2f ms   (whole query, %d episodes)",
                         spec.name as NSString, Stat.quantile(times, 0.5), Stat.quantile(times, 0.95), eps.count))
        }
    }
}

struct CheckScale: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "check-scale",
        abstract: "Scale-out check (prereg.md): with N = 4 every suite part reproduces the matching reference cells exactly.",
        discussion: """
        Each part is compared with the --ref config of the same mode (e2_main for the isolated part, \
        e3_concurrency for the concurrent one): the part must use the reference's inputs, world, policies and fixed \
        settings, and its grid must be a subset of the reference's. Both are then run on those cells and their \
        queries.csv (asks.csv, devices.csv) compared byte for byte.
        """)
    @OptionGroup var common: Common
    @Option(name: .customLong("ref"), help: "Reference experiment config (repeatable).") var refs: [String]
    @Option(name: .customLong("part"), help: "Check only this part (repeatable).") var parts: [String] = []
    @Option(help: "Use only the first M episodes in both (quick check).") var maxEpisodes: Int?
    @Option(help: "Worker threads (default: all cores).") var threads: Int?
    @Option(help: "Keep the compared results here (default: a temporary folder, removed afterwards).") var out: String?

    func run() throws {
        let base = URL(fileURLWithPath: common.base ?? FileManager.default.currentDirectoryPath)
        let suite = try ExperimentSuite.load(URL(fileURLWithPath: common.config))
        guard let w4 = suite.worlds["4"] else { throw CaveError.config("suite \(suite.name) has no world with 4 devices") }
        let references = try refs.map { try ExperimentConfig.load(URL(fileURLWithPath: $0)) }
        let dir = out.map { URL(fileURLWithPath: $0) }
            ?? FileManager.default.temporaryDirectory.appendingPathComponent("cave-check-scale-\(UUID().uuidString)")
        defer { if out == nil { try? FileManager.default.removeItem(at: dir) } }
        var failed = false
        for p in try parts.isEmpty ? suite.parts : parts.map({ try suite.part($0) }) {
            let matching = references.filter { $0.mode == p.mode }
            guard matching.count == 1, var ref = matching.first else {
                throw CaveError.config("part \(p.name) (\(p.mode)) needs exactly one --ref config of that mode, got \(matching.count)")
            }
            guard ref.inputs.world == w4 else {
                throw CaveError.config("the suite's 4-device world \(w4) is not \(ref.name)'s world \(ref.inputs.world)")
            }
            var part = try suite.config(p, n: 4)
            if let m = maxEpisodes { part.max_episodes = m; ref.max_episodes = m }
            let t0 = Date()
            let (rows, diffs) = try ScaleCheck.run(part: part, partContext: try loadContext(part, base: base),
                                                   reference: ref, referenceContext: try loadContext(ref, base: base),
                                                   dir: dir.appendingPathComponent(p.name),
                                                   threads: threads ?? ProcessInfo.processInfo.activeProcessorCount)
            if diffs.isEmpty {
                print("\(p.name): N = 4 reproduces \(ref.name) exactly (\(rows) query rows, \(Int(Date().timeIntervalSince(t0))) s)")
            } else {
                failed = true
                print("\(p.name): DIFFERS from \(ref.name)")
                for d in diffs { print("  \(d)") }
            }
        }
        if failed { throw ExitCode.failure }
    }
}

struct DecideBeliefsCmd: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "decide-beliefs",
        abstract: "E7 appendix: beliefs CAVE-D decided from in random test episodes (input of bench-decide and the app's benchmark).",
        discussion: """
        Runs `caved` in Replay on the config's inputs (E2 world; λ = 0.2, T_max = 5 s) for random test episodes and \
        askers and keeps one decide() state per episode. Write the file next to the dataset's other inputs \
        (data/wildtrack/decide_beliefs.json) before `cave_analysis pack`, which copies it into every device pack.
        """)
    @OptionGroup var common: Common
    @Option(help: "Number of beliefs (one per random test episode).") var count = 1000
    @Option(help: "Seed.") var seed: UInt64 = 0
    @Option(help: "Output file.") var out: String

    func run() throws {
        let (cfg, ctx, _, _) = try common.load()
        let s = try DecideBeliefs.sample(ctx: ctx, count: count, seed: seed)
        let f = DecideBench.BeliefFile(source: "\(cfg.name): caved, lambda 0.2, T_max 5 s, split test, seed \(seed), \(s.count) beliefs",
                                       zones: ctx.world.zones, samples: s)
        let enc = JSONEncoder(); enc.outputFormatting = [.sortedKeys]
        let u = URL(fileURLWithPath: out)
        try FileManager.default.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
        try enc.encode(f).write(to: u)
        let rounds = Dictionary(grouping: s, by: \.round).mapValues(\.count).sorted { $0.key < $1.key }
        print("wrote \(s.count) beliefs to \(out) (rounds: \(rounds.map { "\($0.key): \($0.value)" }.joined(separator: ", ")))")
    }
}

struct BenchDecide: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "bench-decide",
        abstract: "E7 appendix: time and peak memory of decide() against the number of cameras (synthetic worlds).",
        discussion: """
        Reads world, obs_model and cost_init from the config's inputs (WildTrack: configs/e2_main.json) and the \
        beliefs from `decide-beliefs`. The app's button "E7 decide() benchmark" runs the same code on a device's \
        pack. Build in release (swift build -c release): debug builds are many times slower.
        """)
    @OptionGroup var common: Common
    @Option(help: "Camera counts C, comma-separated.") var cameras = "7,16,32,64,128"
    @Option(help: "Calls per C and policy.") var calls = 1000
    @Option(help: "Asking device (3: the iPhone 13 mini's profile).") var asker: UInt8 = 3
    @Option(help: "Beliefs written by decide-beliefs.") var beliefs: String
    @Option(help: "Write the JSON report here.") var out: String?

    func run() throws {
        let cu = URL(fileURLWithPath: common.config)
        let b = URL(fileURLWithPath: common.base ?? FileManager.default.currentDirectoryPath)
        func url(_ p: String) -> URL { p.hasPrefix("/") ? URL(fileURLWithPath: p) : b.appendingPathComponent(p) }
        let cfg = try ExperimentConfig.load(cu)
        let world = try JSONDecoder().decode(World.self, from: Data(contentsOf: url(cfg.inputs.world)))
        let obs = try ObsModel.load(url(cfg.inputs.obs_model))
        guard let cip = cfg.inputs.cost_init else { throw CaveError.config("bench-decide needs inputs.cost_init") }
        let ci = try CostInit.load(url(cip))
        let bf = try DecideBench.BeliefFile.load(URL(fileURLWithPath: beliefs))
        var st = DecideBench.Settings()
        st.cameras = cameras.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        st.calls = calls; st.asker = asker
        #if DEBUG
        FileHandle.standardError.write(Data("warning: debug build; decide() times are not representative (swift build -c release)\n".utf8))
        #endif
        let rows = try DecideBench.run(settings: st, world: world, costInit: ci, obs: obs, beliefs: bf) { print($0) }
        if let out {
            let report = DecideBench.Report(machine: DecideBench.machine, os: ProcessInfo.processInfo.operatingSystemVersionString,
                                            build: gitCommit(), settings: st, beliefs: bf.source, rows: rows)
            let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            let u = URL(fileURLWithPath: out)
            try FileManager.default.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
            try enc.encode(report).write(to: u)
            print("wrote \(out)")
        }
    }
}
