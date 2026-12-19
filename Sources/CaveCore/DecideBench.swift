// Decision overhead against the number of cameras (E7 appendix, prereg.md "Scale-out").
//
// Synthetic worlds with C cameras, one per device; device j stands for measured device j mod 4
// (Mac, iPad Air, iPhone Air, iPhone 13 mini) and is added like a scale-out copy
// (`CostInit.withCopies`). Observation model and calibration are WildTrack's: camera j uses the
// matrices of WildTrack camera j mod 7, so only the camera count is synthetic.
//
// Beliefs: every WildTrack episode starts from the same prior, so the calls start from beliefs
// CAVE-D actually decided from. `cave-replay decide-beliefs` runs `caved` on random test
// episodes in Replay (E2 world, λ = 0.2, T_max = 5 s) and keeps one decide() state per episode
// (posterior and remaining time) in decide_beliefs.json. Each call then decides afresh on the
// C-camera world (nothing asked yet there) on an idle testbed. A second pass over the same calls
// samples the process footprint for the peak memory.
//
// The same code runs on the Mac (`cave-replay bench-decide`) and on the devices (app button
// "E7 decide() benchmark"), on the same inputs: world.json, obs_model.json, cost_init.json and
// decide_beliefs.json (in every device pack).

import Foundation
#if canImport(Darwin)
import Darwin
#endif

public enum DecideBench {
    public struct Settings: Codable, Sendable {
        public var cameras: [Int] = [7, 16, 32, 64, 128]
        public var calls = 1000
        /// untimed calls before each timing pass
        public var warmup = 20
        /// the device that decides: 3 is the iPhone 13 mini's profile in every synthetic world
        public var asker: DeviceID = 3
        public var lambda = 0.2
        public var seed: UInt64 = 0
        /// footprint sampling interval of the memory pass
        public var sample_us: UInt32 = 500
        public var policies: [PolicySpec] = DecideBench.policies
        public init() {}
    }

    /// `caved` and `caved_restricted` exactly as in configs/e2_main.json.
    public static var policies: [PolicySpec] {
        let caved = PolicySpec(name: "caved", kind: .caved, cost: .state)
        var r = PolicySpec(name: "caved_restricted", kind: .caved, cost: .oracle)
        r.caved.maxAsks = 3; r.caved.candidateLimit = 6; r.caved.maxGroup = 2; r.caved.softmax = false
        return [caved, r]
    }

    public struct Row: Codable, Sendable {
        public var cameras: Int
        public var policy: String
        public var calls: Int
        public var median_ms: Double
        public var p95_ms: Double
        public var mean_ms: Double
        public var max_ms: Double
        /// mean number of asks a call issued (0 when it committed)
        public var asks_per_call: Double
        public var commit_share: Double
        /// process footprint before this C's synthetic world was built
        public var base_mb: Double?
        /// highest sampled process footprint during the memory pass
        public var peak_mb: Double?
        public var peak_over_base_mb: Double?
    }

    public struct Report: Codable, Sendable {
        public var machine: String
        public var os: String
        public var build: String
        public var settings: Settings
        /// `source` of decide_beliefs.json and the number of beliefs in it
        public var beliefs: String
        public var rows: [Row]
        public init(machine: String, os: String, build: String, settings: Settings, beliefs: String, rows: [Row]) {
            self.machine = machine; self.os = os; self.build = build; self.settings = settings
            self.beliefs = beliefs; self.rows = rows
        }
    }

    /// One decide() state of a Replay query: the asker's tempered (b) and untempered (q)
    /// posteriors and the time left until its deadline.
    public struct BeliefSample: Codable, Sendable, Hashable {
        public var episode: Int
        public var asker: DeviceID
        public var round: Int
        public var remaining_ms: Double
        public var b: [Double]
        public var q: [Double]
        public init(episode: Int, asker: DeviceID, round: Int, remaining_ms: Double, b: [Double], q: [Double]) {
            self.episode = episode; self.asker = asker; self.round = round; self.remaining_ms = remaining_ms
            self.b = b; self.q = q
        }
    }

    /// decide_beliefs.json
    public struct BeliefFile: Codable, Sendable {
        public var source: String
        public var zones: Int
        public var samples: [BeliefSample]
        public init(source: String, zones: Int, samples: [BeliefSample]) {
            self.source = source; self.zones = zones; self.samples = samples
        }
        public static func load(_ url: URL) throws -> BeliefFile {
            try JSONDecoder().decode(BeliefFile.self, from: Data(contentsOf: url))
        }
    }

    /// The world, calibration and observation model with `C` cameras and devices.
    public static func synthetic(world: World, costInit: CostInit, obs: ObsModel,
                                 cameras C: Int) throws -> (World, CostInit, ObsModel) {
        let measured = costInit.devices.map(\.id).sorted()
        guard measured == (0..<measured.count).map({ DeviceID($0) }) else {
            throw CaveError.config("decide benchmark: measured devices must have ids 0…\(measured.count - 1)")
        }
        let baseCams = world.cameras
        guard C >= 1, C <= 250, !baseCams.isEmpty else { throw CaveError.config("decide benchmark: C = \(C)") }
        var owner: [CameraID: DeviceID] = [:], modelOf: [DeviceID: UInt8] = [:], copies: [DeviceID: DeviceID] = [:]
        for j in 0..<C {
            let d = DeviceID(j), o = measured[j % measured.count]
            owner[CameraID(j)] = d
            modelOf[d] = world.modelOf[o] ?? costInit.device(o)!.model
            if d != o { copies[d] = o }
        }
        let w = World(zones: world.zones, owner: owner, modelOf: modelOf, m: world.m, k: world.k,
                      cropBytes: world.cropBytes, textBytes: world.textBytes)
        var table: [ObsKey: [[Double]]] = [:]
        for k in obs.keys {
            guard let i = baseCams.firstIndex(of: k.camera), let mat = obs.matrix(k) else { continue }
            for j in stride(from: i, to: C, by: baseCams.count) {
                table[ObsKey(model: k.model, camera: CameraID(j), mode: k.mode, n: k.n)] = mat
            }
        }
        let o = ObsModel(zones: obs.zones, alpha: obs.alpha, table: table, meta: obs.meta)
        // devices beyond the measured ones are copies; only cost_init.json exists on a device, so
        // the device ↔ copy link is the median of the original's calibrated links (no pooled samples)
        let ci = try costInit.withCopies(copies)
        return (w, ci, o)
    }

    /// Runs the benchmark; `log` receives one line per (C, policy).
    public static func run(settings st: Settings, world: World, costInit: CostInit, obs: ObsModel,
                           beliefs: BeliefFile, log: (String) -> Void = { _ in }) throws -> [Row] {
        guard beliefs.zones == world.zones, !beliefs.samples.isEmpty,
              beliefs.samples.allSatisfy({ $0.b.count == world.zones + 1 && $0.q.count == world.zones + 1 }) else {
            throw CaveError.config("decide benchmark: decide_beliefs.json does not match the world (K = \(world.zones))")
        }
        guard st.calls > 0 else { throw CaveError.config("decide benchmark: calls must be > 0") }
        // call i uses belief i (cycling if there are fewer): the same beliefs for every C and policy
        let draws = (0..<st.calls).map { beliefs.samples[$0 % beliefs.samples.count] }
        let U = UtilityMatrix.t1(zones: world.zones)
        var rows: [Row] = []
        for C in st.cameras {
            guard Int(st.asker) < C else { throw CaveError.config("decide benchmark: asker \(st.asker) needs C > \(st.asker)") }
            let base = footprintBytes()
            let (w, ci, o) = try synthetic(world: world, costInit: costInit, obs: obs, cameras: C)
            let factory = PolicyFactory(world: w, voi: VoIEngine(obs: o, U: U), costInit: ci)
            for spec0 in st.policies {
                let spec = spec0.with(lambda: st.lambda)
                let cost = factory.makeCost(spec, asker: st.asker)
                if spec.cost == .oracle, let s = cost as? StateAwareCost {   // oracle of an idle testbed
                    s.queueOracle = { _, _ in 0 }; s.thermalOracle = { _ in 0 }; s.arrivalOracle = { _ in 0 }
                }
                func call(_ i: Int) throws -> (ms: Double, asks: Int) {
                    var p = try factory.makePolicy(spec, cost: cost, asker: st.asker, seed: SplitMix64.derive(st.seed, 0xCA11, UInt64(i)))
                    var s = AskerState(prior: draws[i].b, asker: st.asker, startMs: 0, deadlineMs: draws[i].remaining_ms)
                    s.q = Belief(prior: draws[i].q)
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    let d = p.decide(s, nowMs: 0)
                    let t1 = DispatchTime.now().uptimeNanoseconds
                    if case .ask(let g) = d { return (Double(t1 - t0) / 1e6, g.count) }
                    return (Double(t1 - t0) / 1e6, 0)
                }
                for i in 0..<st.warmup { _ = try call(i % st.calls) }
                var ms: [Double] = [], asks = 0, commits = 0
                ms.reserveCapacity(st.calls)
                for i in 0..<st.calls {
                    let r = try call(i)
                    ms.append(r.ms); asks += r.asks; commits += r.asks == 0 ? 1 : 0
                }
                let sampler = FootprintSampler(intervalUs: st.sample_us)
                sampler.start()
                for i in 0..<st.calls { _ = try call(i) }
                let peak = sampler.stop()
                let mb = { (b: UInt64?) in b.map { Double($0) / 1_048_576 } }
                let row = Row(cameras: C, policy: spec.name, calls: st.calls,
                              median_ms: Stat.quantile(ms, 0.5), p95_ms: Stat.quantile(ms, 0.95),
                              mean_ms: ms.reduce(0, +) / Double(ms.count), max_ms: ms.max() ?? 0,
                              asks_per_call: Double(asks) / Double(st.calls), commit_share: Double(commits) / Double(st.calls),
                              base_mb: mb(base), peak_mb: mb(peak),
                              peak_over_base_mb: base.flatMap { b in peak.map { (Double($0) - Double(b)) / 1_048_576 } })
                rows.append(row)
                log(String(format: "C = %3d  %-17@ median %8.3f ms  p95 %8.3f ms  peak %@ MB (+%@ MB)",
                           C, spec.name as NSString, row.median_ms, row.p95_ms,
                           row.peak_mb.map { String(format: "%.1f", $0) } ?? "?",
                           row.peak_over_base_mb.map { String(format: "%.1f", $0) } ?? "?"))
            }
        }
        return rows
    }

    // MARK: platform

    /// Physical footprint of this process (what iOS counts against its memory limit).
    public static func footprintBytes() -> UInt64? {
        #if canImport(Darwin)
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : nil
        #else
        return nil
        #endif
    }

    /// Hardware model identifier ("MacBookPro18,3", "iPhone14,4"); no personal data.
    public static var machine: String {
        #if canImport(Darwin)
        #if os(macOS)
        let key = "hw.model"
        #else
        let key = "hw.machine"
        #endif
        var size = 0
        sysctlbyname(key, nil, &size, nil, 0)
        var buf = [UInt8](repeating: 0, count: max(size, 1))
        sysctlbyname(key, &buf, &size, nil, 0)
        return String(decoding: buf.prefix { $0 != 0 }, as: UTF8.self)
        #else
        return "unknown"
        #endif
    }
}

/// Samples the process footprint on its own thread and keeps the maximum.
final class FootprintSampler: @unchecked Sendable {
    private let lock = NSLock()
    private var peak: UInt64?
    private var running = false
    private let done = DispatchSemaphore(value: 0)
    let intervalUs: UInt32

    init(intervalUs: UInt32) { self.intervalUs = intervalUs }

    private func note() {
        guard let f = DecideBench.footprintBytes() else { return }
        lock.lock(); peak = max(peak ?? 0, f); lock.unlock()
    }

    func start() {
        running = true
        note()
        let t = Thread { [self] in
            while lock.withLock({ running }) {
                note()
                usleep(intervalUs)
            }
            done.signal()
        }
        t.qualityOfService = .userInitiated
        t.start()
    }

    func stop() -> UInt64? {
        lock.withLock { running = false }
        done.wait()
        note()
        return lock.withLock { peak }
    }
}
