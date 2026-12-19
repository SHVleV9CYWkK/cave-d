// Acquisition policies: shared interface, query state, and CAVE-D.

import Foundation

/// Static description of the testbed: which device holds which camera (h: V → D), which model
/// every device runs, and the sizes that determine byte counts.
public struct World: Sendable, Codable, Hashable {
    public var zones: Int
    public var owner: [CameraID: DeviceID]
    public var modelOf: [DeviceID: UInt8]          // 0 = cannot run a VLM
    public var m = 4
    public var k = 2
    public var cropBytes = 30_000.0
    public var textBytes = 120.0

    public init(zones: Int, owner: [CameraID: DeviceID], modelOf: [DeviceID: UInt8],
                m: Int = 4, k: Int = 2, cropBytes: Double = 30_000, textBytes: Double = 120) {
        self.zones = zones; self.owner = owner; self.modelOf = modelOf
        self.m = m; self.k = k; self.cropBytes = cropBytes; self.textBytes = textBytes
    }

    public var cameras: [CameraID] { owner.keys.sorted() }
    public var devices: [DeviceID] { modelOf.keys.sorted() }
    public func cameras(of d: DeviceID) -> [CameraID] { cameras.filter { owner[$0] == d } }
    public func canInfer(_ d: DeviceID) -> Bool { (modelOf[d] ?? 0) != 0 }
    public var bytes: ByteModel { ByteModel(zones: zones, cropBytes: cropBytes, textBytes: textBytes) }

    /// Observation-model key of a planned ask: T and C are judged by the camera owner's model,
    /// S by the asker's model, P by no model.
    public func obsKey(_ p: PlannedAsk, asker: DeviceID) -> ObsKey? {
        switch p.ask.mode {
        case .probe: return ObsKey(model: 0, camera: p.ask.camera, mode: .probe, n: 0)
        case .think: return ObsKey(model: modelOf[p.owner] ?? 0, camera: p.ask.camera, mode: .think, n: UInt8(p.n))
        case .show:  return ObsKey(model: modelOf[asker] ?? 0, camera: p.ask.camera, mode: .show, n: UInt8(p.n))
        case .text, .synth: return nil
        }
    }

    public func plan(_ camera: CameraID, _ mode: Mode, asker: DeviceID) -> PlannedAsk {
        let n: Int
        switch mode {
        case .probe: n = 0
        case .think, .text: n = m
        case .show: n = k
        case .synth: n = 0
        }
        let owner = mode == .synth ? asker : (self.owner[camera] ?? asker)
        return PlannedAsk(ask: Ask(camera: camera, mode: mode), owner: owner, n: n)
    }

    // JSON: {"zones":K,"cameras":[{"camera":0,"device":1}],"devices":[{"id":0,"model":8}],"m":4,"k":2}
    struct File: Codable {
        struct Cam: Codable { var camera: CameraID; var device: DeviceID }
        struct Dev: Codable { var id: DeviceID; var model: UInt8 }
        var zones: Int
        var cameras: [Cam]
        var devices: [Dev]
        var m: Int?
        var k: Int?
        var crop_bytes: Double?
        var text_bytes: Double?
    }
    public init(from d: Decoder) throws {
        let f = try File(from: d)
        self.init(zones: f.zones,
                  owner: Dictionary(uniqueKeysWithValues: f.cameras.map { ($0.camera, $0.device) }),
                  modelOf: Dictionary(uniqueKeysWithValues: f.devices.map { ($0.id, $0.model) }),
                  m: f.m ?? 4, k: f.k ?? 2, cropBytes: f.crop_bytes ?? 30_000, textBytes: f.text_bytes ?? 120)
    }
    public func encode(to e: Encoder) throws {
        try File(zones: zones,
                 cameras: cameras.map { File.Cam(camera: $0, device: owner[$0]!) },
                 devices: devices.map { File.Dev(id: $0, model: modelOf[$0]!) },
                 m: m, k: k, crop_bytes: cropBytes, text_bytes: textBytes).encode(to: e)
    }
}

/// Exact wire bytes of an ask (0 for local asks). Identical for every policy: the byte price
/// μ in the objective does not depend on which cost model a policy uses.
public struct ByteModel: Sendable {
    public let zones: Int
    public let cropBytes: Double
    public let textBytes: Double
    public init(zones: Int, cropBytes: Double, textBytes: Double = 120) {
        self.zones = zones; self.cropBytes = cropBytes; self.textBytes = textBytes
    }
    public func bytes(_ p: PlannedAsk, asker: DeviceID) -> Double {
        if p.owner == asker || p.ask.mode == .synth { return 0 }
        return WireSize.ask(p.ask.mode, n: p.n, zones: zones, meanCropBytes: cropBytes, meanTextBytes: textBytes)
    }
}

/// Per-query state of the asker.
public struct AskerState: Sendable {
    /// tempered posterior (decisions) and untempered posterior (predictive distributions)
    public var b: Belief
    public var q: Belief
    public var asked: Set<Ask> = []
    public let asker: DeviceID
    public let startMs: Double
    public let deadlineMs: Double
    public var round = 0
    /// outcome of every answered ask
    public var observed: [Ask: Int] = [:]
    public var timedOut: Set<Ask> = []
    /// per camera, the highest quantised relevance reported by a probe
    public var probeScores: [CameraID: UInt8] = [:]
    /// number of free-text descriptions received (text baseline)
    public var descriptions = 0

    public init(prior: [Double], asker: DeviceID, startMs: Double, deadlineMs: Double) {
        b = Belief(prior: prior); q = b
        self.asker = asker; self.startMs = startMs; self.deadlineMs = deadlineMs
    }

    /// Applies the result of one ask. `outcome == nil` means the reply did not arrive before
    /// the deadline (or failed); such asks count as asked but leave the posterior unchanged.
    public mutating func record(_ p: PlannedAsk, outcome: Int?, probeMax: UInt8? = nil,
                                descriptions nDesc: Int = 0, voi: VoIEngine, world: World) {
        asked.insert(p.ask)
        guard let o = outcome else { timedOut.insert(p.ask); return }
        observed[p.ask] = o
        if let s = probeMax { probeScores[p.ask.camera] = s }
        descriptions += nDesc
        if let key = world.obsKey(p, asker: asker) {
            (b, q) = voi.posterior(b, q, key: key, o: o)
        }
    }
}

public enum Decision: Sendable, Equatable {
    case ask([PlannedAsk])
    case commit(actionIndex: Int)
}

public protocol AcquisitionPolicy {
    var name: String { get }
    /// Next step for the query: a group of asks issued in parallel, or commit.
    mutating func decide(_ s: AskerState, nowMs: Double) -> Decision
    /// Action committed if the deadline forces a stop before the policy commits.
    func fallback(_ s: AskerState) -> Int
    /// Whether the policy can run on this asker (e.g. S needs a local model).
    func isApplicable(asker: DeviceID) -> Bool
}

extension AcquisitionPolicy {
    public func isApplicable(asker: DeviceID) -> Bool { true }
}

// MARK: - CAVE-D

public struct CaveDConfig: Codable, Sendable, Hashable {
    /// λ: utility per second of query completion time
    public var lambdaPerSec: Double = 0.2
    /// μ: utility per byte
    public var muPerByte = 0.0
    /// chance constraint: stop when no ask finishes before the deadline with prob. ≥ 1 − δ
    public var delta = 0.1
    /// at most this many asks per round
    public var maxGroup = 3
    /// total ask budget per query (nil: unlimited; the restricted variant uses 3)
    public var maxAsks: Int? = nil
    /// only the L best single asks are considered (nil: all; the restricted variant uses 6)
    public var candidateLimit: Int? = nil
    /// two-step lookahead when every single ask has non-positive net value
    public var lookahead = true
    public var lookaheadL = 4
    public var entropyFloor = 0.5
    /// softmax among near-optimal first asks to break synchronisation
    public var softmax = true
    public var softEps = 0.01
    public var softTemp = 0.005
    /// externality price λ_ext (0 = off)
    public var lambdaExt = 0.0
    /// ask modes CAVE-D may use (ablation: without the probe)
    public var modes: [Mode] = [.probe, .think, .show]

    public init() {}
    public var lambdaPerMs: Double { lambdaPerSec / 1000 }

    enum CodingKeys: String, CodingKey {
        case lambdaPerSec = "lambda", muPerByte = "mu", delta, maxGroup = "max_group", maxAsks = "max_asks",
             candidateLimit = "candidate_limit", lookahead, lookaheadL = "lookahead_l",
             entropyFloor = "entropy_floor", softmax, softEps = "soft_eps", softTemp = "soft_temp",
             lambdaExt = "lambda_ext", modes
    }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let def = CaveDConfig()
        lambdaPerSec = try c.decodeIfPresent(Double.self, forKey: .lambdaPerSec) ?? def.lambdaPerSec
        muPerByte = try c.decodeIfPresent(Double.self, forKey: .muPerByte) ?? def.muPerByte
        delta = try c.decodeIfPresent(Double.self, forKey: .delta) ?? def.delta
        maxGroup = try c.decodeIfPresent(Int.self, forKey: .maxGroup) ?? def.maxGroup
        maxAsks = try c.decodeIfPresent(Int.self, forKey: .maxAsks)
        candidateLimit = try c.decodeIfPresent(Int.self, forKey: .candidateLimit)
        lookahead = try c.decodeIfPresent(Bool.self, forKey: .lookahead) ?? def.lookahead
        lookaheadL = try c.decodeIfPresent(Int.self, forKey: .lookaheadL) ?? def.lookaheadL
        entropyFloor = try c.decodeIfPresent(Double.self, forKey: .entropyFloor) ?? def.entropyFloor
        softmax = try c.decodeIfPresent(Bool.self, forKey: .softmax) ?? def.softmax
        softEps = try c.decodeIfPresent(Double.self, forKey: .softEps) ?? def.softEps
        softTemp = try c.decodeIfPresent(Double.self, forKey: .softTemp) ?? def.softTemp
        lambdaExt = try c.decodeIfPresent(Double.self, forKey: .lambdaExt) ?? def.lambdaExt
        if let ms = try c.decodeIfPresent([String].self, forKey: .modes) {
            modes = try ms.map { s in
                guard let m = Mode(name: s) else { throw CaveError.config("unknown mode \(s)") }
                return m
            }
        }
    }
    public func encode(to e: Encoder) throws {
        var c = e.container(keyedBy: CodingKeys.self)
        try c.encode(lambdaPerSec, forKey: .lambdaPerSec); try c.encode(muPerByte, forKey: .muPerByte)
        try c.encode(delta, forKey: .delta); try c.encode(maxGroup, forKey: .maxGroup)
        try c.encodeIfPresent(maxAsks, forKey: .maxAsks); try c.encodeIfPresent(candidateLimit, forKey: .candidateLimit)
        try c.encode(lookahead, forKey: .lookahead); try c.encode(lookaheadL, forKey: .lookaheadL)
        try c.encode(entropyFloor, forKey: .entropyFloor); try c.encode(softmax, forKey: .softmax)
        try c.encode(softEps, forKey: .softEps); try c.encode(softTemp, forKey: .softTemp)
        try c.encode(lambdaExt, forKey: .lambdaExt); try c.encode(modes.map(\.description), forKey: .modes)
    }
}

/// CAVE-D: exact VoI, state-dependent cost, greedy parallel groups, chance-
/// constrained stopping, optional two-step lookahead and herd mitigation.
public struct CaveD: AcquisitionPolicy {
    public let name: String
    public let cfg: CaveDConfig
    public let voi: VoIEngine
    public let cost: CostEstimator
    public let world: World
    let z: Double
    var rng: SplitMix64

    public init(name: String = "caved", cfg: CaveDConfig, voi: VoIEngine, cost: CostEstimator, world: World, seed: UInt64) {
        self.name = name; self.cfg = cfg; self.voi = voi; self.cost = cost; self.world = world
        rng = SplitMix64(seed: seed)
        z = Stat.normalQuantile(1 - cfg.delta)
    }

    func key(_ p: PlannedAsk, _ s: AskerState) -> ObsKey { world.obsKey(p, asker: s.asker)! }

    /// U_t \ S: every not-yet-issued ask the asker can make.
    public func candidates(_ s: AskerState) -> [PlannedAsk] {
        var out: [PlannedAsk] = []
        let askerModel = world.canInfer(s.asker)
        for cam in world.cameras {
            let d = world.owner[cam]!
            for mode in cfg.modes {
                let a = Ask(camera: cam, mode: mode)
                if s.asked.contains(a) { continue }
                switch mode {
                case .think where !world.canInfer(d): continue
                case .show where !askerModel || d == s.asker: continue   // S of an own camera is a T
                case .text, .synth: continue
                default: break
                }
                out.append(world.plan(cam, mode, asker: s.asker))
            }
        }
        return out
    }

    func net(_ g: [PlannedAsk], _ s: AskerState, _ now: Double) -> Double {
        let v = voi.voi(s.b, s.q, keys: g.map { key($0, s) })
        let t = cost.makespan(g, asker: s.asker, nowMs: now).mean
        let by = g.reduce(0) { $0 + world.bytes.bytes($1, asker: s.asker) }
        let ext = cfg.lambdaExt == 0 ? 0 : g.reduce(0) { $0 + cost.externality($1, asker: s.asker) }
        return v - cfg.lambdaPerMs * t - cfg.muPerByte * by - cfg.lambdaPerMs * cfg.lambdaExt * ext
    }

    func feasible(_ g: [PlannedAsk], _ s: AskerState, _ now: Double) -> Bool {
        let (m, sd) = cost.makespan(g, asker: s.asker, nowMs: now)
        return now + m + z * sd <= s.deadlineMs
    }

    public func fallback(_ s: AskerState) -> Int { s.b.best(voi.U).action }

    public mutating func decide(_ s: AskerState, nowMs now: Double) -> Decision {
        let commit = Decision.commit(actionIndex: s.b.best(voi.U).action)
        let budget = cfg.maxAsks.map { $0 - s.asked.count } ?? Int.max
        guard budget > 0, now < s.deadlineMs else { return commit }

        // single-ask net values, best first (ties keep candidate order: deterministic)
        var scored = candidates(s).enumerated()
            .filter { feasible([$0.element], s, now) }
            .map { (i: $0.offset, p: $0.element, v: net([$0.element], s, now)) }
            .sorted { $0.v != $1.v ? $0.v > $1.v : $0.i < $1.i }
            .map { ($0.p, $0.v) }
        if let L = cfg.candidateLimit { scored = Array(scored.prefix(L)) }
        guard let top = scored.first else { return commit }

        if top.1 <= 0 {
            if cfg.lookahead, budget >= 2, s.b.entropy > cfg.entropyFloor,
               let u = lookahead(scored, s, now) { return .ask([u]) }
            return commit
        }

        // first ask: softmax among near-optimal candidates (herd mitigation)
        var first = top.0
        if cfg.softmax {
            let near = scored.filter { $0.1 >= top.1 - cfg.softEps }
            if near.count > 1 {
                let w = near.map { exp(($0.1 - top.1) / cfg.softTemp) }
                var r = rng.uniform() * w.reduce(0, +)
                for (i, c) in near.enumerated() { r -= w[i]; if r <= 0 { first = c.0; break } }
            }
        }

        // greedy group: add the ask with the largest marginal net gain, re-evaluating the
        // joint VoI and the joint makespan of the whole group each time
        var group = [first]
        var cur = net(group, s, now)
        while group.count < min(cfg.maxGroup, budget) {
            var bestAdd: (PlannedAsk, Double)?
            for (c, _) in scored where !group.contains(where: { $0.ask.camera == c.ask.camera }) {
                let g2 = group + [c]
                guard feasible(g2, s, now) else { continue }
                let v = net(g2, s, now)
                if v > cur + 1e-9, v > (bestAdd?.1 ?? -.infinity) { bestAdd = (c, v) }
            }
            guard let (c, v) = bestAdd else { break }
            group.append(c); cur = v
        }
        return .ask(group)
    }

    /// Two-step lookahead: no single ask pays off, but one may create value for a follow-up.
    func lookahead(_ scored: [(PlannedAsk, Double)], _ s: AskerState, _ now: Double) -> PlannedAsk? {
        let L = scored.prefix(cfg.lookaheadL).map { $0.0 }
        let base = s.b.best(voi.U).value
        var best: (PlannedAsk, Double)?
        for u in L {
            let k1 = key(u, s)
            let t1 = cost.makespan([u], asker: s.asker, nowMs: now).mean
            var ev = 0.0
            for o in 0..<voi.obs.outcomes.count {
                let L1 = voi.obs.lik(k1, o)
                let po = zip(s.q.p, L1).reduce(0) { $0 + $1.0 * $1.1 }
                if po < 1e-12 { continue }
                let (b1, q1) = voi.posterior(s.b, s.q, key: k1, o: o)
                let stop = b1.best(voi.U).value
                var v1 = stop
                for u2 in L where u2 != u && u2.ask.camera != u.ask.camera {
                    let g2 = cost.makespan([u2], asker: s.asker, nowMs: now + t1)
                    guard now + t1 + g2.mean + z * g2.sd <= s.deadlineMs else { continue }
                    v1 = max(v1, stop + voi.voi(b1, q1, keys: [key(u2, s)]) - cfg.lambdaPerMs * g2.mean)
                }
                ev += po * v1
            }
            let val = ev - base - cfg.lambdaPerMs * t1
            if val > (best?.1 ?? 0) { best = (u, val) }
        }
        return best?.0
    }
}
