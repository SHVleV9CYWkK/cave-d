// Builds policies and cost models from declarative specs, so experiment configs (JSON) name
// policies instead of code, and the device app and the simulator construct them identically.

import Foundation

public enum CostKind: String, Codable, Sendable, CaseIterable {
    case state      // CAVE-D: state-aware, learned online, piggybacked state
    case stateFrozen = "state_frozen"   // state-aware, piggybacked state, calibration frozen (E4 ablation)
    case staticCal  = "static"   // frozen E1 calibration, queues and thermal ignored
    case homog      // every device assumed to be the reference (Mac) device
    case bytes      // γ · bytes
    case tokens     // γ · tokens
    case oracle     // true queues and thermal levels (simulator only)
}

public enum PolicyKind: String, Codable, Sendable, CaseIterable {
    case caved
    case alwaysThink = "always_think"
    case alwaysShow = "always_show"
    case probeTopK = "probe_topk"
    case localOnly = "local_only"
    case threshold
    case fastest
    case text
    case reference      // Bayes-optimal reference (simulator only, CaveSim.ReferencePolicy)
}

/// A named policy configuration, e.g.
/// `{"name": "caved_bytes", "kind": "caved", "cost": "bytes", "caved": {"lambda": 0.2}}`.
public struct PolicySpec: Codable, Sendable, Hashable {
    public var name: String
    public var kind: PolicyKind
    public var cost: CostKind = .state
    public var caved: CaveDConfig = CaveDConfig()
    /// θ of the threshold baseline
    public var theta: Double = 0.7
    /// number of cameras probed-then-thought by probe_topk
    public var topCams: Int = 2
    /// reference device of the homogeneous cost model
    public var homogDevice: DeviceID? = nil
    /// reference planner: ask budget and candidate limit L
    public var refBudget: Int = 3
    public var refL: Int = 6
    /// fixed rules only: skip asks that fail CAVE-D's chance constraint (`DeadlineAware`),
    /// with this spec's cost model (must be state-aware) and `caved.delta`
    public var deadlineAware = false

    public init(name: String, kind: PolicyKind, cost: CostKind = .state) {
        self.name = name; self.kind = kind; self.cost = cost
    }

    enum CodingKeys: String, CodingKey {
        case name, kind, cost, caved, theta, topCams = "top_cams", homogDevice = "homog_device",
             refBudget = "ref_budget", refL = "ref_l", deadlineAware = "deadline_aware"
    }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        name = try c.decode(String.self, forKey: .name)
        kind = try c.decode(PolicyKind.self, forKey: .kind)
        cost = try c.decodeIfPresent(CostKind.self, forKey: .cost) ?? .state
        caved = try c.decodeIfPresent(CaveDConfig.self, forKey: .caved) ?? CaveDConfig()
        theta = try c.decodeIfPresent(Double.self, forKey: .theta) ?? 0.7
        topCams = try c.decodeIfPresent(Int.self, forKey: .topCams) ?? 2
        homogDevice = try c.decodeIfPresent(DeviceID.self, forKey: .homogDevice)
        refBudget = try c.decodeIfPresent(Int.self, forKey: .refBudget) ?? 3
        refL = try c.decodeIfPresent(Int.self, forKey: .refL) ?? 6
        deadlineAware = try c.decodeIfPresent(Bool.self, forKey: .deadlineAware) ?? false
    }

    /// λ-independent policies make the same decisions for every λ; experiment runners use
    /// this to simulate them once per λ grid.
    public var dependsOnLambda: Bool { kind == .caved || kind == .reference }

    /// The same spec with λ (and the CAVE-D config) replaced.
    public func with(lambda: Double) -> PolicySpec { var s = self; s.caved.lambdaPerSec = lambda; return s }
}

public struct PolicyFactory: Sendable {
    public let world: World
    public let voi: VoIEngine
    public let costInit: CostInit

    public init(world: World, voi: VoIEngine, costInit: CostInit) {
        self.world = world; self.voi = voi; self.costInit = costInit
    }

    /// Cost model of one asker. It is shared by all of that asker's queries, so what it
    /// learns from one query carries over to the next.
    public func makeCost(_ spec: PolicySpec, asker: DeviceID,
                         localQueueMs: @escaping () -> Double = { 0 }) -> CostEstimator {
        func stateAware(_ o: CostOptions) -> StateAwareCost {
            StateAwareCost(peers: costInit.peerViews(asker: asker), local: asker, zones: world.zones,
                           cropBytes: world.cropBytes, textBytes: world.textBytes, options: o,
                           localQueueMs: localQueueMs)
        }
        switch spec.cost {
        case .state, .oracle:
            return stateAware(CostOptions())
        case .stateFrozen:
            var o = CostOptions(); o.learn = false
            return stateAware(o)
        case .staticCal:
            var o = CostOptions(); o.useQueues = false; o.useThermal = false; o.learn = false
            return stateAware(o)
        case .homog:
            var o = CostOptions(); o.useQueues = false; o.useThermal = false; o.learn = false
            o.homogeneousAs = spec.homogDevice ?? costInit.fastestDevice() ?? asker
            return stateAware(o)
        case .bytes:
            return ByteCost(gammaMsPerByte: costInit.byte_gamma ?? 0.01, zones: world.zones,
                            cropBytes: world.cropBytes, textBytes: world.textBytes)
        case .tokens:
            return TokenCost(gammaMsPerToken: costInit.token_gamma ?? 1.0)
        }
    }

    /// Policy instance for one query. `seed` drives the policy's own randomness (softmax).
    public func makePolicy(_ spec: PolicySpec, cost: CostEstimator, asker: DeviceID, seed: UInt64) throws -> AcquisitionPolicy {
        let rule = try makeRule(spec, cost: cost, asker: asker, seed: seed)
        guard spec.deadlineAware else { return rule }
        switch spec.kind {
        case .caved, .reference:
            throw CaveError.config("\(spec.name): deadline_aware applies to fixed rules only")
        default: break
        }
        guard cost is StateAwareCost else {
            throw CaveError.config("\(spec.name): deadline_aware needs a state-aware cost model, not \(spec.cost.rawValue)")
        }
        return DeadlineAware(name: spec.name, inner: rule, cost: cost, delta: spec.caved.delta)
    }

    func makeRule(_ spec: PolicySpec, cost: CostEstimator, asker: DeviceID, seed: UInt64) throws -> AcquisitionPolicy {
        switch spec.kind {
        case .caved:
            return CaveD(name: spec.name, cfg: spec.caved, voi: voi, cost: cost, world: world, seed: seed)
        case .alwaysThink: return AlwaysThink(world: world, voi: voi)
        case .alwaysShow: return AlwaysShow(world: world, voi: voi)
        case .probeTopK: return ProbeTopK(world: world, voi: voi, topCams: spec.topCams)
        case .localOnly: return LocalOnly(world: world, voi: voi)
        case .threshold: return ThresholdComm(world: world, voi: voi, theta: spec.theta)
        case .fastest:
            guard let d = costInit.fastestDevice(excluding: asker) else { throw CaveError.config("no device can infer") }
            return AskFastest(world: world, voi: voi, fastest: d)
        case .text: return TextCollab(world: world, voi: voi)
        case .reference:
            throw CaveError.config("the reference policy exists only in the simulator (CaveSim.ReferencePolicy)")
        }
    }
}
