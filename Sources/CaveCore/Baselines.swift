// Heuristic baselines. All implement `AcquisitionPolicy`, so the
// device app and the simulator run them through exactly the same code path as CAVE-D.
// Every policy commits the Bayes action under the fused posterior, except the text
// baseline, which commits what the asker's VLM synthesised.

import Foundation

/// Shared helpers.
struct BaselineBase {
    let world: World
    let voi: VoIEngine

    func commit(_ s: AskerState) -> Decision { .commit(actionIndex: s.b.best(voi.U).action) }

    /// T if the owner can infer, otherwise S if the asker can, otherwise P.
    func thinkOrFallback(_ cam: CameraID, _ s: AskerState) -> PlannedAsk {
        let d = world.owner[cam]!
        if world.canInfer(d) { return world.plan(cam, .think, asker: s.asker) }
        if world.canInfer(s.asker) && d != s.asker { return world.plan(cam, .show, asker: s.asker) }
        return world.plan(cam, .probe, asker: s.asker)
    }
}

/// Round 1: T on every camera; then commit. ("always think" / "ask all cameras")
public struct AlwaysThink: AcquisitionPolicy {
    public let name = "always_think"
    let base: BaselineBase
    public init(world: World, voi: VoIEngine) { base = BaselineBase(world: world, voi: voi) }
    public func fallback(_ s: AskerState) -> Int { s.b.best(base.voi.U).action }
    public mutating func decide(_ s: AskerState, nowMs: Double) -> Decision {
        if s.round > 0 || nowMs >= s.deadlineMs { return base.commit(s) }
        return .ask(base.world.cameras.map { base.thinkOrFallback($0, s) })
    }
}

/// Round 1: S on every remote camera (T on local cameras); then commit.
public struct AlwaysShow: AcquisitionPolicy {
    public let name = "always_show"
    let base: BaselineBase
    public init(world: World, voi: VoIEngine) { base = BaselineBase(world: world, voi: voi) }
    public func isApplicable(asker: DeviceID) -> Bool { base.world.canInfer(asker) }
    public func fallback(_ s: AskerState) -> Int { s.b.best(base.voi.U).action }
    public mutating func decide(_ s: AskerState, nowMs: Double) -> Decision {
        if s.round > 0 || nowMs >= s.deadlineMs { return base.commit(s) }
        return .ask(base.world.cameras.map { cam in
            base.world.owner[cam] == s.asker ? base.world.plan(cam, .think, asker: s.asker)
                                              : base.world.plan(cam, .show, asker: s.asker)
        })
    }
}

/// Round 1: P on every camera. Round 2: T on the `topCams` cameras with the highest probe
/// score. Then commit.
public struct ProbeTopK: AcquisitionPolicy {
    public let name = "probe_topk"
    let base: BaselineBase
    let topCams: Int
    public init(world: World, voi: VoIEngine, topCams: Int) {
        base = BaselineBase(world: world, voi: voi); self.topCams = topCams
    }
    public func fallback(_ s: AskerState) -> Int { s.b.best(base.voi.U).action }
    public mutating func decide(_ s: AskerState, nowMs: Double) -> Decision {
        if nowMs >= s.deadlineMs { return base.commit(s) }
        switch s.round {
        case 0: return .ask(base.world.cameras.map { base.world.plan($0, .probe, asker: s.asker) })
        case 1:
            let ranked = base.world.cameras.sorted {
                let a = s.probeScores[$0] ?? 0, b = s.probeScores[$1] ?? 0
                return a != b ? a > b : $0 < $1
            }
            let g = ranked.prefix(topCams).map { base.thinkOrFallback($0, s) }
            return g.isEmpty ? base.commit(s) : .ask(Array(g))
        default: return base.commit(s)
        }
    }
}

/// T on the asker's own cameras only; then commit.
public struct LocalOnly: AcquisitionPolicy {
    public let name = "local_only"
    let base: BaselineBase
    public init(world: World, voi: VoIEngine) { base = BaselineBase(world: world, voi: voi) }
    public func fallback(_ s: AskerState) -> Int { s.b.best(base.voi.U).action }
    public mutating func decide(_ s: AskerState, nowMs: Double) -> Decision {
        if s.round > 0 || nowMs >= s.deadlineMs { return base.commit(s) }
        let own = base.world.cameras(of: s.asker)
        if own.isEmpty { return base.commit(s) }
        let mode: Mode = base.world.canInfer(s.asker) ? .think : .probe
        return .ask(own.map { base.world.plan($0, mode, asker: s.asker) })
    }
}

/// Communication rule adapted from When2com / Where2comm: look locally first;
/// while the local confidence max_y b(y) is below θ, request T from the camera with the
/// highest relevance (probe) score. θ is tuned on the dev split.
public struct ThresholdComm: AcquisitionPolicy {
    public let name = "threshold"
    let base: BaselineBase
    let theta: Double
    public init(world: World, voi: VoIEngine, theta: Double) {
        base = BaselineBase(world: world, voi: voi); self.theta = theta
    }
    public func fallback(_ s: AskerState) -> Int { s.b.best(base.voi.U).action }
    public mutating func decide(_ s: AskerState, nowMs: Double) -> Decision {
        let w = base.world
        if nowMs >= s.deadlineMs { return base.commit(s) }
        if s.round == 0 {
            // local look + relevance scores of every remote camera
            var g = w.cameras(of: s.asker).map { w.canInfer(s.asker) ? w.plan($0, .think, asker: s.asker)
                                                                      : w.plan($0, .probe, asker: s.asker) }
            g += w.cameras.filter { w.owner[$0] != s.asker }.map { w.plan($0, .probe, asker: s.asker) }
            return .ask(g)
        }
        if s.b.maxProbability >= theta { return base.commit(s) }
        let remaining = w.cameras.filter { cam in
            !s.asked.contains(Ask(camera: cam, mode: .think)) && !s.asked.contains(Ask(camera: cam, mode: .show))
                && w.owner[cam] != s.asker
        }
        guard let next = remaining.max(by: {
            let a = s.probeScores[$0] ?? 0, b = s.probeScores[$1] ?? 0
            return a != b ? a < b : $0 > $1
        }) else { return base.commit(s) }
        let p = base.thinkOrFallback(next, s)
        return p.ask.mode == .probe ? base.commit(s) : .ask([p])
    }
}

/// Deterministic "ask the fastest device" rule used to provoke herding (E1/P3):
/// T on every camera of the device with the lowest calibrated per-crop service time.
public struct AskFastest: AcquisitionPolicy {
    public let name = "fastest"
    let base: BaselineBase
    let fastest: DeviceID
    public init(world: World, voi: VoIEngine, fastest: DeviceID) {
        base = BaselineBase(world: world, voi: voi); self.fastest = fastest
    }
    public func fallback(_ s: AskerState) -> Int { s.b.best(base.voi.U).action }
    public mutating func decide(_ s: AskerState, nowMs: Double) -> Decision {
        if s.round > 0 || nowMs >= s.deadlineMs { return base.commit(s) }
        let cams = base.world.cameras(of: fastest)
        return cams.isEmpty ? base.commit(s) : .ask(cams.map { base.world.plan($0, .think, asker: s.asker) })
    }
}

/// Deadline-aware variant of a fixed rule (prereg.md, "Deadline-aware fixed-rule baselines").
/// The rule decides as usual; of the asks it issues, those failing CAVE-D's chance constraint
/// are skipped. The constraint is CAVE-D's own (`CaveD.feasible`): with the asker's state cost
/// model and the same δ, a group may be issued only if now + E[makespan] + z·sd ≤ deadline,
/// z = Φ⁻¹(1 − δ). Asks are taken in the rule's order and each is kept only if the group of
/// asks kept so far, including it, still satisfies the constraint, so asks that queue behind
/// each other on one device are judged jointly. If the rule issues asks but none is kept, the
/// query commits the rule's fallback action. Commit decisions of the rule are unchanged.
public struct DeadlineAware: AcquisitionPolicy {
    public let name: String
    var inner: any AcquisitionPolicy
    let cost: CostEstimator
    let z: Double

    public init(name: String, inner: any AcquisitionPolicy, cost: CostEstimator, delta: Double) {
        self.name = name; self.inner = inner; self.cost = cost
        z = Stat.normalQuantile(1 - delta)
    }

    public func isApplicable(asker: DeviceID) -> Bool { inner.isApplicable(asker: asker) }
    public func fallback(_ s: AskerState) -> Int { inner.fallback(s) }

    /// The asks of `g` that are kept, in order.
    public func filter(_ g: [PlannedAsk], _ s: AskerState, nowMs now: Double) -> [PlannedAsk] {
        var kept: [PlannedAsk] = []
        for p in g {
            let (m, sd) = cost.makespan(kept + [p], asker: s.asker, nowMs: now)
            if now + m + z * sd <= s.deadlineMs { kept.append(p) }
        }
        return kept
    }

    public mutating func decide(_ s: AskerState, nowMs now: Double) -> Decision {
        let d = inner.decide(s, nowMs: now)
        guard case .ask(let g) = d else { return d }
        let kept = filter(g, s, nowMs: now)
        return kept.isEmpty ? .commit(actionIndex: inner.fallback(s)) : .ask(kept)
    }
}

/// Free-text collaboration baseline (LangCoop-style). Round 1: C on
/// every camera (responders describe their top-m candidates). Round 2: the asker's VLM
/// synthesises the descriptions into a zone or "none". The answer maps directly to an action:
/// zone z → dispatch(z); "none" → no action; unparseable → escalate. No Bayesian fusion.
public struct TextCollab: AcquisitionPolicy {
    public let name = "text"
    let base: BaselineBase
    public init(world: World, voi: VoIEngine) { base = BaselineBase(world: world, voi: voi) }
    public func isApplicable(asker: DeviceID) -> Bool { base.world.canInfer(asker) }
    public func fallback(_ s: AskerState) -> Int { s.b.best(base.voi.U).action }

    public static let synthAsk = Ask(camera: Ask.allCameras, mode: .synth)

    public func actionFor(synthOutcome o: Int) -> Int {
        let U = base.voi.U, K = base.world.zones
        if o < K, let a = U.index(of: .dispatch(zone: o)) { return a }
        if o == K, let a = U.index(of: .noAction) { return a }
        return U.index(of: .escalate) ?? 0
    }

    public mutating func decide(_ s: AskerState, nowMs: Double) -> Decision {
        if let o = s.observed[TextCollab.synthAsk] { return .commit(actionIndex: actionFor(synthOutcome: o)) }
        if nowMs >= s.deadlineMs { return .commit(actionIndex: fallback(s)) }
        switch s.round {
        case 0:
            return .ask(base.world.cameras.map { cam in
                base.world.canInfer(base.world.owner[cam]!) ? base.world.plan(cam, .text, asker: s.asker)
                                                             : base.world.plan(cam, .probe, asker: s.asker)
            })
        case 1:
            return .ask([PlannedAsk(ask: TextCollab.synthAsk, owner: s.asker, n: s.descriptions)])
        default:
            return .commit(actionIndex: fallback(s))
        }
    }
}
