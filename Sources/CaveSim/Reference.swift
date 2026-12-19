// Bayes-optimal reference policy π*.
//
// Exactly optimal within a restricted policy class: at most `budget` asks per query (3); at
// every decision point stop, or issue one ask, or two asks on different cameras; candidates
// limited to the L (6) best single asks under the current posterior. It uses the same
// observation model as CAVE-D but the simulator's true queue state (oracle cost). The value is
// computed by expectimax over the discrete outcomes. The policy re-plans after every round,
// so it is executed in the simulator against the Evidence Bank's real outcomes, exactly like
// every other policy.

import CaveCore
import Foundation

/// Memo shared by the reference policy across the seeds of one (episode, asker, λ, T_max)
/// work item. Keys contain the full observation history, the number of asks used and the
/// remaining time (0.1 ms buckets), so hits are exact up to that rounding.
public final class ReferenceCache {
    var table: [String: (Double, [PlannedAsk]?)] = [:]
    public private(set) var hits = 0, misses = 0
    public init() {}
    func get(_ k: String) -> (Double, [PlannedAsk]?)? {
        if let v = table[k] { hits += 1; return v }
        misses += 1; return nil
    }
    func put(_ k: String, _ v: (Double, [PlannedAsk]?)) { table[k] = v }
}

struct RefPlanner {
    let voi: VoIEngine
    let cost: CostEstimator
    let world: World
    let lambdaPerMs: Double
    let muPerByte: Double
    let budget: Int
    let L: Int
    let asker: DeviceID
    let deadline: Double
    let modes: [Mode]
    let cache: ReferenceCache

    func candidates(_ asked: Set<Ask>) -> [PlannedAsk] {
        var out: [PlannedAsk] = []
        for cam in world.cameras {
            let d = world.owner[cam]!
            for mode in modes where !asked.contains(Ask(camera: cam, mode: mode)) {
                if mode == .think && !world.canInfer(d) { continue }
                if mode == .show && (!world.canInfer(asker) || d == asker) { continue }
                out.append(world.plan(cam, mode, asker: asker))
            }
        }
        return out
    }

    func key(_ p: PlannedAsk) -> ObsKey { world.obsKey(p, asker: asker)! }

    func memoKey(_ history: [Ask: Int], _ asked: Set<Ask>, _ used: Int, _ t: Double) -> String {
        var parts = asked.map { a -> String in "\(a.camera).\(a.mode.rawValue)=\(history[a] ?? -1)" }
        parts.sort()
        return parts.joined(separator: ",") + "|\(used)|\(Int(((deadline - t) * 10).rounded()))"
    }

    /// (optimal value, optimal group; nil = stop)
    func plan(_ b: Belief, _ q: Belief, history: [Ask: Int], asked: Set<Ask>, used: Int, t: Double) -> (Double, [PlannedAsk]?) {
        let stop = b.best(voi.U).value
        guard used < budget else { return (stop, nil) }
        let mk = memoKey(history, asked, used, t)
        if let v = cache.get(mk) { return v }

        let singles = candidates(asked)
            .map { p -> (PlannedAsk, Double) in
                (p, voi.voi(b, q, keys: [key(p)]) - lambdaPerMs * cost.makespan([p], asker: asker, nowMs: t).mean)
            }
            .enumerated().sorted { $0.element.1 != $1.element.1 ? $0.element.1 > $1.element.1 : $0.offset < $1.offset }
            .prefix(L).map { $0.element.0 }
        var groups = singles.map { [$0] }
        if used + 2 <= budget {
            for i in singles.indices {
                for j in singles.indices where j > i && singles[i].ask.camera != singles[j].ask.camera {
                    groups.append([singles[i], singles[j]])
                }
            }
        }
        var best: (Double, [PlannedAsk]?) = (stop, nil)
        for g in groups {
            let dt = cost.makespan(g, asker: asker, nowMs: t).mean
            guard t + dt <= deadline else { continue }
            let asked2 = asked.union(g.map(\.ask))
            let bytes = g.reduce(0) { $0 + world.bytes.bytes($1, asker: asker) }
            let ev = expect(b, q, g[...], history) { b2, q2, h2 in
                plan(b2, q2, history: h2, asked: asked2, used: used + g.count, t: t + dt).0
            }
            let v = ev - lambdaPerMs * dt - muPerByte * bytes
            if v > best.0 + 1e-12 { best = (v, g) }
        }
        cache.put(mk, best)
        return best
    }

    /// Expectation over the joint outcome of a group.
    func expect(_ b: Belief, _ q: Belief, _ g: ArraySlice<PlannedAsk>, _ h: [Ask: Int],
                _ leaf: (Belief, Belief, [Ask: Int]) -> Double) -> Double {
        guard let p = g.first else { return leaf(b, q, h) }
        var ev = 0.0
        let k = key(p)
        for o in 0..<voi.obs.outcomes.count {
            let Lk = voi.obs.lik(k, o)
            var po = 0.0
            for y in q.p.indices { po += q.p[y] * Lk[y] }
            if po < voi.pruneBelow { continue }
            let (b2, q2) = voi.posterior(b, q, key: k, o: o)
            var h2 = h; h2[p.ask] = o
            ev += po * expect(b2, q2, g.dropFirst(), h2, leaf)
        }
        return ev
    }
}

public struct ReferencePolicy: AcquisitionPolicy {
    public let name: String
    let spec: PolicySpec
    let ctx: SimContext
    let cost: CostEstimator
    let cache: ReferenceCache

    public init(spec: PolicySpec, ctx: SimContext, cost: CostEstimator, cache: ReferenceCache?) {
        name = spec.name; self.spec = spec; self.ctx = ctx; self.cost = cost
        self.cache = cache ?? ReferenceCache()
    }

    public func fallback(_ s: AskerState) -> Int { s.b.best(ctx.voi.U).action }

    public mutating func decide(_ s: AskerState, nowMs: Double) -> Decision {
        let commit = Decision.commit(actionIndex: s.b.best(ctx.voi.U).action)
        guard nowMs < s.deadlineMs else { return commit }
        let planner = RefPlanner(voi: ctx.voi, cost: cost, world: ctx.world, lambdaPerMs: spec.caved.lambdaPerMs,
                                 muPerByte: spec.caved.muPerByte, budget: spec.refBudget, L: spec.refL,
                                 asker: s.asker, deadline: s.deadlineMs, modes: spec.caved.modes, cache: cache)
        let (_, g) = planner.plan(s.b, s.q, history: s.observed, asked: s.asked, used: s.asked.count, t: nowMs)
        return g.map { .ask($0) } ?? commit
    }
}
