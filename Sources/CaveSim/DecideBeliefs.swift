// Beliefs for the decide() benchmark (E7 appendix, CaveCore/DecideBench.swift).
//
// Every episode of a dataset starts from the same prior, so the benchmark starts its calls from
// beliefs CAVE-D actually decided from: for each sample, a random test episode and a random
// asker are run in Replay with `caved` (λ = 0.2, T_max = 5 s, idle testbed), and one of that
// query's decide() states is kept at random. States at the deadline (forced commit, no decision)
// are not kept.

import CaveCore
import Foundation

public enum DecideBeliefs {
    public static func sample(ctx: SimContext, count: Int, seed: UInt64 = 0, lambda: Double = 0.2, tmaxS: Double = 5,
                              split: String = "test", spec: PolicySpec = DecideBench.policies[0]) throws -> [DecideBench.BeliefSample] {
        let eps = ctx.bank.episodes.filter { $0.split == split }.sorted { $0.id < $1.id }
        guard !eps.isEmpty else { throw CaveError.config("decide beliefs: no \(split) episodes") }
        let askers = ctx.world.devices
        let spec = spec.with(lambda: lambda)
        var st = SimSettings(); st.tmaxMs = tmaxS * 1000
        var rng = SplitMix64(seed: SplitMix64.derive(seed, 0xBE11EF))
        var out: [DecideBench.BeliefSample] = []
        for i in 0..<count {
            let e = rng.pick(eps), a = rng.pick(askers)
            let sim = Simulation(ctx: ctx, settings: st, seed: SplitMix64.derive(seed, UInt64(e.id), UInt64(a), UInt64(i)))
            var states: [(AskerState, Double)] = []
            sim.onDecide = { s, now in if now < s.deadlineMs { states.append((s, now)) } }
            sim.addQuery(at: 0, asker: a, episode: e, spec: spec)
            sim.run()
            guard !states.isEmpty else { continue }
            let (s, now) = states[Int(rng.uniform() * Double(states.count)) % states.count]
            out.append(DecideBench.BeliefSample(episode: e.id, asker: a, round: s.round, remaining_ms: s.deadlineMs - now,
                                                b: s.b.p, q: s.q.p))
        }
        return out
    }
}
