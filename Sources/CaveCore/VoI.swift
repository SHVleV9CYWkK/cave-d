// Exact value of information:
//
//   VoI(u | b) = Σ_o P(o | q, u) · max_a Σ_y b^{u,o}(y) U(a, y)  −  max_a Σ_y b(y) U(a, y)
//
// with P(o | q, u) = Σ_y q(y) P(o | y; θ_u). |Y| ≤ K+1 and |O| = K+2, so the expectation is
// enumerated exactly. For a group of simultaneously issued asks the joint outcome is
// enumerated recursively ((K+2)^|group| leaves; |group| ≤ 3 in practice).

import Foundation

public struct VoIEngine: Sendable {
    public let obs: ObsModel
    public let U: UtilityMatrix
    /// branches whose predictive probability is below this are skipped
    public var pruneBelow = 1e-9

    public init(obs: ObsModel, U: UtilityMatrix) {
        precondition(U.u.allSatisfy { $0.count == obs.zones + 1 }, "utility matrix / observation model mismatch")
        self.obs = obs; self.U = U
    }

    /// VoI(S | b): expected increase of the Bayes-action value from observing all keys.
    public func voi(_ b: Belief, _ q: Belief, keys: [ObsKey]) -> Double {
        max(0, expectedBest(b, q, keys[...]) - b.best(U).value)
    }

    /// E_o[ max_a E_{b^{o}}[U] ]
    public func expectedBest(_ b: Belief, _ q: Belief, _ ks: ArraySlice<ObsKey>) -> Double {
        guard let k = ks.first else { return b.best(U).value }
        var ev = 0.0
        let rest = ks.dropFirst()
        for o in 0..<obs.outcomes.count {
            let L = obs.lik(k, o)
            var po = 0.0
            for y in q.p.indices { po += q.p[y] * L[y] }      // P(o | q)
            if po < pruneBelow { continue }
            ev += po * expectedBest(b.updated(L, alpha: obs.alpha), q.updated(L, alpha: 1), rest)
        }
        return ev
    }

    /// Predictive distribution P(o | q, key).
    public func predictive(_ q: Belief, key: ObsKey) -> [Double] {
        (0..<obs.outcomes.count).map { o in
            let L = obs.lik(key, o)
            return zip(q.p, L).reduce(0) { $0 + $1.0 * $1.1 }
        }
    }

    /// Posterior pair after observing outcome o of `key`.
    public func posterior(_ b: Belief, _ q: Belief, key: ObsKey, o: Int) -> (Belief, Belief) {
        let L = obs.lik(key, o)
        return (b.updated(L, alpha: obs.alpha), q.updated(L, alpha: 1))
    }
}
