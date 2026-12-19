// Tempered Bayesian fusion:
//     b_S(y) ∝ p0(y) · Π_{u∈S} P(o_u | y; θ_u)^α
//
// Policies keep two posteriors: the tempered b used for decisions, and the untempered q used
// for the predictive distribution of future observations. They coincide when α = 1.

import Foundation

public struct Belief: Sendable, Hashable {
    public private(set) var p: [Double]

    public init(prior: [Double]) {
        precondition(!prior.isEmpty && prior.allSatisfy { $0 >= 0 }, "invalid prior")
        p = prior
        normalize()
    }

    mutating func normalize() {
        let s = p.reduce(0, +)
        if s > 0 { for i in p.indices { p[i] /= s } }
        else { for i in p.indices { p[i] = 1 / Double(p.count) } }
    }

    /// b(y) ∝ b(y) · L(y)^α
    public func updated(_ lik: [Double], alpha: Double) -> Belief {
        var b = self
        if alpha == 1 {
            for y in b.p.indices { b.p[y] *= max(lik[y], 1e-12) }
        } else {
            for y in b.p.indices { b.p[y] *= pow(max(lik[y], 1e-12), alpha) }
        }
        b.normalize()
        return b
    }

    /// Bayes action a*(b) and its expected utility.
    public func best(_ U: UtilityMatrix) -> (action: Int, value: Double) {
        var bi = 0, bv = -Double.infinity
        for (a, row) in U.u.enumerated() {
            var v = 0.0
            for y in p.indices { v += row[y] * p[y] }
            if v > bv { bv = v; bi = a }
        }
        return (bi, bv)
    }

    public var entropy: Double { -p.reduce(0) { $0 + ($1 > 0 ? $1 * log($1) : 0) } }
    public var maxProbability: Double { p.max() ?? 0 }
}
