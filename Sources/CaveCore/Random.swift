// Deterministic randomness and small numeric helpers.

import Foundation

/// SplitMix64: tiny, fast, and identical on every platform, so a seed reproduces a run
/// bit-for-bit on the Mac, on iOS and on Linux.
public struct SplitMix64: RandomNumberGenerator, Sendable {
    var x: UInt64
    public init(seed: UInt64) { x = seed }
    public mutating func next() -> UInt64 {
        x &+= 0x9E3779B97F4A7C15
        var z = x
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    /// Derives an independent stream seed from a base seed and labels (stable across runs,
    /// unlike `Hasher`, which is randomly seeded per process).
    public static func derive(_ base: UInt64, _ labels: UInt64...) -> UInt64 {
        var g = SplitMix64(seed: base)
        var s = g.next()
        for l in labels {
            var h = SplitMix64(seed: s ^ (l &* 0xD6E8FEB86659FD93))
            s = h.next()
        }
        return s
    }

    public static func label(_ s: String) -> UInt64 {
        // FNV-1a
        var h: UInt64 = 0xcbf29ce484222325
        for b in s.utf8 { h ^= UInt64(b); h = h &* 0x100000001b3 }
        return h
    }
}

extension RandomNumberGenerator {
    /// Uniform in (0, 1).
    public mutating func uniform() -> Double {
        Double(next() >> 11) * 0x1.0p-53 + 0x1.0p-54
    }
    public mutating func exponential(rate: Double) -> Double { -log(uniform()) / rate }
    public mutating func normal(mean: Double = 0, sd: Double = 1) -> Double {
        let u1 = uniform(), u2 = uniform()
        return mean + sd * (-2 * log(u1)).squareRoot() * cos(2 * Double.pi * u2)
    }
    public mutating func pick<T>(_ xs: [T]) -> T { xs[Int(uniform() * Double(xs.count)) % xs.count] }
}

public enum Stat {
    /// Φ⁻¹(p), Acklam's rational approximation (|error| < 1.2e-9).
    public static func normalQuantile(_ p: Double) -> Double {
        precondition(p > 0 && p < 1)
        let a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        let b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                 6.680131188771972e+01, -1.328068155288572e+01]
        let c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                 -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        let d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
        let lo = 0.02425, hi = 1 - lo
        if p < lo {
            let q = (-2 * log(p)).squareRoot()
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        }
        if p > hi {
            let q = (-2 * log(1 - p)).squareRoot()
            return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        }
        let q = p - 0.5, r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    }

    public static func quantile(_ xs: [Double], _ p: Double) -> Double {
        guard !xs.isEmpty else { return .nan }
        let s = xs.sorted()
        let h = Double(s.count - 1) * p
        let lo = Int(h.rounded(.down)), hi = min(lo + 1, s.count - 1)
        return s[lo] + (h - Double(lo)) * (s[hi] - s[lo])
    }
}
