// Observation model P(o | y; θ_{g,i,r,n}).
//
// Learned offline by `analysis/cave_analysis/obs_model.py` from the Evidence Bank and loaded
// unchanged on every device and in the simulator. One (K+1) × (K+2) confusion matrix per
// key (judging model g, camera i, mode r, number of judged candidates n).

import Foundation

public struct ObsKey: Hashable, Sendable, CustomStringConvertible {
    public let model: UInt8          // model that produced the judgment (0 for probes)
    public let camera: CameraID
    public let mode: Mode
    public let n: UInt8              // m for T, k for S, 0 for P
    public init(model: UInt8, camera: CameraID, mode: Mode, n: UInt8) {
        self.model = model; self.camera = camera; self.mode = mode; self.n = n
    }
    /// Key format shared with the Python pipeline: "g-i-r-n".
    public var string: String { "\(model)-\(camera)-\(mode.rawValue)-\(n)" }
    public var description: String { string }

    public init?(string s: String) {
        let p = s.split(separator: "-").compactMap { UInt8($0) }
        guard p.count == 4, let mode = Mode(rawValue: p[2]) else { return nil }
        self.init(model: p[0], camera: p[1], mode: mode, n: p[3])
    }
}

/// Metadata written by the Python builder; needed to turn raw Evidence-Bank answers into
/// the same discrete outcomes the model was fitted on.
public struct ObsMeta: Codable, Sendable, Hashable {
    public var tauProbe: UInt8 = 128          // quantised probe threshold τ_P
    public var m: Int = 4
    public var k: Int = 2
    /// nil: a candidate is flagged iff the VLM answered "yes" (main setting).
    /// x:   flagged iff P(yes | first token) ≥ x (soft-observation ablation, §9.6).
    public var flagThreshold: Double? = nil
    public var source: String? = nil          // dataset / split the model was fitted on
    public init() {}

    enum CodingKeys: String, CodingKey { case tauProbe = "tau_p_q", m, k, flagThreshold = "flag_threshold", source }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        tauProbe = try c.decodeIfPresent(UInt8.self, forKey: .tauProbe) ?? 128
        m = try c.decodeIfPresent(Int.self, forKey: .m) ?? 4
        k = try c.decodeIfPresent(Int.self, forKey: .k) ?? 2
        flagThreshold = try c.decodeIfPresent(Double.self, forKey: .flagThreshold)
        source = try c.decodeIfPresent(String.self, forKey: .source)
    }
}

public final class ObsModel: Sendable {
    public let zones: Int
    /// fusion temperature α ∈ (0, 1]
    public let alpha: Double
    public let meta: ObsMeta
    /// [key][o][y] — transposed for fast likelihood look-ups
    private let lik: [ObsKey: [[Double]]]
    private let uninformative: [Double]

    public var outcomes: OutcomeSpace { OutcomeSpace(zones: zones) }
    public var keys: [ObsKey] { Array(lik.keys) }

    /// - Parameter table: key → rows [y][o], each row summing to 1.
    public init(zones: Int, alpha: Double, table: [ObsKey: [[Double]]], meta: ObsMeta = ObsMeta()) {
        self.zones = zones; self.alpha = alpha; self.meta = meta
        var t: [ObsKey: [[Double]]] = [:]
        for (k, rows) in table {
            precondition(rows.count == zones + 1 && rows.allSatisfy { $0.count == zones + 2 },
                         "confusion matrix \(k) must be (K+1) x (K+2)")
            t[k] = (0..<(zones + 2)).map { o in rows.map { $0[o] } }
        }
        lik = t
        uninformative = Array(repeating: 1, count: zones + 1)
    }

    /// L(y) = P(o | y). Keys without a fitted matrix are treated as uninformative.
    @inline(__always)
    public func lik(_ k: ObsKey, _ o: Int) -> [Double] { lik[k]?[o] ?? uninformative }

    public func has(_ k: ObsKey) -> Bool { lik[k] != nil }

    /// The matrix as rows [y][o] (for tests and diagnostics).
    public func matrix(_ k: ObsKey) -> [[Double]]? {
        guard let t = lik[k] else { return nil }
        return (0...zones).map { y in t.map { $0[y] } }
    }

    // MARK: JSON

    struct File: Codable {
        var zones: Int
        var alpha: Double
        var table: [String: [[Double]]]
        var meta: ObsMeta?
    }

    public static func load(_ url: URL) throws -> ObsModel {
        let f = try JSONDecoder().decode(File.self, from: Data(contentsOf: url))
        var t: [ObsKey: [[Double]]] = [:]
        for (s, m) in f.table {
            guard let k = ObsKey(string: s) else { throw CaveError.format("bad observation-model key \(s)") }
            t[k] = m
        }
        return ObsModel(zones: f.zones, alpha: f.alpha, table: t, meta: f.meta ?? ObsMeta())
    }

    public func jsonData() throws -> Data {
        var t: [String: [[Double]]] = [:]
        for k in lik.keys { t[k.string] = matrix(k) }
        let enc = JSONEncoder(); enc.outputFormatting = [.sortedKeys]
        return try enc.encode(File(zones: zones, alpha: alpha, table: t, meta: meta))
    }

    /// Same model with a different fusion temperature (α = 1 ablation, E5 re-calibration).
    public func with(alpha a: Double) -> ObsModel {
        var t: [ObsKey: [[Double]]] = [:]
        for k in lik.keys { t[k] = matrix(k) }
        return ObsModel(zones: zones, alpha: a, table: t, meta: meta)
    }
}

public enum CaveError: Error, CustomStringConvertible {
    case format(String)
    case config(String)
    public var description: String {
        switch self {
        case .format(let s): return "format error: \(s)"
        case .config(let s): return "configuration error: \(s)"
        }
    }
}
