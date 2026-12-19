// Core vocabulary of GEA-H: queries, asks, candidates, observations,
// actions and the utility matrix.
//
// Conventions used throughout the code base
//   * hypotheses y ∈ {0, …, K−1} are ground zones, y = K means "target absent" (∅);
//   * discrete outcomes o ∈ {0, …, K+1}: 0 = no zone flagged, 1…K = exactly zone o−1
//     flagged, K+1 = more than one zone flagged (see `OutcomeSpace`);
//   * all times are milliseconds, all utilities are in the units of the utility matrix.

import Foundation

public typealias DeviceID = UInt8
public typealias CameraID = UInt8
public typealias QueryKey = UInt32

/// Ask modes.
///
/// `probe` (P), `think` (T) and `show` (S) form the action space of CAVE-D. `text` (C) and
/// `synth` are only used by the free-text collaboration baseline: `text` asks a responder to
/// describe its top-m candidates, `synth` is the asker's local text-only synthesis step.
public enum Mode: UInt8, Codable, Sendable, CaseIterable, CustomStringConvertible {
    case probe = 0, think = 1, show = 2, text = 3, synth = 4

    public var description: String { Mode.names[Int(rawValue)] }
    public static let names = ["P", "T", "S", "C", "Y"]

    public init?(name: String) {
        guard let i = Mode.names.firstIndex(of: name.uppercased()) else { return nil }
        self.init(rawValue: UInt8(i))
    }
}

/// One ask u = (i, r).
public struct Ask: Hashable, Codable, Sendable, CustomStringConvertible {
    public let camera: CameraID
    public let mode: Mode
    public init(camera: CameraID, mode: Mode) { self.camera = camera; self.mode = mode }

    /// Camera id used by asks that are not about a single camera (`synth`).
    public static let allCameras: CameraID = 255
    public var description: String { "\(mode)\(camera)" }
}

/// A VLM judgment of one crop. Raw values are part of the wire format.
public enum Answer: UInt8, Codable, Sendable { case no = 0, yes = 1, unsure = 2 }

public struct Candidate: Codable, Sendable, Hashable {
    public let id: UInt16
    public let camera: CameraID
    public let zone: Int8              // −1: foot point outside every zone
    public let bbox: SIMD4<Float>      // normalised x, y, w, h (top-left origin)
    public var relevance: Float        // cosine similarity to the query text
    public init(id: UInt16, camera: CameraID, zone: Int8, bbox: SIMD4<Float>, relevance: Float) {
        self.id = id; self.camera = camera; self.zone = zone; self.bbox = bbox; self.relevance = relevance
    }
}

public struct CandidateJudgment: Codable, Sendable, Hashable {
    public let candidateID: UInt16
    public let zone: Int8
    public let answer: Answer
    public init(candidateID: UInt16, zone: Int8, answer: Answer) {
        self.candidateID = candidateID; self.zone = zone; self.answer = answer
    }
}

/// The discrete observation space shared by P, T and S.
public struct OutcomeSpace: Sendable, Hashable {
    public let zones: Int
    public init(zones: Int) { self.zones = zones }

    /// |O| = K + 2
    public var count: Int { zones + 2 }
    /// |Y| = K + 1
    public var hypothesisCount: Int { zones + 1 }
    /// index of the hypothesis "target absent"
    public var absent: Int { zones }
    /// index of the outcome "several zones flagged"
    public var multiple: Int { zones + 1 }

    public func summarize<S: Sequence>(flaggedZones: S) -> Int where S.Element == Int {
        var first = -1
        for z in flaggedZones where z >= 0 && z < zones {
            if first < 0 { first = z } else if z != first { return zones + 1 }
        }
        return first < 0 ? 0 : first + 1
    }

    /// T / S: zones of the candidates the VLM answered "yes" for.
    public func summarize(_ js: [CandidateJudgment]) -> Int {
        summarize(flaggedZones: js.lazy.filter { $0.answer == .yes && $0.zone >= 0 }.map { Int($0.zone) })
    }

    /// P: zones whose (quantised) maximum relevance reaches the probe threshold τ_P.
    public func summarizeProbe(maxScorePerZone s: [UInt8], threshold tau: UInt8) -> Int {
        summarize(flaggedZones: s.indices.lazy.filter { s[$0] >= tau })
    }

    /// The single zone named by an outcome, if any.
    public func zone(ofOutcome o: Int) -> Int? { (o >= 1 && o <= zones) ? o - 1 : nil }
}

/// Relevance scores travel as UInt8. Cosine similarity in [−1, 1]
/// is mapped linearly onto 0…255; the same mapping is used by the Python pipeline.
public enum ScoreQuantizer {
    public static func quantize(_ cos: Float) -> UInt8 {
        let x = ((Double(cos) + 1) / 2 * 255).rounded()
        return UInt8(max(0, min(255, x)))
    }
    public static func dequantize(_ q: UInt8) -> Float { Float(q) / 255 * 2 - 1 }
}

public enum Action: Hashable, Codable, Sendable, CustomStringConvertible {
    case dispatch(zone: Int), escalate, noAction
    public var description: String {
        switch self {
        case .dispatch(let z): return "dispatch\(z)"
        case .escalate: return "escalate"
        case .noAction: return "none"
        }
    }
}

/// Entries of the T1 utility matrix. Kept as named fields so that the ±50 %
/// sensitivity analysis can perturb one entry at a time.
public struct T1Utilities: Codable, Sendable, Hashable {
    public var hit = 1.0                 // dispatch to the target's zone
    public var wrongZone = -0.3          // dispatch elsewhere while the target is present
    public var falseDispatch = -0.3      // dispatch while the target is absent
    public var escalatePresent = 0.3
    public var escalateAbsent = -0.2
    public var miss = -1.0               // no action while the target is present
    public var correctReject = 0.0       // no action while the target is absent
    public init() {}
}

/// U(a, y), rows indexed by action, columns by hypothesis.
public struct UtilityMatrix: Sendable {
    public let actions: [Action]
    public let u: [[Double]]

    public init(actions: [Action], u: [[Double]]) {
        precondition(actions.count == u.count)
        self.actions = actions; self.u = u
    }

    public static func t1(zones K: Int, values v: T1Utilities = T1Utilities()) -> UtilityMatrix {
        var acts: [Action] = (0..<K).map { .dispatch(zone: $0) }
        acts += [.escalate, .noAction]
        let rows: [[Double]] = acts.map { a in
            (0...K).map { y in
                let absent = (y == K)
                switch a {
                case .dispatch(let z): return absent ? v.falseDispatch : (z == y ? v.hit : v.wrongZone)
                case .escalate:        return absent ? v.escalateAbsent : v.escalatePresent
                case .noAction:        return absent ? v.correctReject : v.miss
                }
            }
        }
        return UtilityMatrix(actions: acts, u: rows)
    }

    public func index(of a: Action) -> Int? { actions.firstIndex(of: a) }
    public func utility(action a: Int, truth y: Int) -> Double { u[a][y] }
}
