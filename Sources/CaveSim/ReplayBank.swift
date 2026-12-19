// What the models actually said. Built from the Evidence Bank by
// `cave_analysis.replay_bank`. In the simulator, the outcome of every ask is determined by
// these recorded answers, never sampled from the observation model: policies decide with the
// model, but are evaluated on what really happened.

import CaveCore
import Foundation

public struct RecordedJudgment: Codable, Sendable, Hashable {
    public var zone: Int8
    public var answer: Answer
    /// P(yes) from first-token log-probabilities, if available (soft-observation ablation)
    public var pyes: Double?
    public init(zone: Int8, answer: Answer, pyes: Double? = nil) { self.zone = zone; self.answer = answer; self.pyes = pyes }

    // compact JSON: [zone, answer] or [zone, answer, pyes]
    public init(from d: Decoder) throws {
        var c = try d.unkeyedContainer()
        zone = try c.decode(Int8.self)
        answer = Answer(rawValue: try c.decode(UInt8.self)) ?? .unsure
        pyes = c.isAtEnd ? nil : try c.decodeNil() ? nil : try c.decode(Double.self)
    }
    public func encode(to e: Encoder) throws {
        var c = e.unkeyedContainer()
        try c.encode(zone); try c.encode(answer.rawValue)
        if let p = pyes { try c.encode(p) }
    }
}

public struct RecordedCamera: Codable, Sendable {
    public var camera: CameraID
    /// per zone, highest quantised relevance among the camera's candidates
    public var probe: [UInt8]
    /// per zone, number of candidates
    public var counts: [UInt8]?
    /// model tag ("2", "4", "8") → judgments of the top candidates in relevance order
    public var judge: [String: [RecordedJudgment]]
    /// JPEG bytes of the top candidates in relevance order
    public var crop_bytes: [Int]?
}

public struct ReplayEpisode: Codable, Sendable {
    public var episode: Int
    public var cams: [RecordedCamera]
    /// asker model tag → synthesised answer of the text baseline (zone index, K = none,
    /// K + 1 = unparseable)
    public var synth: [String: Int]?
    /// mean bytes of one free-text description (text baseline byte accounting)
    public var desc_bytes: Double?
}

/// Episodes joined with their recorded answers, indexed for the simulator.
public final class ReplayBank: Sendable {
    public let episodes: [Episode]
    let byEpisode: [Int: ReplayEpisode]
    let camIndex: [Int: [CameraID: Int]]
    public let zones: Int

    public init(episodes: [Episode], records: [ReplayEpisode], zones: Int) {
        let rec = Dictionary(records.map { ($0.episode, $0) }, uniquingKeysWith: { a, _ in a })
        self.episodes = episodes.filter { rec[$0.id] != nil }
        byEpisode = rec
        camIndex = rec.mapValues { r in Dictionary(r.cams.enumerated().map { ($1.camera, $0) }, uniquingKeysWith: { a, _ in a }) }
        self.zones = zones
    }

    public static func load(episodes: URL, bank: URL, zones: Int) throws -> ReplayBank {
        ReplayBank(episodes: try JSONL.read(Episode.self, from: episodes),
                   records: try JSONL.read(ReplayEpisode.self, from: bank), zones: zones)
    }

    public func record(_ e: Int) -> ReplayEpisode? { byEpisode[e] }

    func cam(_ e: Int, _ cam: CameraID) -> RecordedCamera? {
        guard let i = camIndex[e]?[cam] else { return nil }
        return byEpisode[e]!.cams[i]
    }

    func flagged(_ js: [RecordedJudgment], n: Int, threshold: Double?) -> [Int] {
        js.prefix(n).compactMap { j in
            guard j.zone >= 0 else { return nil }
            let yes = threshold.map { t in (j.pyes ?? (j.answer == .yes ? 1 : 0)) >= t } ?? (j.answer == .yes)
            return yes ? Int(j.zone) : nil
        }
    }

    /// Recorded outcome of an ask. `judge` is the model tag that judges (owner for T, asker
    /// for S). Missing records yield "nothing flagged".
    public func outcome(episode e: Int, ask p: PlannedAsk, judgeModel g: UInt8, meta: ObsMeta) -> Int {
        let os = OutcomeSpace(zones: zones)
        switch p.ask.mode {
        case .probe:
            guard let c = cam(e, p.ask.camera) else { return 0 }
            return os.summarizeProbe(maxScorePerZone: c.probe, threshold: meta.tauProbe)
        case .think, .show:
            guard let c = cam(e, p.ask.camera), let js = c.judge[String(g)] else { return 0 }
            return os.summarize(flaggedZones: flagged(js, n: p.n, threshold: meta.flagThreshold))
        case .text:
            return 0                                   // descriptions carry no discrete outcome
        case .synth:
            return byEpisode[e]?.synth?[String(g)] ?? (zones + 1)
        }
    }

    public func probeMax(episode e: Int, camera: CameraID) -> UInt8 {
        cam(e, camera)?.probe.max() ?? 0
    }

    public func cropBytes(episode e: Int, camera: CameraID, n: Int, fallback: Double) -> Int {
        guard let b = cam(e, camera)?.crop_bytes, !b.isEmpty else { return Int(fallback) * n }
        return b.prefix(n).reduce(0, +) + max(0, n - b.count) * Int(fallback)
    }
}
