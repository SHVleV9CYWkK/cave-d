// Read-only access to a device data pack. Every device receives only the
// cameras it hosts; the Mac's "pack_all" holds every camera and is used by cave-bank, so the
// Evidence Bank and the devices rank candidates with exactly the same code.
//
// Canonical ranking (shared with cave_analysis.prep.relevance):
//   rel = Σ_i double(img_i) · double(txt_i)    over float16 embeddings, accumulated in Double
//   key = floor(rel · 1e6 + 0.5)               sort by key descending, then candidate id ascending
// Products of two float16 values are exact in Double, so both implementations agree.

import CaveCore
import Foundation

public struct PackMeta: Codable, Sendable {
    public var dataset: String
    public var dim: Int
    public var count: Int
    public var cameras: [CameraID]
    public var zones: Int
    public var crop_w: Int?
    public var crop_h: Int?
    public var embedding_model: String?
    public var mean_crop_bytes: Double?
}

public struct PackCandidate: Codable, Sendable, Hashable {
    public var idx: Int            // row in img_emb.f16
    public var frame: Int
    public var camera: CameraID
    public var cand: UInt16
    public var zone: Int8
    public var bbox: [Float]
    public var crop: String
    public var bytes: Int?
    /// crop identifier shared with the Evidence Bank
    public var cropID: String { "\(frame)_\(camera)_\(cand)" }
}

public struct PackQuery: Codable, Sendable {
    public var qk: QueryKey
    public var text: String
    public var emb: [Float]
}

public final class PackStore: @unchecked Sendable {
    public let root: URL
    public let meta: PackMeta
    let byFrameCam: [Int: [PackCandidate]]          // key = frame * 256 + camera
    let emb: [UInt16]                              // float16 bit patterns
    let queries: [QueryKey: PackQuery]
    let qEmb: [QueryKey: [Double]]

    public init(root: URL) throws {
        self.root = root
        meta = try JSONDecoder().decode(PackMeta.self, from: Data(contentsOf: root.appendingPathComponent("pack_meta.json")))
        let cands = try JSONL.read(PackCandidate.self, from: root.appendingPathComponent("candidates.jsonl"))
        var g: [Int: [PackCandidate]] = [:]
        for c in cands { g[c.frame * 256 + Int(c.camera), default: []].append(c) }
        byFrameCam = g
        let raw = try Data(contentsOf: root.appendingPathComponent("img_emb.f16"))
        guard raw.count == meta.count * meta.dim * 2 else {
            throw CaveError.format("img_emb.f16 has \(raw.count) bytes, expected \(meta.count * meta.dim * 2)")
        }
        emb = raw.withUnsafeBytes { p in (0..<(raw.count / 2)).map { UInt16(littleEndian: p.load(fromByteOffset: $0 * 2, as: UInt16.self)) } }
        struct QF: Codable { var dim: Int; var queries: [PackQuery] }
        let qf = try JSONDecoder().decode(QF.self, from: Data(contentsOf: root.appendingPathComponent("queries.json")))
        queries = Dictionary(qf.queries.map { ($0.qk, $0) }, uniquingKeysWith: { a, _ in a })
        // round text embeddings through float16 so both implementations use identical values
        qEmb = queries.mapValues { $0.emb.map { Double(Float(Float16($0))) } }
    }

    public var cameras: [CameraID] { meta.cameras }
    public func url(_ rel: String) -> URL { root.appendingPathComponent(rel) }
    public func text(_ qk: QueryKey) -> String { queries[qk]?.text ?? "" }
    public func hasQuery(_ qk: QueryKey) -> Bool { queries[qk] != nil }

    public func candidates(frame: Int, camera: CameraID) -> [PackCandidate] { byFrameCam[frame * 256 + Int(camera)] ?? [] }

    public func relevance(_ c: PackCandidate, _ qk: QueryKey) -> Double {
        guard let t = qEmb[qk] else { return -1 }
        var s = 0.0
        let base = c.idx * meta.dim
        for i in 0..<meta.dim { s += Double(Float(Float16(bitPattern: emb[base + i]))) * t[i] }
        return s
    }

    /// Candidates sorted by the canonical ranking.
    public func ranked(frame: Int, camera: CameraID, queryKey qk: QueryKey) -> [(cand: PackCandidate, rel: Double)] {
        candidates(frame: frame, camera: camera)
            .map { ($0, relevance($0, qk)) }
            .sorted {
                let a = Int64((($0.1) * 1e6 + 0.5).rounded(.down)), b = Int64((($1.1) * 1e6 + 0.5).rounded(.down))
                return a != b ? a > b : $0.0.cand < $1.0.cand
            }
    }

    /// Probe P: per zone, highest quantised relevance and number of candidates.
    public func probe(frame: Int, camera: CameraID, queryKey qk: QueryKey, zones K: Int) -> (maxScore: [UInt8], count: [UInt8]) {
        var best = Array(repeating: UInt8(0), count: K)
        var n = Array(repeating: UInt8(0), count: K)
        for c in candidates(frame: frame, camera: camera) where c.zone >= 0 && Int(c.zone) < K {
            let q = ScoreQuantizer.quantize(Float(relevance(c, qk)))
            best[Int(c.zone)] = max(best[Int(c.zone)], q)
            n[Int(c.zone)] = n[Int(c.zone)] &+ 1
        }
        return (best, n)
    }

    public func crop(_ c: PackCandidate) throws -> Data { try Data(contentsOf: url(c.crop)) }
}
