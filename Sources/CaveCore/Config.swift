// File formats shared by the app, the simulator and the Python pipeline.
// See docs/DATA_FORMATS.md for the authoritative description of every field.

import Foundation

/// One query (episode) of `episodes.jsonl`.
public struct Episode: Codable, Sendable, Hashable {
    public var id: Int
    public var dataset: String
    public var frame: Int
    public var target: Int              // identity id, −1 for negative queries
    public var zone: Int                // ground truth y; K = absent
    public var qk: QueryKey             // query-table key
    public var text: String
    public var distractors: Int
    public var split: String            // train / dev / test
    public var cluster: String          // identity × time block (statistical unit)
    public var prior: [Double]

    public init(id: Int, dataset: String, frame: Int, target: Int, zone: Int, qk: QueryKey, text: String,
                distractors: Int, split: String, cluster: String, prior: [Double]) {
        self.id = id; self.dataset = dataset; self.frame = frame; self.target = target; self.zone = zone
        self.qk = qk; self.text = text; self.distractors = distractors; self.split = split
        self.cluster = cluster; self.prior = prior
    }
}

/// Calibrated cost-model initial values (`cost_init.json`, produced from E1 by
/// `cave_analysis.cost_model`).
public struct CostInit: Codable, Sendable {
    public struct LinearService: Codable, Sendable, Hashable {
        public var a: Double
        public var c: Double
        public var sd: Double
        public init(a: Double, c: Double, sd: Double) { self.a = a; self.c = c; self.sd = sd }
    }
    public struct Device: Codable, Sendable {
        public var id: DeviceID
        public var name: String
        public var model: UInt8
        /// kind → per-thermal-level parameters (missing levels are derived from level 0)
        public var service: [String: [LinearService]]
        public var probe_ms: Double?
        public init(id: DeviceID, name: String, model: UInt8, service: [String: [LinearService]], probe_ms: Double? = nil) {
            self.id = id; self.name = name; self.model = model; self.service = service; self.probe_ms = probe_ms
        }
    }
    public struct Link: Codable, Sendable {
        public var from: DeviceID
        public var to: DeviceID
        public var rtt_ms: Double
        public var bytes_per_ms: Double
        public init(from: DeviceID, to: DeviceID, rtt_ms: Double, bytes_per_ms: Double) {
            self.from = from; self.to = to; self.rtt_ms = rtt_ms; self.bytes_per_ms = bytes_per_ms
        }
    }
    public var devices: [Device]
    public var links: [Link]? = nil
    public var default_rtt_ms: Double? = nil
    public var default_bytes_per_ms: Double? = nil
    /// multiplicative slow-down per thermal level, used where a level was not observed
    public var thermal_slowdown: [Double]? = nil
    /// least-squares scales of the byte and token baselines (ms per byte / per token)
    public var byte_gamma: Double? = nil
    public var token_gamma: Double? = nil
    public var rls_forget: Double? = nil

    public init(devices: [Device]) { self.devices = devices }

    public static func load(_ url: URL) throws -> CostInit {
        try JSONDecoder().decode(CostInit.self, from: Data(contentsOf: url))
    }

    public func device(_ id: DeviceID) -> Device? { devices.first { $0.id == id } }

    public func link(_ a: DeviceID, _ b: DeviceID) -> (rtt: Double, bw: Double) {
        let l = links?.first { ($0.from == a && $0.to == b) } ?? links?.first { ($0.from == b && $0.to == a) }
        return (l?.rtt_ms ?? default_rtt_ms ?? 8, l?.bytes_per_ms ?? default_bytes_per_ms ?? 2500)
    }

    /// Per-level RLS initialised from the calibration.
    public func rls(_ d: Device, kind: JobKind) -> [RLS2] {
        let slow = thermal_slowdown ?? [1.0, 1.1, 1.3, 1.6]
        let forget = rls_forget ?? 0.98
        guard let lv = d.service[kind.rawValue], let base = lv.first else {
            return []
        }
        return (0..<4).map { t in
            if t < lv.count { return RLS2(a: lv[t].a, c: lv[t].c, sd: lv[t].sd, forget: forget) }
            let f = slow[min(t, slow.count - 1)] / slow[0]
            return RLS2(a: base.a * f, c: base.c * f, sd: base.sd * f, forget: forget)
        }
    }

    /// The asker's initial view of every device.
    public func peerViews(asker: DeviceID) -> [DeviceID: PeerView] {
        var out: [DeviceID: PeerView] = [:]
        for d in devices {
            var svc: [JobKind: [RLS2]] = [:]
            for k in JobKind.allCases { let r = rls(d, kind: k); if !r.isEmpty { svc[k] = r } }
            let l = link(asker, d.id)
            out[d.id] = PeerView(id: d.id, hasModel: d.model != 0, service: svc, probeMs: d.probe_ms ?? 5,
                                 rttMs: d.id == asker ? 0 : l.rtt, bytesPerMs: l.bw)
        }
        return out
    }

    /// Device with the lowest calibrated per-crop judge time (AskFastest baseline).
    public func fastestDevice(excluding: DeviceID? = nil) -> DeviceID? {
        devices.filter { $0.model != 0 && $0.id != excluding }
            .min { (rls($0, kind: .judge).first?.predict(1) ?? .infinity) < (rls($1, kind: .judge).first?.predict(1) ?? .infinity) }?.id
    }
}

public enum JSONL {
    public static func read<T: Decodable>(_ type: T.Type, from url: URL) throws -> [T] {
        let text = try String(contentsOf: url, encoding: .utf8)
        let dec = JSONDecoder()
        var out: [T] = []
        for (i, line) in text.split(separator: "\n", omittingEmptySubsequences: true).enumerated() {
            do { out.append(try dec.decode(T.self, from: Data(line.utf8))) }
            catch { throw CaveError.format("\(url.lastPathComponent):\(i + 1): \(error)") }
        }
        return out
    }
}
