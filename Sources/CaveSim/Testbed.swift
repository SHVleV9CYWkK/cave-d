// Measured device and network profiles driving the simulator.
// Produced from E1/E4 logs by `cave_analysis.cost_model` (`testbed.json`).

import CaveCore
import Foundation

/// Service-time distribution of one job kind at one thermal level.
public struct ServiceProfile: Codable, Sendable {
    public var a: Double
    public var c: Double
    public var sd: Double
    /// measured service times keyed by number of crops ("1", "2", "4", …); resampled with
    /// replacement when present, otherwise a + c·j + N(0, sd²). A profile with c = 0 does not
    /// depend on the job size (synth jobs, logged with size 1): its only sample set is used for
    /// every size.
    public var samples: [String: [Double]]? = nil
    public init(a: Double, c: Double, sd: Double, samples: [String: [Double]]? = nil) {
        self.a = a; self.c = c; self.sd = sd; self.samples = samples
    }
    func measured(_ j: Int) -> [Double]? {
        if let s = samples?[String(j)], !s.isEmpty { return s }
        if c == 0, let all = samples, all.count == 1, let s = all.values.first, !s.isEmpty { return s }
        return nil
    }
    public func mean(_ j: Int) -> Double {
        if let s = measured(j) { return s.reduce(0, +) / Double(s.count) }
        return max(1, a + c * Double(j))
    }
    func sample(_ j: Int, _ rng: inout SplitMix64) -> Double {
        if let s = measured(j) { return s[Int(rng.uniform() * Double(s.count)) % s.count] }
        return max(1, rng.normal(mean: a + c * Double(j), sd: sd))
    }
    func scaled(_ f: Double) -> ServiceProfile {
        ServiceProfile(a: a * f, c: c * f, sd: sd * f, samples: samples?.mapValues { $0.map { $0 * f } })
    }
}

/// Heat accumulator driven by the busy fraction: while busy
/// dH/dt = 1 − k·H, while idle dH/dt = −k·H (H in busy-seconds); the thermal level is the
/// number of thresholds H has reached. No thresholds: the device never throttles.
public struct ThermalModel: Codable, Sendable {
    public var cool_per_s: Double = 0.002
    public var thresholds: [Double] = []
    public init(cool_per_s: Double = 0.002, thresholds: [Double] = []) {
        self.cool_per_s = cool_per_s; self.thresholds = thresholds
    }
    enum CodingKeys: String, CodingKey { case cool_per_s, thresholds }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        cool_per_s = try c.decodeIfPresent(Double.self, forKey: .cool_per_s) ?? 0.002
        thresholds = try c.decodeIfPresent([Double].self, forKey: .thresholds) ?? []
    }
    func advance(_ h: Double, busy: Bool, dtMs: Double) -> Double {
        let dt = dtMs / 1000, k = cool_per_s
        guard k > 0 else { return busy ? h + dt : h }
        let target = busy ? 1 / k : 0
        return target + (h - target) * exp(-k * dt)
    }
    func level(_ h: Double) -> Int { min(3, thresholds.filter { h >= $0 }.count) }
}

public struct DeviceProfile: Codable, Sendable {
    public var id: DeviceID
    public var name: String
    public var model: UInt8
    /// kind → per-thermal-level profiles
    public var service: [String: [ServiceProfile]]
    public var thermal: ThermalModel = ThermalModel()
    public var probe_ms: Double = 5
    public init(id: DeviceID, name: String, model: UInt8, service: [String: [ServiceProfile]],
                thermal: ThermalModel = ThermalModel(), probe_ms: Double = 5) {
        self.id = id; self.name = name; self.model = model; self.service = service
        self.thermal = thermal; self.probe_ms = probe_ms
    }
    enum CodingKeys: String, CodingKey { case id, name, model, service, thermal, probe_ms }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        id = try c.decode(DeviceID.self, forKey: .id)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? "dev\(id)"
        model = try c.decodeIfPresent(UInt8.self, forKey: .model) ?? 0
        service = try c.decodeIfPresent([String: [ServiceProfile]].self, forKey: .service) ?? [:]
        thermal = try c.decodeIfPresent(ThermalModel.self, forKey: .thermal) ?? ThermalModel()
        probe_ms = try c.decodeIfPresent(Double.self, forKey: .probe_ms) ?? 5
    }

    func profile(_ kind: JobKind, level: Int) -> ServiceProfile? {
        guard let lv = service[kind.rawValue], !lv.isEmpty else { return nil }
        if level < lv.count { return lv[level] }
        let slow = [1.0, 1.1, 1.3, 1.6]
        return lv[0].scaled(slow[min(level, 3)])
    }
}

public struct LinkProfile: Codable, Sendable {
    public var from: DeviceID
    public var to: DeviceID
    public var rtt_ms: [Double]
    public var bytes_per_ms: [Double]
    public init(from: DeviceID, to: DeviceID, rtt_ms: [Double], bytes_per_ms: [Double]) {
        self.from = from; self.to = to; self.rtt_ms = rtt_ms; self.bytes_per_ms = bytes_per_ms
    }
}

/// Network conditions applied on top of the measured links (E5 unseen-network transfer:
/// e.g. extra 50 ms, 3 Mbit/s uplink cap = 375 bytes/ms, 1 % loss).
public struct NetworkOverride: Codable, Sendable, Hashable {
    public var extra_rtt_ms: Double = 0
    public var bw_cap_bytes_per_ms: Double? = nil
    public var loss: Double = 0
    public var rto_ms: Double = 200
    public init() {}
    enum CodingKeys: String, CodingKey { case extra_rtt_ms, bw_cap_bytes_per_ms, loss, rto_ms }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        extra_rtt_ms = try c.decodeIfPresent(Double.self, forKey: .extra_rtt_ms) ?? 0
        bw_cap_bytes_per_ms = try c.decodeIfPresent(Double.self, forKey: .bw_cap_bytes_per_ms)
        loss = try c.decodeIfPresent(Double.self, forKey: .loss) ?? 0
        rto_ms = try c.decodeIfPresent(Double.self, forKey: .rto_ms) ?? 200
    }
}

public struct Testbed: Codable, Sendable {
    public var devices: [DeviceProfile]
    public var links: [LinkProfile] = []
    public var default_link: LinkProfile? = nil
    public var network: NetworkOverride? = nil

    public init(devices: [DeviceProfile], links: [LinkProfile] = [], default_link: LinkProfile? = nil) {
        self.devices = devices; self.links = links; self.default_link = default_link
    }
    enum CodingKeys: String, CodingKey { case devices, links, default_link, network }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        devices = try c.decode([DeviceProfile].self, forKey: .devices)
        links = try c.decodeIfPresent([LinkProfile].self, forKey: .links) ?? []
        default_link = try c.decodeIfPresent(LinkProfile.self, forKey: .default_link)
        network = try c.decodeIfPresent(NetworkOverride.self, forKey: .network)
    }

    public static func load(_ url: URL) throws -> Testbed {
        try JSONDecoder().decode(Testbed.self, from: Data(contentsOf: url))
    }

    public func device(_ id: DeviceID) -> DeviceProfile? { devices.first { $0.id == id } }

    func link(_ a: DeviceID, _ b: DeviceID) -> LinkProfile {
        links.first { $0.from == a && $0.to == b } ?? links.first { $0.from == b && $0.to == a }
            ?? default_link ?? LinkProfile(from: a, to: b, rtt_ms: [8], bytes_per_ms: [2500])
    }

    /// Pooled samples of `d`'s measured links to every other measured device (other ids
    /// ascending): the link between a device and its own copy (prereg.md "Scale-out").
    public func pooledLink(_ d: DeviceID) -> LinkProfile {
        var rtt: [Double] = [], bw: [Double] = []
        for o in devices.map(\.id).sorted() where o != d {
            let l = link(d, o)
            rtt += l.rtt_ms; bw += l.bytes_per_ms
        }
        return LinkProfile(from: d, to: d, rtt_ms: rtt, bytes_per_ms: bw)
    }

    /// This testbed with copies of measured devices added (`copies`: copy id → original id).
    /// A copy is its original's profile (service, thermal model, probe time) under the copy's
    /// id; the simulator seeds every device's random stream from its id, so a copy draws its own
    /// service times. A link involving a copy has the samples of the originals' measured link;
    /// the link between a device and its own copy has `pooledLink(original)`. Links among
    /// measured devices are unchanged.
    public func withCopies(_ copies: [DeviceID: DeviceID]) throws -> Testbed {
        guard !copies.isEmpty else { return self }
        try DeviceCopies.validate(copies, measured: Set(devices.map(\.id)))
        func origin(_ d: DeviceID) -> DeviceID { copies[d] ?? d }
        var tb = self
        for (c, o) in copies.sorted(by: { $0.key < $1.key }) {
            var p = device(o)!
            p.id = c; p.name += "_copy"
            tb.devices.append(p)
        }
        let all = tb.devices.map(\.id)
        for a in all {
            for b in all where a != b && (copies[a] != nil || copies[b] != nil) {
                let oa = origin(a), ob = origin(b)
                let l = oa != ob ? link(oa, ob) : pooledLink(oa)
                tb.links.append(LinkProfile(from: a, to: b, rtt_ms: l.rtt_ms, bytes_per_ms: l.bytes_per_ms))
            }
        }
        return tb
    }

    /// Medians of `pooledLink` for every original in `copies` (the calibrated value of the
    /// device ↔ own-copy link, `CostInit.withCopies`).
    public func pooledMedians(_ copies: [DeviceID: DeviceID]) -> [DeviceID: (rtt: Double, bw: Double)] {
        var out: [DeviceID: (rtt: Double, bw: Double)] = [:]
        for o in Set(copies.values) {
            let l = pooledLink(o)
            out[o] = (Stat.quantile(l.rtt_ms, 0.5), Stat.quantile(l.bytes_per_ms, 0.5))
        }
        return out
    }

    /// Cost-model initialisation consistent with this testbed (used when no separate
    /// `cost_init.json` is given, and by the synthetic smoke test).
    public func costInit(byteGamma: Double? = nil, tokenGamma: Double? = nil) -> CostInit {
        var ci = CostInit(devices: devices.map { d in
            CostInit.Device(id: d.id, name: d.name, model: d.model,
                            service: d.service.mapValues { $0.map { CostInit.LinearService(a: $0.a, c: $0.c, sd: $0.sd) } },
                            probe_ms: d.probe_ms)
        })
        var ls: [CostInit.Link] = []
        for l in links {
            ls.append(CostInit.Link(from: l.from, to: l.to, rtt_ms: Stat.quantile(l.rtt_ms, 0.5),
                                    bytes_per_ms: Stat.quantile(l.bytes_per_ms, 0.5)))
        }
        ci.links = ls
        if let d = default_link {
            ci.default_rtt_ms = Stat.quantile(d.rtt_ms, 0.5)
            ci.default_bytes_per_ms = Stat.quantile(d.bytes_per_ms, 0.5)
        }
        ci.byte_gamma = byteGamma; ci.token_gamma = tokenGamma
        return ci
    }
}
