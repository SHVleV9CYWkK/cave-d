// Devices that are copies of measured devices (prereg.md "Scale-out"; E7 decide() benchmark).
//
// A copy stands for one of the four measured devices: it has the original's model, its E1
// service-time and thermal profiles (with its own random stream in the simulator) and the
// original's measured links. The link between a device and its own copy (or between two copies
// of the same device) is pooled from the original's measured links to all other devices.
//
// world.json marks a copy as {"id": 4, "model": 4, "copy_of": 2}; `World` ignores the field, so
// worlds without copies (every real-device experiment) are unaffected.

import Foundation

public enum DeviceCopies {
    /// copy id → original id, from the `copy_of` fields of a world.json (empty without copies).
    public static func read(worldJSON data: Data) throws -> [DeviceID: DeviceID] {
        struct File: Decodable {
            struct Dev: Decodable { var id: DeviceID; var copy_of: DeviceID? }
            var devices: [Dev]
        }
        var out: [DeviceID: DeviceID] = [:]
        for d in try JSONDecoder().decode(File.self, from: data).devices {
            if let o = d.copy_of { out[d.id] = o }
        }
        return out
    }

    /// Checks a copy map against the ids of the measured devices: every original is measured, no
    /// copy reuses a measured id.
    public static func validate(_ copies: [DeviceID: DeviceID], measured: Set<DeviceID>) throws {
        for (c, o) in copies.sorted(by: { $0.key < $1.key }) {
            guard measured.contains(o) else { throw CaveError.config("device \(c) is a copy of \(o), which was not measured") }
            guard !measured.contains(c) else { throw CaveError.config("copy \(c) reuses the id of a measured device") }
        }
    }
}

extension CostInit {
    /// This calibration with copies added (`copies`: copy id → original id). A copy's entry is
    /// its original's under the copy's id and name "<name>_copy"; a link involving a copy is the
    /// originals' link. The link between a device and its own copy is `pooled[original]` when
    /// given (Replay: medians of the pooled testbed samples, as `cave_analysis.cost_model` derives
    /// every calibrated link from its samples), otherwise the median of the original's calibrated
    /// links to every other measured device (decide() benchmark, where only cost_init.json exists).
    public func withCopies(_ copies: [DeviceID: DeviceID],
                           pooled: [DeviceID: (rtt: Double, bw: Double)] = [:]) throws -> CostInit {
        guard !copies.isEmpty else { return self }
        let measured = devices.map(\.id)
        try DeviceCopies.validate(copies, measured: Set(measured))
        func origin(_ d: DeviceID) -> DeviceID { copies[d] ?? d }
        var ci = self
        for (c, o) in copies.sorted(by: { $0.key < $1.key }) {
            var d = device(o)!
            d.id = c; d.name += "_copy"
            ci.devices.append(d)
        }
        var ls = links ?? []
        let all = ci.devices.map(\.id)
        for a in all {
            for b in all where a != b && (copies[a] != nil || copies[b] != nil) {
                let oa = origin(a), ob = origin(b)
                let l: (rtt: Double, bw: Double)
                if oa != ob {
                    l = link(oa, ob)
                } else if let p = pooled[oa] {
                    l = p
                } else {
                    let others = measured.filter { $0 != oa }.map { link(oa, $0) }
                    l = (Stat.quantile(others.map(\.rtt), 0.5), Stat.quantile(others.map(\.bw), 0.5))
                }
                ls.append(Link(from: a, to: b, rtt_ms: l.rtt, bytes_per_ms: l.bw))
            }
        }
        ci.links = ls
        return ci
    }
}
