// Real-device session configuration and schedules.
//
// The controller sends one `SessionConfig` to every device, then "start". Each device runs its
// own schedule on its own monotonic clock; the controller takes no part in any decision.
// Schedules are generated offline (`cave_analysis.schedules`) so that every session is fully
// described by a file that is archived with its logs.

import Foundation

public struct ScheduleEntry: Codable, Sendable, Hashable {
    public enum Kind: String, Codable, Sendable {
        case query          // run one query with the session policy (E1/P3, E3, E4, E6)
        case ask            // one raw ask outside any policy (E1/P1, P2; G0 round trips)
        case bgLoad = "bg_load"   // Poisson background inference on the local worker (E1/P2)
        case burn           // back-to-back local T jobs (E1/P4 thermal drift)
        case memtest        // consecutive single-crop inferences, memory watermark (G0)
        case pingPeers = "ping_peers"   // RTT baseline to every peer
    }
    public var kind: Kind
    /// offset from session start (ms)
    public var at_ms: Double
    public var episode: Int?
    // ask
    public var camera: CameraID?
    public var mode: String?          // "P", "T", "S", "C"
    public var n: Int?
    // bg_load / burn / memtest / ping_peers
    public var utilization: Double?
    public var duration_ms: Double?
    public var count: Int?

    public init(kind: Kind, at_ms: Double) { self.kind = kind; self.at_ms = at_ms }
}

public struct SessionConfig: Codable, Sendable {
    /// YYYYMMDD-E<exp>-<condition>-<rep>
    public var session: String
    public var experiment: String
    public var condition: String
    /// policy for `query` entries (E1/P3 uses kind "fastest")
    public var policy: PolicySpec?
    public var tmax_s: Double = 5
    public var seed: UInt64 = 0
    /// "piggyback" or "none" (the oracle condition exists only in Replay)
    public var info: String = "piggyback"
    public var world: World
    /// files inside each device's app Documents directory
    public var obs_model: String = "pack/obs_model.json"
    public var cost_init: String = "pack/cost_init.json"
    public var episodes: String = "pack/episodes.jsonl"
    /// device id (as string) → schedule
    public var schedules: [String: [ScheduleEntry]]
    /// free-form notes archived with the session (network profile, room temperature, …)
    public var notes: [String: String]?

    public func schedule(for d: DeviceID) -> [ScheduleEntry] {
        (schedules[String(d)] ?? []).sorted { $0.at_ms < $1.at_ms }
    }
    public var durationMs: Double {
        schedules.values.flatMap { $0 }.map { $0.at_ms + ($0.duration_ms ?? 0) }.max() ?? 0
    }
}

/// Controller → device commands (JSON payload of `MsgType.control`).
public struct ControlMessage: Codable, Sendable {
    public enum Command: String, Codable, Sendable { case configure, start, stop, collect, status }
    public var command: Command
    public var config: SessionConfig?
    /// devices start their schedules this long after receiving `start`
    public var start_delay_ms: Double?
    public init(command: Command, config: SessionConfig? = nil, start_delay_ms: Double? = nil) {
        self.command = command; self.config = config; self.start_delay_ms = start_delay_ms
    }
    public func encode() throws -> Data { try JSONEncoder().encode(self) }
    public static func decode(_ d: Data) throws -> ControlMessage { try JSONDecoder().decode(ControlMessage.self, from: d) }
}

/// Device → controller status (JSON, sent as a `log` chunk named "status.json").
public struct DeviceStatus: Codable, Sendable {
    public var device: DeviceID
    public var build: String
    public var model: String
    public var model_sha256: String
    public var os: String
    public var thermal: Int
    public var state: String           // idle / configured / running / done
    public var session: String?
    public init(device: DeviceID, build: String, model: String, model_sha256: String, os: String, thermal: Int,
                state: String, session: String?) {
        self.device = device; self.build = build; self.model = model; self.model_sha256 = model_sha256
        self.os = os; self.thermal = thermal; self.state = state; self.session = session
    }
}
