// Instrumentation. The application log (JSONL) is the primary data source;
// OSSignposter intervals mirror it for cross-checking in Instruments.
//
// Every timestamp comes from the local monotonic clock. Wall-clock time is written once per
// session (session_start) and is never used for any metric.

import Foundation
import os

public enum Clock {
    /// Monotonic milliseconds. Devices do not sleep during experiments (idle timer disabled).
    public static func ms() -> Double { Double(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)) / 1e6 }
}

extension Duration {
    public var milliseconds: Double {
        Double(components.seconds) * 1e3 + Double(components.attoseconds) / 1e15
    }
}

public final class Telemetry: @unchecked Sendable {
    public static let shared = Telemetry()
    public let signposter = OSSignposter(subsystem: "cave.experiment", category: .pointsOfInterest)
    private let q = DispatchQueue(label: "cave.log")
    private var handle: FileHandle?
    private var lastSync = 0.0
    public private(set) var session = ""
    public private(set) var device: UInt8 = 0
    public private(set) var url: URL?

    public struct Span: Sendable {
        let name: StaticString
        let state: OSSignpostIntervalState
        let t0: Double
        let tag: String
    }

    /// Opens `<dir>/dev<d>.jsonl` (truncating) and writes `session_start` with `meta`.
    public func open(session s: String, device d: UInt8, dir: URL, meta: [String: Any]) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let u = dir.appendingPathComponent("dev\(d).jsonl")
        FileManager.default.createFile(atPath: u.path, contents: nil)
        let h = try FileHandle(forWritingTo: u)
        q.sync { session = s; device = d; handle = h; url = u; lastSync = Clock.ms() }
        var m = meta
        m["wall"] = ISO8601DateFormatter().string(from: Date())
        event("session_start", m)
    }

    public func begin(_ name: StaticString, _ tag: String) -> Span {
        let st = signposter.beginInterval(name, id: signposter.makeSignpostID(), "\(tag, privacy: .public)")
        return Span(name: name, state: st, t0: Clock.ms(), tag: tag)
    }

    public func end(_ s: Span, _ f: [String: Any]) {
        signposter.endInterval(s.name, s.state)
        var g = f
        g["tag"] = s.tag
        g["dur"] = Clock.ms() - s.t0
        event("\(s.name)", g)
    }

    /// Fields must be JSON types (numbers, strings, bools, arrays, dictionaries). The line is
    /// serialised on the caller's thread and appended on the log queue.
    public func event(_ type: String, _ f: [String: Any]) {
        let t = Clock.ms()
        var o = f
        o["t"] = t
        o["type"] = type
        let (sess, dev) = q.sync { (session, device) }
        o["sess"] = sess
        o["dev"] = Int(dev)
        guard JSONSerialization.isValidJSONObject(o),
              var d = try? JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]) else { return }
        d.append(0x0A)
        let line = d
        q.async { [self] in
            guard let h = handle else { return }
            h.write(line)
            if t - lastSync > 30_000 { try? h.synchronize(); lastSync = t }
        }
    }

    public func close() {
        q.sync {
            try? handle?.synchronize()
            try? handle?.close()
            handle = nil
        }
    }

    public func flush() { q.sync { try? handle?.synchronize() } }
}

/// 1 Hz thermal / memory / battery sampler.
public final class Sampler: @unchecked Sendable {
    private var timer: DispatchSourceTimer?
    public init() {}

    public func start(extra: @escaping @Sendable () -> [String: Any] = { [:] }) {
        let t = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "cave.sampler"))
        t.schedule(deadline: .now(), repeating: 1.0)
        t.setEventHandler {
            var f: [String: Any] = ["thermal": ProcessInfo.processInfo.thermalState.rawValue]
            #if os(iOS)
            f["mem_avail"] = Int(os_proc_available_memory())
            #endif
            for (k, v) in extra() { f[k] = v }
            Telemetry.shared.event("sample", f)
        }
        t.resume()
        timer = t
    }

    public func stop() { timer?.cancel(); timer = nil }
}

public enum DeviceInfo {
    public static var thermal: Int { ProcessInfo.processInfo.thermalState.rawValue }
    public static var os: String { ProcessInfo.processInfo.operatingSystemVersionString }

    /// Hardware model identifier, e.g. "iPhone17,1" or "MacBookPro18,3".
    public static var hardware: String {
        #if os(macOS)
        let key = "hw.model"
        #else
        let key = "hw.machine"
        #endif
        var size = 0
        sysctlbyname(key, nil, &size, nil, 0)
        var buf = [UInt8](repeating: 0, count: max(size, 1))
        sysctlbyname(key, &buf, &size, nil, 0)
        return String(decoding: buf.prefix { $0 != 0 }, as: UTF8.self)
    }

    public static var availableMemory: Int? {
        #if os(iOS)
        return Int(os_proc_available_memory())
        #else
        return nil
        #endif
    }

    /// Build identifier baked into the app's Info.plist (key `CaveGitCommit`) by a build
    /// phase; CLIs pass their own.
    public static var build: String {
        (Bundle.main.object(forInfoDictionaryKey: "CaveGitCommit") as? String) ?? "unknown"
    }
}
