// cave-controller: experiment controller.
//
// Joins the Bonjour mesh as device 255. It distributes a session config with per-device
// schedules, tells every device to start, waits for the schedule to finish and collects the
// devices' JSONL logs into data/runs/<session>/. It never takes part in any acquisition
// decision, and the primary metric (query completion time) is measured on each asker's own
// clock, so the controller's timing does not affect results.
//
//   cave-controller status
//   cave-controller run --session-config data/sessions/20261208-E1-P1-a-1.json --out data/runs

#if canImport(Network)
import ArgumentParser
import CaveCore
import CaveNet
import Foundation

@main
struct Controller: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "cave-controller",
        abstract: "Distribute session configs, start sessions and collect logs. Takes no part in decisions.",
        subcommands: [Status.self, RunSession.self])
}

/// Operational failure (printed without the usage text that ValidationError adds).
struct ControllerError: Error, CustomStringConvertible {
    let message: String
    var description: String { message }
}

final class ControllerNode: @unchecked Sendable {
    let mesh: Mesh
    let lock = NSLock()
    var statuses: [DeviceID: DeviceStatus] = [:]
    var files: [String: Data] = [:]            // "<device>/<file>" → content
    var finishedFiles: Set<String> = []

    init(verbose: Bool = false) {
        mesh = Mesh(hello: Hello(deviceID: 255, role: .controller, modelID: 0, cameras: [], build: "controller"))
        mesh.onMessage = { [weak self] from, t, d in self?.handle(from, t, d) }
        if verbose {
            let t0 = Date()
            mesh.onTrace = { s in
                FileHandle.standardError.write(Data(String(format: "[%7.2f] %@\n", Date().timeIntervalSince(t0), s).utf8))
            }
        }
    }

    /// Stops the mesh and waits briefly so the Bonjour goodbye for cave-255 is sent before exit.
    func shutdown() async {
        mesh.stop()
        try? await Task.sleep(for: .milliseconds(800))
    }

    func handle(_ from: DeviceID, _ t: MsgType, _ d: Data) {
        guard t == .log, let c = try? LogChunk.decode(d) else { return }
        lock.lock(); defer { lock.unlock() }
        let key = "\(from)/\(c.file)"
        if c.file == "status.json", let s = try? JSONDecoder().decode(DeviceStatus.self, from: c.data) {
            statuses[from] = s
            return
        }
        files[key, default: Data()].append(c.data)
        if c.isLast { finishedFiles.insert(key) }
    }

    func waitForDevices(_ n: Int, timeout: Double) async throws -> [DeviceID: Hello] {
        let t0 = Date()
        while Date().timeIntervalSince(t0) < timeout {
            let p = mesh.peers.filter { $0.value.role == .device }
            if p.count >= n { return p }
            try await Task.sleep(for: .milliseconds(250))
        }
        let connected = Set(mesh.peers.filter { $0.value.role == .device }.keys)
        let visible = mesh.discovered.filter { $0 != 255 }
        let silent = visible.filter { !connected.contains($0) }
        var msg = "only \(connected.count) of \(n) devices connected after \(Int(timeout)) s "
            + "(connected \(connected.sorted()), advertising \(visible))"
        if !silent.isEmpty {
            msg += "\n  devices \(silent) advertise but never connect: (1) allow Local Network access for CAVE-D on them "
                + "(Settings → Privacy & Security → Local Network), relaunch the app, Start node; (2) on this Mac, allow "
                + "incoming connections for cave-controller if the firewall asks (it asks again after every rebuild); "
                + "(3) run the controller from a terminal that has Local Network access"
        }
        if visible.count < n {
            msg += "\n  not advertising at all: open the app and press Start node; same Wi-Fi network, no client isolation"
        }
        throw ControllerError(message: msg)
    }

    func broadcast(_ m: ControlMessage, to devices: [DeviceID]) throws {
        let d = try m.encode()
        for id in devices { mesh.send(to: id, .control, d) }
    }
}

struct Status: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "List connected devices and their build / model.")
    @Option(help: "Seconds to wait for devices.") var wait: Double = 5
    @Flag(help: "Print every connection event.") var verbose = false

    func run() async throws {
        let node = ControllerNode(verbose: verbose)
        try node.mesh.start()
        try await Task.sleep(for: .seconds(wait))
        let peers = node.mesh.peers
        try node.broadcast(ControlMessage(command: .status), to: Array(peers.keys))
        try await Task.sleep(for: .seconds(1))
        for (id, h) in peers.sorted(by: { $0.key < $1.key }) {
            let s = node.lock.withLock { node.statuses[id] }
            print("device \(id)  model \(ModelRegistry.name(h.modelID))  cameras \(h.cameras)  build \(h.build)  "
                + "thermal \(s.map { String($0.thermal) } ?? "?")  state \(s?.state ?? "?")  model_sha \(s?.model_sha256.prefix(12) ?? "?")")
        }
        if peers.isEmpty { print("no devices found (check local-network permission and that the app is in the foreground)") }
        await node.shutdown()
    }
}

struct RunSession: AsyncParsableCommand {
    static let configuration = CommandConfiguration(commandName: "run", abstract: "Run one session and collect its logs.")
    @Option(help: "Session config JSON (generated by cave_analysis.schedules).") var sessionConfig: String
    @Option(help: "Directory that receives <session>/.") var out: String = "data/runs"
    @Option(help: "Number of devices that must be connected.") var devices: Int = 4
    @Option(help: "Seconds to wait for devices.") var connectTimeout: Double = 60
    @Option(help: "Delay between `start` and schedule time zero (ms).") var startDelayMs: Double = 3000
    @Option(help: "Extra seconds after the last scheduled item before stopping.") var grace: Double = 30
    @Option(help: "Seconds to wait for log upload.") var collectTimeout: Double = 120
    @Flag(help: "Print every connection event.") var verbose = false

    func run() async throws {
        let cfgURL = URL(fileURLWithPath: sessionConfig)
        let cfg = try JSONDecoder().decode(SessionConfig.self, from: Data(contentsOf: cfgURL))
        let dir = URL(fileURLWithPath: out).appendingPathComponent(cfg.session)
        if FileManager.default.fileExists(atPath: dir.path) {
            throw ControllerError(message: "\(dir.path) exists; session ids must be unique (append a repetition suffix)")
        }
        // The run folder is created only when the session actually starts (below), so a
        // failed attempt (devices missing, configuration rejected) leaves nothing behind.

        let node = ControllerNode(verbose: verbose)
        try node.mesh.start()
        print("waiting for \(devices) devices…")
        let peers: [DeviceID: Hello]
        do { peers = try await node.waitForDevices(devices, timeout: connectTimeout) }
        catch { await node.shutdown(); throw error }
        let ids = Array(peers.keys).sorted()
        print("connected: \(ids.map { "\($0) (\(ModelRegistry.name(peers[$0]!.modelID)), build \(peers[$0]!.build.prefix(10)))" }.joined(separator: ", "))")

        try node.broadcast(ControlMessage(command: .configure, config: cfg), to: ids)
        try await Task.sleep(for: .seconds(2))
        try node.broadcast(ControlMessage(command: .status), to: ids)
        try await Task.sleep(for: .seconds(1))
        let statuses = node.lock.withLock { node.statuses }
        let notReady = ids.filter { id in statuses[id]?.state != "configured" }
        if !notReady.isEmpty {
            throw ControllerError(message: "devices not configured: \(notReady). The app shows the reason. Usual cause: the pack "
                + "on the device is not the one this session was generated from (zones mismatch); push it with "
                + "scripts/push_device.sh <id> --packs <that pack> and restart the app")
        }
        let hot = ids.filter { id in (statuses[id]?.thermal ?? 0) > 0 }
        if !hot.isEmpty { print("WARNING: devices \(hot) are not thermally nominal (cool down first)") }

        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: cfgURL, to: dir.appendingPathComponent("session.json"))
        let wall = ISO8601DateFormatter().string(from: Date())
        try node.broadcast(ControlMessage(command: .start, start_delay_ms: startDelayMs), to: ids)
        let total = (startDelayMs + cfg.durationMs) / 1000 + grace
        print("session \(cfg.session) started at \(wall); running for \(Int(total)) s")
        let started = Date()
        while Date().timeIntervalSince(started) < total {
            try await Task.sleep(for: .seconds(min(60, max(0.1, total - Date().timeIntervalSince(started)))))
            let el = Int(Date().timeIntervalSince(started)), connected = node.mesh.peers.filter { $0.value.role == .device }.count
            print(String(format: "  %02d:%02d / %02d:%02d  devices connected %d/%d", el / 60, el % 60, Int(total) / 60, Int(total) % 60,
                         connected, ids.count))
        }

        try node.broadcast(ControlMessage(command: .stop), to: ids)
        try await Task.sleep(for: .seconds(2))
        try node.broadcast(ControlMessage(command: .collect), to: ids)
        let t0 = Date()
        while Date().timeIntervalSince(t0) < collectTimeout {
            let complete = node.lock.withLock { Set(node.finishedFiles.map { $0.split(separator: "/")[0] }) }
            if ids.allSatisfy({ complete.contains(Substring(String($0))) }) { break }
            try await Task.sleep(for: .milliseconds(500))
        }
        let files = node.lock.withLock { node.files }
        for (key, data) in files {
            let parts = key.split(separator: "/", maxSplits: 1)
            let name = parts.count == 2 ? String(parts[1]) : key
            try data.write(to: dir.appendingPathComponent(name))
        }
        let meta: [String: Any] = [
            "session": cfg.session, "experiment": cfg.experiment, "condition": cfg.condition,
            "controller_start_wall": wall, "devices": ids.map(Int.init),
            "builds": Dictionary(uniqueKeysWithValues: ids.map { (String($0), peers[$0]!.build) }),
            "files": files.keys.sorted(),
        ]
        try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
            .write(to: dir.appendingPathComponent("controller.json"))
        let missing = ids.filter { id in !files.keys.contains { $0.hasPrefix("\(id)/") } }
        print(missing.isEmpty ? "collected logs into \(dir.path)" : "WARNING: no logs from devices \(missing)")
        await node.shutdown()
    }
}
#else
@main struct Controller { static func main() { print("cave-controller requires Network.framework (macOS)") } }
#endif
