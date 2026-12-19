// App state: loads the device setup, data pack and model, and runs the agent node.
//
// Files live under `AppPaths.root`: the app's Documents directory on iOS / iPadOS (copied in
// via Finder → device → Files), and $CAVE_DEVICE_ROOT or ~/Documents/cave-device on macOS.
//
//   device.json        {"device_id": 1, "model_dir": "models/qwen3vl-4b-4bit", "model_tag": 4,   (tags: ModelRegistry)
//                       "pack_dir": "pack", "autostart": false}
//   models/<name>/     MLX weights + SHA256SUMS
//   pack/              device data pack (cave_analysis.prep.pack) incl. obs_model.json, cost_init.json
//   check/             consistency-check inputs and results (guide §9.4)
//   logs/<session>/    session logs (collected by cave-controller)

import CaveCore
import CaveDevice
import Foundation
import Observation
#if os(iOS)
import UIKit
#endif

enum AppPaths {
    static var root: URL {
        #if os(macOS)
        if let p = ProcessInfo.processInfo.environment["CAVE_DEVICE_ROOT"] { return URL(fileURLWithPath: p) }
        return FileManager.default.homeDirectoryForCurrentDirectory.appendingPathComponent("Documents/cave-device")
        #else
        return URL.documentsDirectory
        #endif
    }
}

extension FileManager {
    #if os(macOS)
    var homeDirectoryForCurrentDirectory: URL { homeDirectoryForCurrentUser }
    #endif
}

struct AppSetup: Codable {
    var device_id: DeviceID
    var model_dir: String?
    var model_tag: UInt8
    var pack_dir: String?
    var autostart: Bool?
    /// optional MLX overrides (see MLXSettings); absent = MLX defaults
    var mlx_max_ops_per_buffer: Int?
    var mlx_max_mb_per_buffer: Int?
    var mlx_cache_limit_mb: Int?
    var mlx_memory_limit_mb: Int?
}

@MainActor @Observable
final class AppModel {
    var log: [String] = []
    var setup: AppSetup?
    var store: PackStore?
    var worker: VLMWorker?
    var node: AgentNode?
    var modelSHA = "none"
    var peers: [DeviceID: Hello] = [:]
    var nodeStatus = "stopped"
    var busy = false
    var thermal = 0
    var queueMs = 0.0
    let build = DeviceInfo.build

    func say(_ s: String) {
        let line = "\(Date().formatted(date: .omitted, time: .standard))  \(s)"
        log.append(line)
        if log.count > 200 { log.removeFirst(log.count - 200) }
        // also into the captured stderr file, so failures shown on screen survive a relaunch;
        // absolute paths (on macOS they contain the user's home folder) are cut to file names
        FileHandle.standardError.write(Data((ErrorText.clean(line) + "\n").utf8))
    }

    func boot() async {
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = true          // the app must stay in the foreground
        UIDevice.current.isBatteryMonitoringEnabled = true
        #endif
        let root = AppPaths.root
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        say("root \(root.path)")
        // keep fatal-error text (e.g. MLX "[METAL] Command buffer execution failed: …") on disk
        if let u = StderrCapture.start(dir: root.appendingPathComponent("logs/stderr"),
                                       header: "CaveApp build \(build) os \(DeviceInfo.os) hw \(DeviceInfo.hardware)") {
            say("stderr → logs/stderr/\(u.lastPathComponent)")
        }
        do {
            let s = try JSONDecoder().decode(AppSetup.self, from: Data(contentsOf: root.appendingPathComponent("device.json")))
            setup = s
            // must precede the first MLX call (MLX reads these once)
            MLXSettings.apply(maxOpsPerBuffer: s.mlx_max_ops_per_buffer, maxMBPerBuffer: s.mlx_max_mb_per_buffer)
            say("MLX command buffers: \(MLXSettings.current["max_ops_per_buffer"]!) ops / \(MLXSettings.current["max_mb_per_buffer"]!) MB, cache limit \(s.mlx_cache_limit_mb.map { "\($0) MB" } ?? "256 MB")")
            store = try PackStore(root: root.appendingPathComponent(s.pack_dir ?? "pack"))
            say("device \(s.device_id), cameras \(store!.cameras), model \(s.model_dir ?? "none")")
            if s.autostart == true {
                await loadModel()
                startNode()
            }
        } catch {
            say("setup incomplete: \(error). Copy device.json and pack/ into \(root.path).")
        }
        Task { await refreshLoop() }
    }

    func loadModel() async {
        guard let s = setup, let dir = s.model_dir, worker == nil, let store else { return }
        busy = true; defer { busy = false }
        let url = AppPaths.root.appendingPathComponent(dir)
        do {
            if let m = DeviceInfo.availableMemory { say("available memory before load: \(m / 1_048_576) MB") }
            let t0 = Clock.ms()
            let b = try await MLXBackend.load(modelDir: url, modelTag: s.model_tag,
                                              cacheLimitBytes: (s.mlx_cache_limit_mb ?? 256) << 20,
                                              memoryLimitBytes: s.mlx_memory_limit_mb.map { $0 << 20 })
            let mr = MLXMemory.report
            say("Metal recommended working set \(mr["metal_recommended_working_set_mb"] ?? -1) MB; MLX memory limit \(mr["mlx_memory_limit_mb"]!) MB, cache limit \(mr["mlx_cache_limit_mb"]!) MB")
            let ci = try? CostInit.load(store.root.appendingPathComponent("cost_init.json"))
            let w = VLMWorker(backend: b, serviceModel: ModelFiles.serviceModel(costInit: ci, device: s.device_id))
            w.start()
            say(String(format: "model loaded in %.1f s", (Clock.ms() - t0) / 1000))
            modelSHA = await Task.detached { ModelFiles.identity(url) }.value
            // warm-up: the first inferences compile Metal kernels; never counted (guide §4.4)
            if let c = sampleCrop() {
                for _ in 0..<3 { _ = try await w.submit(.judge([c], query: "red upper clothing"), predictedMs: 0, tag: "warmup") }
            }
            worker = w
            if let m = DeviceInfo.availableMemory { say("available memory after warm-up: \(m / 1_048_576) MB") }
            let after = MLXMemory.report
            say("MLX active \(after["mlx_active_mb"]!) MB, cache \(after["mlx_cache_mb"]!) MB, peak \(after["mlx_peak_mb"]!) MB")
            say("warm-up done, model sha \(modelSHA.prefix(12))")
        } catch {
            say("model load failed: \(ErrorText.clean(error))")
        }
    }

    func sampleCrop() -> CropInput? {
        guard let store, let cam = store.cameras.first else { return nil }
        for f in 0..<4000 {
            if let c = store.candidates(frame: f, camera: cam).first, let d = try? store.crop(c) {
                return CropInput(candidateID: c.cand, zone: c.zone, jpeg: d)
            }
        }
        return nil
    }

    func startNode() {
        guard node == nil, let s = setup, let store else { return }
        if s.model_dir != nil && worker == nil { say("load the model first"); return }
        let setup = DeviceSetup(device_id: s.device_id, model_dir: s.model_dir, model_tag: s.model_tag, pack_dir: s.pack_dir ?? "pack")
        let n = AgentNode(setup: setup, docs: AppPaths.root, store: store, worker: worker, modelSHA: modelSHA, build: build)
        do {
            try n.start()
            node = n
            say("node \(s.device_id) advertising _cave._tcp")
        } catch {
            say("node start failed: \(ErrorText.clean(error))")
        }
    }

    func refreshLoop() async {
        while true {
            thermal = DeviceInfo.thermal
            queueMs = worker?.snapshot().remainingMs ?? 0
            if let node {
                nodeStatus = await node.describeStatus()
                peers = await Task.detached { node.mesh.peers }.value
            }
            try? await Task.sleep(for: .seconds(1))
        }
    }

    /// G0: N consecutive single-crop inferences with memory logging.
    func memoryTest(count: Int = 200) async {
        guard let worker, let c = sampleCrop(), let s = setup else { say("load the model first"); return }
        busy = true; defer { busy = false }
        let session = "g0-memtest-dev\(s.device_id)-\(Int(Date().timeIntervalSince1970))"
        try? Telemetry.shared.open(session: session, device: s.device_id,
                                   dir: AppPaths.root.appendingPathComponent("logs/\(session)"),
                                   meta: ["experiment": "G0", "model": ModelRegistry.name(s.model_tag), "model_tag": Int(s.model_tag), "model_sha": modelSHA, "hw": DeviceInfo.hardware,
                                          "git": build, "os": DeviceInfo.os, "thermal": DeviceInfo.thermal,
                                          "mlx": MLXSettings.current, "mlx_memory": MLXMemory.report])
        for i in 0..<count {
            _ = try? await worker.submit(.judge([c], query: "wearing a hat"), tag: "memtest")
            if i % 20 == 0 {
                Telemetry.shared.event("memtest", ["i": i, "mem_avail": DeviceInfo.availableMemory ?? -1])
                say("memtest \(i)/\(count)  mem \((DeviceInfo.availableMemory ?? 0) / 1_048_576) MB")
            }
        }
        Telemetry.shared.close()
        say("memtest finished without termination (\(count) inferences)")
    }

    /// Guide §9.4: re-run check/check_<tag>.jsonl.
    func consistencyCheck() async {
        guard let worker, let s = setup else { say("load the model first"); return }
        busy = true; defer { busy = false }
        let dir = AppPaths.root.appendingPathComponent("check")
        let input = dir.appendingPathComponent("check_\(s.model_tag).jsonl")
        let output = dir.appendingPathComponent("result_\(s.model_tag)_dev\(s.device_id).jsonl")
        do {
            let r = try await ConsistencyCheck.run(worker: worker, input: input, output: output, device: "dev\(s.device_id)")
            say(String(format: "consistency %d/%d = %.2f%% → %@", r.agree, r.n, 100 * Double(r.agree) / Double(max(1, r.n)),
                       output.lastPathComponent))
        } catch {
            say("consistency check failed: \(error) (expected \(input.path))")
        }
    }

    /// E7 appendix: decide() time and peak memory against the number of cameras (CaveCore
    /// DecideBench, same code as `cave-replay bench-decide`), on the pack's world, observation
    /// model, calibration and decide_beliefs.json. Writes logs/e7-decide-dev<id>-<time>.json.
    func decideBenchmark() async {
        guard let store else { return }
        busy = true; defer { busy = false }
        let root = store.root
        do {
            let world = try JSONDecoder().decode(World.self, from: Data(contentsOf: root.appendingPathComponent("world.json")))
            let obs = try ObsModel.load(root.appendingPathComponent("obs_model.json"))
            let ci = try CostInit.load(root.appendingPathComponent("cost_init.json"))
            let beliefs = try DecideBench.BeliefFile.load(root.appendingPathComponent("decide_beliefs.json"))
            let st = DecideBench.Settings()
            say("E7 decide(): C = \(st.cameras.map(String.init).joined(separator: ", ")), \(st.calls) calls each (takes a few minutes)")
            let progress: @Sendable (String) -> Void = { line in Task { @MainActor in self.say(line) } }
            let rows = try await Task.detached(priority: .userInitiated) {
                try DecideBench.run(settings: st, world: world, costInit: ci, obs: obs, beliefs: beliefs, log: progress)
            }.value
            let report = DecideBench.Report(machine: DeviceInfo.hardware, os: DeviceInfo.os, build: build, settings: st,
                                            beliefs: beliefs.source, rows: rows)
            let out = AppPaths.root.appendingPathComponent("logs/e7-decide-dev\(setup?.device_id ?? 0)-\(Int(Date().timeIntervalSince1970)).json")
            try FileManager.default.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
            let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            try enc.encode(report).write(to: out)
            say("E7 decide(): \(rows.count) rows → \(out.lastPathComponent)")
        } catch {
            say("decide benchmark failed: \(ErrorText.clean(error)) (needs world, obs_model, cost_init and decide_beliefs.json in the pack)")
        }
    }

    /// E7: Vision detection (+ Core ML embedding, if models/mobileclip_image.mlmodelc exists).
    func perceptionBenchmark() async {
        guard let store else { return }
        busy = true; defer { busy = false }
        let frames = ((try? FileManager.default.contentsOfDirectory(at: store.root.appendingPathComponent("frames"),
                                                                    includingPropertiesForKeys: nil)) ?? [])
            .filter { ["jpg", "png"].contains($0.pathExtension) }.sorted { $0.path < $1.path }
        let encURL = AppPaths.root.appendingPathComponent("models/mobileclip_image.mlmodelc")
        let encoder = FileManager.default.fileExists(atPath: encURL.path) ? encURL : nil
        do {
            let rows = try await Task.detached { try PerceptionBenchmark.run(frames: frames, encoder: encoder) }.value
            let out = AppPaths.root.appendingPathComponent("logs/e7-perception-dev\(setup?.device_id ?? 0)-\(Int(Date().timeIntervalSince1970)).json")
            try FileManager.default.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
            struct Report: Codable { var hw: String; var os: String; var build: String; var encoder: Bool; var rows: [PerceptionRow] }
            let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            try enc.encode(Report(hw: DeviceInfo.hardware, os: DeviceInfo.os, build: build, encoder: encoder != nil, rows: rows)).write(to: out)
            say("E7 perception: \(rows.count) frames → \(out.lastPathComponent)")
        } catch {
            say("perception benchmark failed: \(ErrorText.clean(error))")
        }
    }
}
