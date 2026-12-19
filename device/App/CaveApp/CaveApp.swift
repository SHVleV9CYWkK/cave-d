import CaveCore
import CaveDevice
import SwiftUI

@main
struct CaveApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            ContentView(model: model)
                .task { await model.boot() }
        }
    }
}

struct ContentView: View {
    @Bindable var model: AppModel

    var body: some View {
        NavigationStack {
            List {
                Section("Device") {
                    LabeledContent("Device id", value: model.setup.map { String($0.device_id) } ?? "—")
                    LabeledContent("Cameras", value: model.store.map { $0.cameras.map(String.init).joined(separator: ", ") } ?? "—")
                    LabeledContent("Model", value: model.setup?.model_dir ?? "none")
                    LabeledContent("Model SHA-256", value: String(model.modelSHA.prefix(16)))
                    LabeledContent("Build", value: String(model.build.prefix(16)))
                    LabeledContent("Thermal state", value: String(model.thermal))
                    LabeledContent("Queue", value: String(format: "%.0f ms", model.queueMs))
                    LabeledContent("MLX buffers", value: "\(MLXSettings.current["max_ops_per_buffer"]!) ops / \(MLXSettings.current["max_mb_per_buffer"]!) MB")
                }
                Section("Node") {
                    LabeledContent("Status", value: model.nodeStatus)
                    // rows carry their own data: no lookup into `peers`, which may already have
                    // changed when SwiftUI re-renders a row (crashed when a peer disconnected)
                    ForEach(model.peers.sorted { $0.key < $1.key }, id: \.key) { id, h in
                        LabeledContent(id == 255 ? "controller" : "peer \(id)",
                                       value: "\(ModelRegistry.name(h.modelID)) · cams \(h.cameras.map(String.init).joined(separator: ","))")
                    }
                }
                Section("Actions") {
                    Button("Load model and warm up") { Task { await model.loadModel() } }
                        .disabled(model.busy || model.worker != nil || model.setup?.model_dir == nil)
                    Button("Start node") { model.startNode() }
                        .disabled(model.node != nil || model.setup == nil)
                    Button("G0 memory test (200 inferences)") { Task { await model.memoryTest() } }
                        .disabled(model.busy || model.worker == nil)
                    Button("Consistency check (§9.4)") { Task { await model.consistencyCheck() } }
                        .disabled(model.busy || model.worker == nil)
                    Button("E7 perception benchmark") { Task { await model.perceptionBenchmark() } }
                        .disabled(model.busy)
                    // run right after launching the app, before loading the model, so the
                    // footprint it reports is the benchmark's own
                    Button("E7 decide() benchmark") { Task { await model.decideBenchmark() } }
                        .disabled(model.busy || model.node != nil)
                }
                Section("Log") {
                    ForEach(Array(model.log.enumerated().reversed()), id: \.offset) { _, line in
                        Text(line).font(.caption.monospaced())
                    }
                }
            }
            .navigationTitle("CAVE-D")
        }
    }
}
