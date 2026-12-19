// cave-bank: offline generation on the Mac.
//
//   cave-bank detect    --images data/wildtrack/images.jsonl --out data/wildtrack/detections.jsonl
//   cave-bank bank      --episodes … --pack data/wildtrack/pack_all --model data/models/qwen3vl-8b-4bit --model-tag 8 --out …/bank_8.jsonl
//   cave-bank describe  --episodes … --pack … --model … --model-tag 4 --out …/descriptions_4.jsonl
//   cave-bank synth     --episodes … --pack … --world … --descriptions data/wildtrack --model … --model-tag 8 --out …/synth_8.jsonl
//   cave-bank check     --input check_8.jsonl --model … --model-tag 8 --out check_result_mac.jsonl
//
// "What the model said" is produced here, in bulk, with greedy decoding; "how long it took"
// is measured on the devices. All outputs are append-only JSONL and every command resumes.

import ArgumentParser
import CaveCore
import CaveDevice
import Foundation

@main
struct CaveBank: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "cave-bank",
        abstract: "Detection, Evidence Bank, text-baseline and consistency runs (macOS).",
        subcommands: [Detect.self, Bank.self, Describe.self, Synth.self, Check.self])
}

enum IO {
    static func appender(_ path: String) throws -> FileHandle {
        if !FileManager.default.fileExists(atPath: path) { FileManager.default.createFile(atPath: path, contents: nil) }
        let h = try FileHandle(forWritingTo: URL(fileURLWithPath: path))
        try h.seekToEnd()
        return h
    }
    static func write(_ h: FileHandle, _ o: [String: Any]) throws {
        var d = try JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]); d.append(0x0A); h.write(d)
    }
    /// Values of `field` in an existing JSONL file (resume support).
    static func existing(_ path: String, field: String) -> Set<String> {
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { return [] }
        var s = Set<String>()
        for line in text.split(separator: "\n") {
            if let o = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any], let v = o[field] {
                s.insert("\(v)")
            }
        }
        return s
    }
    static func episodes(_ path: String, split: String) throws -> [Episode] {
        try JSONL.read(Episode.self, from: URL(fileURLWithPath: path)).filter { split == "all" || $0.split == split }
    }
    static func backend(_ model: String, tag: UInt8) async throws -> (VLMWorker, String) {
        let dir = URL(fileURLWithPath: model)
        let b = try await MLXBackend.load(modelDir: dir, modelTag: tag)
        let w = VLMWorker(backend: b, serviceModel: ModelFiles.serviceModel(costInit: nil, device: 0))
        w.start()
        return (w, ModelFiles.identity(dir))
    }
    static func log(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }
}

struct ModelOptions: ParsableArguments {
    @Option(help: "Model directory (local weights).") var model: String
    @Option(help: "Model tag (ModelRegistry): 2 / 4 / 8 Qwen3-VL, 105 / 115 / 170 FastVLM, 216 / 230 LFM2.5-VL.") var modelTag: UInt8
}

struct Detect: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Apple Vision person detection for every listed image.")
    @Option(help: "JSONL of {frame, camera, path}.") var images: String
    @Option var out: String

    func run() async throws {
        struct Img: Codable { var frame: Int; var camera: Int; var path: String }
        let items = try JSONL.read(Img.self, from: URL(fileURLWithPath: images))
        let done = IO.existing(out, field: "id")
        let h = try IO.appender(out)
        for (i, it) in items.enumerated() {
            let id = "\(it.frame)_\(it.camera)"
            if done.contains(id) { continue }
            guard let img = PersonDetector.load(URL(fileURLWithPath: it.path)) else {
                IO.log("cannot read \(it.path)"); continue
            }
            let t0 = Clock.ms()
            let boxes = try PersonDetector.detect(cgImage: img)
            try IO.write(h, ["id": id, "frame": it.frame, "camera": it.camera, "width": img.width, "height": img.height,
                             "ms": Clock.ms() - t0,
                             "boxes": boxes.map { [Double($0.box.minX), Double($0.box.minY), Double($0.box.width),
                                                   Double($0.box.height), Double($0.confidence)] }])
            if i % 200 == 0 { IO.log("detect \(i)/\(items.count)") }
        }
    }
}

struct Bank: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Judge the top-m candidates of every camera for every episode.")
    @Option var episodes: String
    @Option(help: "Full data pack (all cameras).") var pack: String
    @OptionGroup var m: ModelOptions
    @Option var out: String
    @Option(help: "Candidates per camera.") var topM = 4
    @Option(help: "train / dev / test / all") var split = "all"
    @Option(help: "Stop after this many new judgments (0 = no limit).") var limit = 0

    func run() async throws {
        let store = try PackStore(root: URL(fileURLWithPath: pack))
        let eps = try IO.episodes(episodes, split: split)
        let done = IO.existing(out, field: "key")
        let (worker, sha) = try await IO.backend(m.model, tag: m.modelTag)
        let h = try IO.appender(out)
        IO.log("bank: \(eps.count) episodes, \(store.cameras.count) cameras, model \(ModelRegistry.name(m.modelTag)) (\(sha.prefix(12))), \(done.count) already done")
        var seen = done, n = 0
        for (i, e) in eps.enumerated() {
            for cam in store.cameras {
                for (rank, c) in store.ranked(frame: e.frame, camera: cam, queryKey: e.qk).prefix(topM).enumerated() {
                    let key = "\(c.cand.cropID)|\(e.qk)|\(m.modelTag)|\(Prompt.version)"
                    if seen.contains(key) { continue }
                    seen.insert(key)
                    let t0 = Clock.ms()
                    let r: JobResult
                    do {
                        r = try await worker.submit(.judge([CropInput(candidateID: c.cand.cand, zone: c.cand.zone,
                                                                      jpeg: try store.crop(c.cand))], query: store.text(e.qk)),
                                                    predictedMs: 0, tag: "bank")
                    } catch {
                        IO.log("skipped \(key): \(error) (re-run to fill it in)")
                        seen.remove(key)
                        continue
                    }
                    let d = r.details.first
                    try IO.write(h, ["key": key, "crop": c.cand.cropID, "frame": e.frame, "cam": Int(cam), "cand": Int(c.cand.cand),
                                     "zone": Int(c.cand.zone), "rank": rank, "rel": c.rel, "qk": Int(e.qk), "model": Int(m.modelTag),
                                     "model_sha": sha, "prompt": Prompt.version, "answer": Int(d?.answer.rawValue ?? 2),
                                     "raw": d?.raw ?? "", "pyes": d?.pyes ?? -1, "tok_in": d?.promptTokens ?? -1,
                                     "tok_out": d?.generatedTokens ?? -1, "prefill_ms": d?.prefillMs ?? -1,
                                     "decode_ms": d?.decodeMs ?? -1, "ms": Clock.ms() - t0])
                    n += 1
                    if limit > 0 && n >= limit { IO.log("limit reached"); return }
                }
            }
            if i % 50 == 0 { IO.log("bank \(i)/\(eps.count) episodes, \(n) new judgments") }
        }
    }
}

struct Describe: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Text baseline: one description per top-m crop (query independent).")
    @Option var episodes: String
    @Option var pack: String
    @OptionGroup var m: ModelOptions
    @Option var out: String
    @Option var topM = 4
    @Option var split = "test"

    func run() async throws {
        let store = try PackStore(root: URL(fileURLWithPath: pack))
        let eps = try IO.episodes(episodes, split: split)
        var done = IO.existing(out, field: "crop")
        let (worker, _) = try await IO.backend(m.model, tag: m.modelTag)
        let h = try IO.appender(out)
        for (i, e) in eps.enumerated() {
            for cam in store.cameras {
                for c in store.ranked(frame: e.frame, camera: cam, queryKey: e.qk).prefix(topM) where !done.contains(c.cand.cropID) {
                    done.insert(c.cand.cropID)
                    let t0 = Clock.ms()
                    let r = try await worker.submit(.describe([CropInput(candidateID: c.cand.cand, zone: c.cand.zone,
                                                                         jpeg: try store.crop(c.cand))]), predictedMs: 0, tag: "describe")
                    try IO.write(h, ["crop": c.cand.cropID, "frame": e.frame, "cam": Int(cam), "cand": Int(c.cand.cand),
                                     "zone": Int(c.cand.zone), "model": Int(m.modelTag), "prompt": Prompt.version,
                                     "text": r.texts.first?.text ?? "", "tok_out": r.texts.first?.generatedTokens ?? -1,
                                     "ms": Clock.ms() - t0])
                }
            }
            if i % 50 == 0 { IO.log("describe \(i)/\(eps.count)") }
        }
    }
}

struct Synth: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Text baseline: the asker model synthesises all cameras' descriptions into a zone.",
        discussion: "Each camera is described by its owner's model (world.json); cameras on model-less devices contribute nothing.")
    @Option var episodes: String
    @Option var pack: String
    @Option var world: String
    @Option(help: "Directory with descriptions_<tag>.jsonl.") var descriptions: String
    @OptionGroup var m: ModelOptions
    @Option var out: String
    @Option var topM = 4
    @Option var split = "test"

    func run() async throws {
        let store = try PackStore(root: URL(fileURLWithPath: pack))
        let w = try JSONDecoder().decode(World.self, from: Data(contentsOf: URL(fileURLWithPath: world)))
        struct Desc: Codable { var crop: String; var text: String }
        var desc: [UInt8: [String: String]] = [:]
        for g in Set(w.modelOf.values) where g != 0 {
            let p = URL(fileURLWithPath: descriptions).appendingPathComponent("descriptions_\(g).jsonl")
            desc[g] = Dictionary((try JSONL.read(Desc.self, from: p)).map { ($0.crop, $0.text) }, uniquingKeysWith: { a, _ in a })
        }
        let eps = try IO.episodes(episodes, split: split)
        let done = IO.existing(out, field: "episode")
        let (worker, _) = try await IO.backend(m.model, tag: m.modelTag)
        let h = try IO.appender(out)
        for e in eps where !done.contains(String(e.id)) {
            var reports: [(camera: Int, zone: Int, text: String)] = []
            for cam in w.cameras {
                let g = w.modelOf[w.owner[cam]!] ?? 0
                guard g != 0, let d = desc[g] else { continue }
                for c in store.ranked(frame: e.frame, camera: cam, queryKey: e.qk).prefix(topM) {
                    if let t = d[c.cand.cropID] { reports.append((Int(cam), Int(c.cand.zone), t)) }
                }
            }
            let prompt = Prompt.synth(query: store.text(e.qk), reports: reports, zones: w.zones)
            let t0 = Clock.ms()
            let r = try await worker.submit(.synth(prompt: prompt), predictedMs: 0, tag: "synth")
            let text = r.texts.first?.text ?? ""
            try IO.write(h, ["episode": e.id, "model": Int(m.modelTag), "prompt": Prompt.version, "reports": reports.count,
                             "raw": text, "answer": Prompt.parseSynth(text, zones: w.zones),
                             "tok_in": r.texts.first?.promptTokens ?? -1, "ms": Clock.ms() - t0])
        }
    }
}

struct Check: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Re-run a consistency sample on this Mac.")
    @Option var input: String
    @OptionGroup var m: ModelOptions
    @Option var out: String

    func run() async throws {
        let (worker, _) = try await IO.backend(m.model, tag: m.modelTag)
        let r = try await ConsistencyCheck.run(worker: worker, input: URL(fileURLWithPath: input),
                                               output: URL(fileURLWithPath: out), device: "mac")
        print("agreement \(r.agree)/\(r.n) = \(String(format: "%.2f", 100 * Double(r.agree) / Double(max(1, r.n))))%")
    }
}
