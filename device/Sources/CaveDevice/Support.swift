// Model files, consistency checks and on-device perception timing (E7).

import CaveCore
import CoreGraphics
import CoreML
import CryptoKit
import Foundation
import ImageIO
import Vision

public enum ModelFiles {
    /// Identifier of a weight directory: SHA-256 of its `SHA256SUMS` file (written on the Mac
    /// when the weights are downloaded). Falls back to hashing the safetensors.
    public static func identity(_ dir: URL) -> String {
        let sums = dir.appendingPathComponent("SHA256SUMS")
        if let d = try? Data(contentsOf: sums) {
            return SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined()
        }
        let files = ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { return "none" }
        var h = SHA256()
        for f in files {
            guard let fh = try? FileHandle(forReadingFrom: f) else { continue }
            while let chunk = try? fh.read(upToCount: 8 << 20), !chunk.isEmpty { h.update(data: chunk) }
            try? fh.close()
        }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Initial per-kind service model of this device from cost_init.json.
    public static func serviceModel(costInit: CostInit?, device: DeviceID) -> [JobKind: [RLS2]] {
        guard let ci = costInit, let d = ci.device(device) else {
            return [.judge: [RLS2(a: 50, c: 600)], .describe: [RLS2(a: 50, c: 2500)], .synth: [RLS2(a: 300, c: 0)]]
        }
        var m: [JobKind: [RLS2]] = [:]
        for k in JobKind.allCases { let r = ci.rls(d, kind: k); if !r.isEmpty { m[k] = r } }
        return m
    }
}

/// Cross-device consistency of model answers. Items embed the crop so that every
/// device can re-run any sample regardless of which cameras it hosts.
public enum ConsistencyCheck {
    public struct Item: Codable, Sendable {
        public var key: String
        public var query: String
        public var answer: Int            // answer recorded in the Evidence Bank (Mac)
        public var jpeg_b64: String
    }

    /// Re-runs every item and appends {key, answer_ref, answer, raw, pyes, ms} lines to `output`.
    public static func run(worker: VLMWorker, input: URL, output: URL, device: String,
                           progress: (@Sendable (Int, Int) -> Void)? = nil) async throws -> (n: Int, agree: Int) {
        let items = try JSONL.read(Item.self, from: input)
        FileManager.default.createFile(atPath: output.path, contents: nil)
        let fh = try FileHandle(forWritingTo: output)
        defer { try? fh.close() }
        var agree = 0
        for (i, it) in items.enumerated() {
            guard let jpeg = Data(base64Encoded: it.jpeg_b64) else { continue }
            let t0 = Clock.ms()
            let r = try await worker.submit(.judge([CropInput(candidateID: 0, zone: -1, jpeg: jpeg)], query: it.query), tag: "check")
            let d = r.details.first
            let a = Int(d?.answer.rawValue ?? 2)
            if a == it.answer { agree += 1 }
            let line: [String: Any] = ["key": it.key, "device": device, "answer_ref": it.answer, "answer": a,
                                       "raw": d?.raw ?? "", "pyes": d?.pyes ?? -1, "ms": Clock.ms() - t0]
            var data = try JSONSerialization.data(withJSONObject: line, options: [.sortedKeys]); data.append(0x0A)
            fh.write(data)
            progress?(i + 1, items.count)
        }
        return (items.count, agree)
    }
}

/// Person detection with Apple Vision: normalised boxes, top-left origin.
public enum PersonDetector {
    public static func detect(cgImage: CGImage) throws -> [(box: CGRect, confidence: Float)] {
        let req = VNDetectHumanRectanglesRequest()
        req.upperBodyOnly = false
        try VNImageRequestHandler(cgImage: cgImage).perform([req])
        return (req.results ?? []).map { o in
            let b = o.boundingBox                      // Vision: origin bottom-left
            return (CGRect(x: b.minX, y: 1 - b.maxY, width: b.width, height: b.height), o.confidence)
        }
    }

    public static func load(_ url: URL) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(src, 0, nil)
    }
}

/// E7: per-frame candidate-extraction time on the device (Vision detection plus, if a compiled
/// Core ML image encoder is present, one embedding per detected person).
public struct PerceptionRow: Codable, Sendable {
    public var frame: String
    public var persons: Int
    public var detect_ms: Double
    public var embed_ms: Double
}

public enum PerceptionBenchmark {
    public static func run(frames: [URL], encoder: URL?) throws -> [PerceptionRow] {
        var model: MLModel?
        var inputName: String?
        var constraint: MLImageConstraint?
        if let encoder {
            let m = try MLModel(contentsOf: encoder)
            if let (name, desc) = m.modelDescription.inputDescriptionsByName.first(where: { $0.value.type == .image }) {
                model = m; inputName = name; constraint = desc.imageConstraint
            }
        }
        var out: [PerceptionRow] = []
        for f in frames {
            guard let img = PersonDetector.load(f) else { continue }
            let t0 = Clock.ms()
            let boxes = try PersonDetector.detect(cgImage: img)
            let t1 = Clock.ms()
            var embedMs = 0.0
            if let model, let inputName, let constraint {
                for b in boxes {
                    let r = CGRect(x: b.box.minX * CGFloat(img.width), y: b.box.minY * CGFloat(img.height),
                                   width: b.box.width * CGFloat(img.width), height: b.box.height * CGFloat(img.height)).integral
                    guard let crop = img.cropping(to: r) else { continue }
                    let s = Clock.ms()
                    let v = try MLFeatureValue(cgImage: crop, constraint: constraint, options: nil)
                    _ = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: [inputName: v]))
                    embedMs += Clock.ms() - s
                }
            }
            out.append(PerceptionRow(frame: f.lastPathComponent, persons: boxes.count, detect_ms: t1 - t0, embed_ms: embedMs))
        }
        return out
    }
}

/// Diagnostics for fatal errors that never reach crash reports: MLX aborts on a failed Metal
/// command buffer by throwing a C++ exception whose text ("[METAL] Command buffer execution
/// failed: …") the C++ runtime prints to stderr just before abort(). Redirecting stderr to a
/// file keeps that text.
public enum StderrCapture {
    /// Redirects fd 2 to `<dir>/stderr-<epoch>.log` (append) and writes a header line.
    @discardableResult
    public static func start(dir: URL, header: String) -> URL? {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent("stderr-\(Int(Date().timeIntervalSince1970)).log")
        let fd = open(url.path, O_WRONLY | O_CREAT | O_APPEND, 0o644)
        guard fd >= 0 else { return nil }
        dup2(fd, STDERR_FILENO)
        close(fd)
        setvbuf(stderr, nil, _IONBF, 0)
        let line = "\(ISO8601DateFormatter().string(from: Date())) \(header)\n"
        _ = line.withCString { write(STDERR_FILENO, $0, strlen($0)) }
        return url
    }
}

/// MLX Metal command-buffer limits (MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER). MLX reads
/// them once, when its Metal device is first created, so `apply` must run before any MLX call.
/// Defaults on iPhone / iPad: 20 operations / 40 MB per command buffer. Smaller buffers finish
/// sooner on slow GPUs (fewer GPU-watchdog cancellations) at a small dispatch cost.
public enum MLXSettings {
    public static func apply(maxOpsPerBuffer: Int?, maxMBPerBuffer: Int?) {
        if let v = maxOpsPerBuffer { setenv("MLX_MAX_OPS_PER_BUFFER", String(v), 1) }
        if let v = maxMBPerBuffer { setenv("MLX_MAX_MB_PER_BUFFER", String(v), 1) }
    }

    /// Settings in effect, for logs ("default" when not overridden).
    public static var current: [String: String] {
        func env(_ k: String) -> String { getenv(k).map { String(cString: $0) } ?? "default" }
        return ["max_ops_per_buffer": env("MLX_MAX_OPS_PER_BUFFER"), "max_mb_per_buffer": env("MLX_MAX_MB_PER_BUFFER")]
    }
}
