// Vision-language models of the testbed.
//
// A model is identified everywhere (piggybacked state, Hello, ObsKey, world.json, Evidence Bank
// file names and keys) by a one-byte tag; 0 means the device runs no VLM. Qwen3-VL keeps its
// parameter scale as the tag (2 / 4 / 8). FastVLM, the registered second family
// (docs/records/prereg.md; not admitted, 2026-12-14), uses 100 + 10 × billions (105 / 115 / 170);
// LFM2.5-VL, its fallback (deviations 2026-12-14), uses 200 + 10 × billions (216 / 230).
// analysis/cave_analysis/models.py mirrors this table.

public struct ModelSpec: Sendable, Equatable {
    public let tag: UInt8
    public let family: String
    public let name: String
    /// Folder under `models/` (on the devices) and `data/models/` (on the Mac).
    public let dir: String
}

public enum ModelRegistry {
    public static let all: [ModelSpec] = [
        ModelSpec(tag: 2, family: "qwen3-vl", name: "Qwen3-VL-2B", dir: "qwen3vl-2b-4bit"),
        ModelSpec(tag: 4, family: "qwen3-vl", name: "Qwen3-VL-4B", dir: "qwen3vl-4b-4bit"),
        ModelSpec(tag: 8, family: "qwen3-vl", name: "Qwen3-VL-8B", dir: "qwen3vl-8b-4bit"),
        ModelSpec(tag: 105, family: "fastvlm", name: "FastVLM-0.5B", dir: "fastvlm-0.5b-4bit"),
        ModelSpec(tag: 115, family: "fastvlm", name: "FastVLM-1.5B", dir: "fastvlm-1.5b-4bit"),
        ModelSpec(tag: 170, family: "fastvlm", name: "FastVLM-7B", dir: "fastvlm-7b-4bit"),
        ModelSpec(tag: 216, family: "lfm2.5-vl", name: "LFM2.5-VL-1.6B", dir: "lfm2.5-vl-1.6b-4bit"),
        ModelSpec(tag: 230, family: "lfm2.5-vl", name: "LFM2.5-VL-3B", dir: "lfm2.5-vl-3b-4bit"),
    ]

    public static func spec(_ tag: UInt8) -> ModelSpec? { all.first { $0.tag == tag } }

    /// Display name for logs and status: "none" for 0, "model<tag>" for an unregistered tag.
    public static func name(_ tag: UInt8) -> String {
        if tag == 0 { return "none" }
        return spec(tag)?.name ?? "model\(tag)"
    }
}
