// Prompts. English, closed-form, at most 3 generated tokens for judgments.
// The version string is written into the Evidence Bank and every log; changing any prompt
// requires bumping it and regenerating the bank.

import CaveCore
import Foundation

public enum Prompt {
    public static let version = "p1"

    public static let system = "You are a careful visual inspector. Answer with exactly one word."
    public static func user(_ desc: String) -> String {
        "Does the person in this image match this description: \(desc)? Answer yes, no, or unsure."
    }
    public static func parse(_ s: String) -> Answer {
        let w = s.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            .trimmingCharacters(in: CharacterSet(charactersIn: ".,!\"'"))
        if w.hasPrefix("yes") { return .yes }
        if w.hasPrefix("no") { return .no }
        return .unsure
    }
    public static let judgeMaxTokens = 3
    /// Answer words whose first-token probability is captured (P(yes) for the soft ablation).
    public static let yesWords = ["yes", "Yes", "YES", " yes", " Yes"]
    public static let noWords = ["no", "No", "NO", " no", " No"]

    // text baseline (C)
    public static let describe = "Describe the clothing and carried items of the person in one short sentence."
    public static let describeMaxTokens = 40

    public static let synthSystem = "You are a dispatcher. Answer with a zone number or the word none."
    public static func synth(query: String, reports: [(camera: Int, zone: Int, text: String)], zones: Int) -> String {
        var s = "Reports from cameras about people currently visible (zone: description):\n"
        for r in reports { s += "- zone \(r.zone >= 0 ? String(r.zone) : "unknown") (camera \(r.camera)): \(r.text)\n" }
        s += "Which zone (0-\(zones - 1)) contains a person matching this description: \(query)? "
        s += "Answer with the zone number only, or none if nobody matches."
        return s
    }
    public static let synthMaxTokens = 4

    /// zone index, K for "none", K + 1 if unparseable (same convention as ReplayEpisode.synth)
    public static func parseSynth(_ s: String, zones K: Int) -> Int {
        let w = s.lowercased()
        if w.contains("none") { return K }
        let digits = w.drop { !$0.isNumber }.prefix { $0.isNumber }
        if let z = Int(digits), z >= 0, z < K { return z }
        return K + 1
    }
}
