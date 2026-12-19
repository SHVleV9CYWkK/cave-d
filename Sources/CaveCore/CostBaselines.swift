// Cost models of the first baseline group. They replace only the
// cost model inside CAVE-D, which isolates the effect of the cost model on decisions.
//
//   ByteCost   makespan = γ_B · Σ bytes         (collaborative-perception / semantic-comm view)
//   TokenCost  makespan = γ_T · Σ tokens        (LLM multi-agent communication view)
//
// γ is the least-squares scale fitted on E1 calibration data (`cost_model.py`), so the
// baselines are as well-calibrated as a single scalar allows; κ is reported
// separately and is not used by the baselines.

import Foundation

public final class ByteCost: CostEstimator {
    public let gammaMsPerByte: Double
    public let zones: Int
    public let cropBytes: Double
    public let textBytes: Double
    public init(gammaMsPerByte: Double, zones: Int, cropBytes: Double, textBytes: Double = 120) {
        self.gammaMsPerByte = gammaMsPerByte; self.zones = zones; self.cropBytes = cropBytes; self.textBytes = textBytes
    }
    public func bytes(_ p: PlannedAsk, asker: DeviceID) -> Double {
        ByteModel(zones: zones, cropBytes: cropBytes, textBytes: textBytes).bytes(p, asker: asker)
    }
    public func makespan(_ g: [PlannedAsk], asker: DeviceID, nowMs: Double) -> (mean: Double, sd: Double) {
        // local asks cost no bytes, so a byte-only model calls them free
        (gammaMsPerByte * g.reduce(0) { $0 + bytes($1, asker: asker) }, 0)
    }
    public func externality(_ p: PlannedAsk, asker: DeviceID) -> Double { 0 }
    public func predictedService(_ d: DeviceID, kind: JobKind, n: Int) -> Double { 0 }
}

public final class TokenCost: CostEstimator {
    public let gammaMsPerToken: Double
    /// visual tokens per 224×448 crop (16-px patches, 2×2 spatial merge → 98)
    public let visualTokensPerCrop: Double
    public let descriptionTokens: Double
    public init(gammaMsPerToken: Double, visualTokensPerCrop: Double = 98, descriptionTokens: Double = 40) {
        self.gammaMsPerToken = gammaMsPerToken; self.visualTokensPerCrop = visualTokensPerCrop
        self.descriptionTokens = descriptionTokens
    }
    /// Tokens exchanged between agents: T returns one answer token per candidate, S ships k
    /// crops worth of visual tokens, C returns descriptions, P returns ~no text.
    public func tokens(_ p: PlannedAsk) -> Double {
        switch p.ask.mode {
        case .probe: return 1
        case .think: return Double(p.n)
        case .show: return Double(p.n) * visualTokensPerCrop
        case .text: return Double(p.n) * descriptionTokens
        case .synth: return 0
        }
    }
    public func makespan(_ g: [PlannedAsk], asker: DeviceID, nowMs: Double) -> (mean: Double, sd: Double) {
        (gammaMsPerToken * g.reduce(0) { $0 + tokens($1) }, 0)
    }
    public func externality(_ p: PlannedAsk, asker: DeviceID) -> Double { 0 }
    public func predictedService(_ d: DeviceID, kind: JobKind, n: Int) -> Double { 0 }
}
