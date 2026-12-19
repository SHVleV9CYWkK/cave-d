// State-dependent cost model.
//
// Service time  s_d(j, φ) = ρ_d(φ)(a_d + c_d j) + ε  is kept as one (a, c) pair per device,
// job kind and thermal level, updated online by recursive least squares with forgetting.
// Fitting each thermal level separately is equivalent to the slow-down factor ρ_d(φ).
//
// Remote queue:
//   Ŵ_d(t) = max(0, W_rep − (t − t_rep)) + Λ̂_d (t − t_rep) s̄_d  (+ own work not yet reflected)
//
// Completion times:
//   τ_T = RTT + W_r + s_r(m)
//   τ_S = RTT + kβ/B_eff + W_q(t') + s_q(k)

import Foundation

/// Kind of inference job; each kind has its own service-time model.
public enum JobKind: String, Codable, Sendable, CaseIterable {
    case judge      // one closed-form yes/no/unsure answer per crop (T, S)
    case describe   // one free-text description per crop (text baseline C)
    case synth      // text-only synthesis of descriptions (text baseline)
}

extension Mode {
    /// Kind of inference job this mode triggers, nil for probes (no VLM call).
    public var jobKind: JobKind? {
        switch self {
        case .probe: return nil
        case .think, .show: return .judge
        case .text: return .describe
        case .synth: return .synth
        }
    }
}

/// Recursive least squares for s = a + c·j with exponential forgetting.
public struct RLS2: Sendable, Hashable {
    public private(set) var a: Double
    public private(set) var c: Double
    var P: (Double, Double, Double, Double)
    public private(set) var resVar: Double
    public let forget: Double

    public init(a: Double, c: Double, sd: Double = 100, forget: Double = 0.98, prior: Double = 1e4) {
        self.a = a; self.c = c; self.forget = forget
        P = (prior, 0, 0, prior)
        resVar = sd * sd
    }

    public func predict(_ j: Double) -> Double { a + c * j }
    public var sd: Double { resVar.squareRoot() }

    public mutating func update(j: Double, s: Double) {
        let x = (1.0, j)
        let Px = (P.0 * x.0 + P.1 * x.1, P.2 * x.0 + P.3 * x.1)
        let den = forget + x.0 * Px.0 + x.1 * Px.1
        let g = (Px.0 / den, Px.1 / den)
        let err = s - predict(j)
        a += g.0 * err
        c += g.1 * err
        let xP = (x.0 * P.0 + x.1 * P.2, x.0 * P.1 + x.1 * P.3)
        P = ((P.0 - g.0 * xP.0) / forget, (P.1 - g.0 * xP.1) / forget,
             (P.2 - g.1 * xP.0) / forget, (P.3 - g.1 * xP.1) / forget)
        resVar = 0.95 * resVar + 0.05 * err * err
    }

    public static func == (l: RLS2, r: RLS2) -> Bool { l.a == r.a && l.c == r.c && l.resVar == r.resVar }
    public func hash(into h: inout Hasher) { h.combine(a); h.combine(c) }
}

/// One planned ask: the ask, the device that owns the camera, and the number of candidates
/// judged (m for T and C, k for S, 0 for P, number of descriptions for the synth step).
public struct PlannedAsk: Hashable, Sendable, CustomStringConvertible {
    public let ask: Ask
    public let owner: DeviceID
    public let n: Int
    public init(ask: Ask, owner: DeviceID, n: Int) { self.ask = ask; self.owner = owner; self.n = n }

    /// Device whose inference queue executes this ask (nil for probes).
    public func computeDevice(asker: DeviceID) -> DeviceID? {
        switch ask.mode {
        case .probe: return nil
        case .think, .text: return owner
        case .show, .synth: return asker
        }
    }
    public var description: String { "\(ask)@\(owner)n\(n)" }
}

/// What the asker learned from one reply. Fields the information condition does not reveal
/// are nil: without state sharing `state`, `procMs` and `serviceMs` are nil and
/// only the asker's own end-to-end completion time is known.
public struct ReplyObservation: Sendable {
    public var device: DeviceID
    public var reqID: UInt32
    public var mode: Mode
    public var n: Int
    public var sentAtMs: Double
    public var recvAtMs: Double
    public var procMs: Double?
    public var serviceMs: Double?
    public var state: PiggybackState?
    public var replyBytes: Int
    public init(device: DeviceID, reqID: UInt32, mode: Mode, n: Int, sentAtMs: Double, recvAtMs: Double,
                procMs: Double?, serviceMs: Double?, state: PiggybackState?, replyBytes: Int) {
        self.device = device; self.reqID = reqID; self.mode = mode; self.n = n
        self.sentAtMs = sentAtMs; self.recvAtMs = recvAtMs; self.procMs = procMs
        self.serviceMs = serviceMs; self.state = state; self.replyBytes = replyBytes
    }
}

/// Interface every cost model implements. CAVE-D only sees this protocol, so swapping the
/// cost model (bytes, tokens, homogeneous, static, state-aware, oracle) isolates its effect.
public protocol CostEstimator: AnyObject {
    /// Completion time of a group of asks issued together at `nowMs`, relative to `nowMs`.
    func makespan(_ g: [PlannedAsk], asker: DeviceID, nowMs: Double) -> (mean: Double, sd: Double)
    /// Delay (ms) this ask is expected to impose on other queries.
    func externality(_ p: PlannedAsk, asker: DeviceID) -> Double
    /// Predicted pure service time, used as the job size the executing worker accounts for.
    func predictedService(_ d: DeviceID, kind: JobKind, n: Int) -> Double

    func noteSent(_ p: PlannedAsk, reqID: UInt32, nowMs: Double)
    func noteReply(_ r: ReplyObservation)
    /// Piggybacked state of device `d`, generated at (asker-clock) time `observedAtMs`.
    /// Called directly when state delivery is delayed (staleness injection).
    func noteState(_ d: DeviceID, _ s: PiggybackState, observedAtMs: Double)
    /// A job of this device's own worker finished (exact local measurement).
    func noteLocalJob(kind: JobKind, n: Int, serviceMs: Double, thermal: Int)
    /// Transfer measurement of an S reply (bytes over the time beyond one RTT).
    func noteTransfer(from d: DeviceID, bytes: Int, ms: Double)
}

extension CostEstimator {
    public func noteSent(_ p: PlannedAsk, reqID: UInt32, nowMs: Double) {}
    public func noteReply(_ r: ReplyObservation) {}
    public func noteState(_ d: DeviceID, _ s: PiggybackState, observedAtMs: Double) {}
    public func noteLocalJob(kind: JobKind, n: Int, serviceMs: Double, thermal: Int) {}
    public func noteTransfer(from d: DeviceID, bytes: Int, ms: Double) {}
}

/// The asker's view of one device (itself included).
public struct PeerView: Sendable {
    public let id: DeviceID
    public var hasModel: Bool
    public var service: [JobKind: [RLS2]]      // per kind, index = thermal level 0…3
    public var probeMs: Double
    public var thermal = 0
    public var repQueueMs = 0.0
    public var repAtMs = -Double.infinity      // no report yet
    public var lastPerCropMs: UInt16 = 0
    public var othersPerMs = 0.0               // other askers' job arrival rate at this device
    public var rttMs: Double
    public var bytesPerMs: Double
    public var stalenessSdPerMs = 0.2
    /// own asks to this device that have not been answered: reqID → (sent at, predicted work)
    public var outstanding: [UInt32: (sentAt: Double, work: Double)] = [:]
    /// own work sent since the previous report (for the arrival-rate estimate)
    var sentSinceReport = 0.0

    public init(id: DeviceID, hasModel: Bool, service: [JobKind: [RLS2]], probeMs: Double,
                rttMs: Double, bytesPerMs: Double) {
        self.id = id; self.hasModel = hasModel; self.service = service; self.probeMs = probeMs
        self.rttMs = rttMs; self.bytesPerMs = bytesPerMs
    }
}

public struct CostOptions: Codable, Sendable, Hashable {
    /// use queue information (false: static / homogeneous baselines, queues treated as empty)
    public var useQueues = true
    /// track thermal level (false: always level 0)
    public var useThermal = true
    /// update service models, RTT and bandwidth online (false: frozen calibration). Piggybacked
    /// queue / thermal state is still applied when `useQueues` / `useThermal` are set.
    public var learn = true
    /// every device uses this device's service parameters (homogeneous-Mac baseline)
    public var homogeneousAs: DeviceID? = nil
    /// standard deviation used for the chance constraint when a group's sd is 0
    public var minSdMs = 1.0
    public init() {}
}

public final class StateAwareCost: CostEstimator {
    public var peers: [DeviceID: PeerView]
    public let local: DeviceID
    public var options: CostOptions
    public let zones: Int
    public var cropBytes: Double
    public var textBytes: Double
    /// exact remaining work of the local worker
    public var localQueueMs: () -> Double
    /// oracle hooks (simulator only): true queue / thermal level / arrival rate of a device
    public var queueOracle: ((DeviceID, Double) -> Double)?
    public var thermalOracle: ((DeviceID) -> Int)?
    public var arrivalOracle: ((DeviceID) -> Double)?

    public init(peers: [DeviceID: PeerView], local: DeviceID, zones: Int, cropBytes: Double,
                textBytes: Double = 120, options: CostOptions = CostOptions(),
                localQueueMs: @escaping () -> Double = { 0 }) {
        self.peers = peers; self.local = local; self.zones = zones; self.cropBytes = cropBytes
        self.textBytes = textBytes; self.options = options; self.localQueueMs = localQueueMs
    }

    // MARK: prediction

    func thermal(_ d: DeviceID) -> Int {
        guard options.useThermal else { return 0 }
        if let o = thermalOracle { return o(d) }
        return peers[d]?.thermal ?? 0
    }

    /// (mean, variance) of the service time of an n-crop job of the given kind on d.
    public func service(_ d: DeviceID, kind: JobKind, n: Int) -> (Double, Double) {
        let src = options.homogeneousAs ?? d
        guard let v = peers[src], let levels = v.service[kind], !levels.isEmpty else { return (1e6, 0) }
        let r = levels[min(thermal(d), levels.count - 1)]
        return (max(1, r.predict(Double(n))), r.resVar)
    }

    public func predictedService(_ d: DeviceID, kind: JobKind, n: Int) -> Double {
        service(d, kind: kind, n: n).0
    }

    func ownPending(_ v: PeerView) -> Double {
        // asks that reached the device after its last report are not in the reported queue
        let cutoff = v.repAtMs - v.rttMs / 2
        return v.outstanding.values.reduce(0) { $0 + ($1.sentAt > cutoff ? $1.work : 0) }
    }

    /// Ŵ_d(now): (mean, sd) of the remaining work in d's queue.
    public func queue(_ d: DeviceID, nowMs: Double) -> (mean: Double, sd: Double) {
        guard options.useQueues else { return (0, 0) }
        if let o = queueOracle { return (o(d, nowMs), 0) }
        if d == local { return (localQueueMs(), 0) }
        guard let v = peers[d] else { return (0, 0) }
        if v.repAtMs == -.infinity { return (ownPending(v), 0) }      // never heard from d
        let age = max(0, nowMs - v.repAtMs)
        let sBar = service(d, kind: .judge, n: 1).0
        let m = max(0, v.repQueueMs - age) + v.othersPerMs * age * sBar + ownPending(v)
        return (m, v.stalenessSdPerMs * age)
    }

    func rtt(_ d: DeviceID, asker q: DeviceID) -> Double { d == q ? 0 : (peers[d]?.rttMs ?? 10) }

    /// Same-device work in a group is serialised, different devices run in parallel; the
    /// group finishes when its slowest ask does.
    public func makespan(_ g: [PlannedAsk], asker q: DeviceID, nowMs: Double) -> (mean: Double, sd: Double) {
        if g.isEmpty { return (0, 0) }
        var busy: [DeviceID: (Double, Double)] = [:]      // device free time: mean, variance
        func freeAt(_ d: DeviceID) -> (Double, Double) {
            if let b = busy[d] { return b }
            let w = queue(d, nowMs: nowMs); return (w.mean, w.sd * w.sd)
        }
        var worst = (0.0, 0.0)
        for p in g {
            var fin: (Double, Double)
            switch p.ask.mode {
            case .probe:
                fin = (rtt(p.owner, asker: q) + (peers[p.owner]?.probeMs ?? 5), 1)
            case .think, .text:
                let (s, sv) = service(p.owner, kind: p.ask.mode.jobKind!, n: p.n)
                let f = freeAt(p.owner)
                fin = (rtt(p.owner, asker: q) + f.0 + s, f.1 + sv)
                busy[p.owner] = (f.0 + s, f.1 + sv)
            case .show:
                let bw = peers[p.owner]?.bytesPerMs ?? 2500
                let arrive = rtt(p.owner, asker: q) + Double(p.n) * cropBytes / bw
                let f = freeAt(q)
                let (s, sv) = service(q, kind: .judge, n: p.n)
                fin = (max(arrive, f.0) + s, f.1 + sv)
                busy[q] = fin
            case .synth:
                let f = freeAt(q)
                let (s, sv) = service(q, kind: .synth, n: p.n)
                fin = (f.0 + s, f.1 + sv)
                busy[q] = fin
            }
            if fin.0 > worst.0 { worst = fin }
        }
        return (worst.0, max(options.minSdMs, worst.1.squareRoot()))
    }

    /// ≈ Λ̂_d · s_d jobs arrive during this job and each waits ≈ s_d longer.
    public func externality(_ p: PlannedAsk, asker q: DeviceID) -> Double {
        guard let d = p.computeDevice(asker: q), let kind = p.ask.mode.jobKind else { return 0 }
        let rate = arrivalOracle?(d) ?? peers[d]?.othersPerMs ?? 0
        let s = service(d, kind: kind, n: max(p.n, 1)).0
        return rate * s * s
    }

    // MARK: learning

    public func noteSent(_ p: PlannedAsk, reqID: UInt32, nowMs: Double) {
        guard p.owner != local, var v = peers[p.owner] else { return }
        let work = p.ask.mode == .think || p.ask.mode == .text
            ? service(p.owner, kind: p.ask.mode.jobKind!, n: p.n).0 : 0
        v.outstanding[reqID] = (nowMs, work)
        v.sentSinceReport += work
        peers[p.owner] = v
    }

    public func noteReply(_ r: ReplyObservation) {
        guard var v = peers[r.device] else { return }
        v.outstanding.removeValue(forKey: r.reqID)
        let total = r.recvAtMs - r.sentAtMs
        guard options.learn else {
            peers[r.device] = v
            if let s = r.state { applyState(r.device, s, observedAtMs: r.recvAtMs - v.rttMs / 2) }
            return
        }

        // RTT: end-to-end time minus responder-side processing (minus transfer for S)
        var transferMs = 0.0
        if r.mode == .show { transferMs = Double(r.replyBytes) / max(v.bytesPerMs, 1) }
        if let proc = r.procMs {
            let sample = total - proc - transferMs
            if sample > 0 { v.rttMs = 0.8 * v.rttMs + 0.2 * sample }
        } else if r.mode == .probe {
            let sample = total - v.probeMs
            if sample > 0 { v.rttMs = 0.8 * v.rttMs + 0.2 * sample }
        }

        peers[r.device] = v
        if let s = r.state { applyState(r.device, s, observedAtMs: r.recvAtMs - v.rttMs / 2) }
        v = peers[r.device]!

        // service time
        let t = min(v.thermal, 3)
        if let kind = r.mode.jobKind, r.mode == .think || r.mode == .text {
            if let s = r.serviceMs {
                v.service[kind]?[safe: t]?.update(j: Double(r.n), s: s)
            } else if r.state == nil {
                // no state sharing: only the end-to-end completion time is observed
                let s = total - v.rttMs
                if s > 0 { v.service[kind]?[safe: t]?.update(j: Double(r.n), s: s) }
            }
        } else if let s = r.state, s.perCropMs > 0, s.perCropMs != v.lastPerCropMs {
            // a probe reply carries only the per-crop time of the device's latest job
            v.service[.judge]?[safe: t]?.update(j: 1, s: Double(s.perCropMs))
        }
        if let s = r.state { v.lastPerCropMs = s.perCropMs }
        peers[r.device] = v
    }

    public func noteState(_ d: DeviceID, _ s: PiggybackState, observedAtMs: Double) {
        applyState(d, s, observedAtMs: observedAtMs)
        if options.learn, var v = peers[d] {
            if s.perCropMs > 0, s.perCropMs != v.lastPerCropMs {
                v.service[.judge]?[safe: min(v.thermal, 3)]?.update(j: 1, s: Double(s.perCropMs))
            }
            v.lastPerCropMs = s.perCropMs
            peers[d] = v
        }
    }

    func applyState(_ d: DeviceID, _ s: PiggybackState, observedAtMs: Double) {
        guard options.useQueues || options.useThermal else { return }
        guard var v = peers[d], observedAtMs >= v.repAtMs else { return }     // ignore older reports
        let prevQ = v.repQueueMs, prevAt = v.repAtMs
        v.thermal = options.useThermal ? Int(min(s.thermal, 3)) : 0
        v.repQueueMs = Double(s.queueWorkMs)
        v.repAtMs = observedAtMs
        v.hasModel = s.modelID != 0
        let dt = v.repAtMs - prevAt
        if prevAt > -.infinity, dt > 0, dt < 60_000 {
            // queue growth over dt = arrivals − service; own work sent meanwhile is not "others"
            let served = min(dt, prevQ + v.sentSinceReport)
            let inflow = max(0, v.repQueueMs - prevQ + served - v.sentSinceReport)
            let rate = inflow / max(1, service(d, kind: .judge, n: 1).0) / dt
            v.othersPerMs = 0.8 * v.othersPerMs + 0.2 * rate
        }
        v.sentSinceReport = 0
        // a report also covers own asks that reached the device before it was generated
        v.outstanding = v.outstanding.filter { $0.value.sentAt + v.rttMs / 2 > v.repAtMs }
        peers[d] = v
    }

    public func noteLocalJob(kind: JobKind, n: Int, serviceMs: Double, thermal: Int) {
        guard var v = peers[local] else { return }
        v.thermal = options.useThermal ? min(thermal, 3) : 0
        if options.learn { v.service[kind]?[safe: v.thermal]?.update(j: Double(n), s: serviceMs) }
        peers[local] = v
    }

    public func noteTransfer(from d: DeviceID, bytes: Int, ms: Double) {
        guard options.learn, ms > 0, var v = peers[d] else { return }
        v.bytesPerMs = 0.8 * v.bytesPerMs + 0.2 * (Double(bytes) / ms)
        peers[d] = v
    }
}

extension Array {
    subscript(safe i: Int) -> Element? {
        get { indices.contains(i) ? self[i] : nil }
        set { if let v = newValue, indices.contains(i) { self[i] = v } }
    }
}
