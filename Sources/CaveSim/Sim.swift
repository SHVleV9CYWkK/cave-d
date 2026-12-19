// Replay: discrete-event simulator.
//
// Inputs: measured service-time distributions per device / job kind / thermal level, a heat
// model, per-pair RTT and bandwidth samples (Testbed), and the Evidence Bank's recorded model
// answers (ReplayBank). Policies run through the same CaveCore code as on the devices. Every
// device executes one inference job at a time from a FIFO queue; probes and crop reads do not
// use the inference queue. Work is never cancelled: replies that miss the deadline still
// occupy the responder, exactly as on the real devices.

import CaveCore
import Foundation

public enum InfoCondition: String, Codable, Sendable, CaseIterable {
    case none           // no state sharing: only own end-to-end completion times
    case piggyback      // 10-byte state on every reply
    case oracle         // true global queues (upper reference)
}

/// Immutable inputs shared by all simulations of an experiment.
public struct SimContext: Sendable {
    public let world: World
    public let voi: VoIEngine
    public let costInit: CostInit
    public let testbed: Testbed
    public let bank: ReplayBank
    public init(world: World, voi: VoIEngine, costInit: CostInit, testbed: Testbed, bank: ReplayBank) {
        self.world = world; self.voi = voi; self.costInit = costInit; self.testbed = testbed; self.bank = bank
    }
    public var factory: PolicyFactory { PolicyFactory(world: world, voi: voi, costInit: costInit) }
}

public struct SimSettings: Sendable, Hashable {
    public var info: InfoCondition = .piggyback
    /// delay before piggybacked state reaches the asker's cost model (staleness injection)
    public var stalenessMs = 0.0
    public var tmaxMs = 5_000.0
    /// λ and μ used to compute the `net` column (decisions use each policy's own λ)
    public var lambdaPerSec = 0.2
    public var muPerByte = 0.0
    public var network = NetworkOverride()
    public var recordAsks = false
    public init() {}
}

// MARK: - records

public struct QueryRecord: Sendable {
    public var query: Int
    public var policy: String
    public var asker: DeviceID
    public var episode: Int
    public var cluster: String
    public var split: String
    public var truth: Int
    public var action: Int
    public var actionName: String
    public var utility: Double
    public var correct: Bool
    public var startMs: Double
    public var elapsedMs: Double
    public var bytes: Double
    public var rounds: Int
    public var asks: [Mode: Int]
    public var timeouts: Int
    public var committedBy: String       // "policy" | "deadline"

    public func net(lambdaPerSec: Double, muPerByte: Double) -> Double {
        utility - lambdaPerSec * elapsedMs / 1000 - muPerByte * bytes
    }
}

public struct AskRecord: Sendable {
    public var query: Int
    public var reqID: UInt32
    public var asker: DeviceID
    public var owner: DeviceID
    public var camera: CameraID
    public var mode: Mode
    public var n: Int
    public var sentMs: Double
    public var doneMs: Double
    public var predictedMs: Double       // the policy's cost model, at send time
    public var outcome: Int
    public var timeout: Bool
    public var bytes: Double
    public var waitMs: Double            // queueing on the executing device
    public var serviceMs: Double         // pure inference time (0 for probes)
}

public struct DeviceRecord: Sendable {
    public var device: DeviceID
    public var busyMs: Double
    public var horizonMs: Double
    public var jobs: Int
    public var maxThermal: Int
    public var meanQueueAtArrival: Double
}

// MARK: - engine

public final class Simulation {
    struct Event: Comparable {
        let t: Double, seq: Int, kind: Kind
        enum Kind {
            case arrive(query: Int)
            case reqAtResponder(UInt32)
            case jobDone(DeviceID)
            case replyAtAsker(UInt32, state: PiggybackState, procMs: Double, serviceMs: Double?, generatedAt: Double)
            case cropsAtAsker(UInt32, state: PiggybackState, procMs: Double, generatedAt: Double)
            case localProbeDone(UInt32)
            case deadline(query: Int)
            case applyState(asker: DeviceID, spec: String, device: DeviceID, state: PiggybackState, observedAt: Double)
        }
        static func < (a: Event, b: Event) -> Bool { a.t != b.t ? a.t < b.t : a.seq < b.seq }
        static func == (a: Event, b: Event) -> Bool { a.seq == b.seq }
    }

    final class Device {
        let p: DeviceProfile
        var queue: [Int] = []           // job ids
        var running: Int?
        var runStart = 0.0, runEnd = 0.0
        var heat = 0.0, heatAt = 0.0
        var lastPerCropMs = 0.0
        var busyMs = 0.0
        var jobs = 0
        var maxLevel = 0
        var queueAtArrival = 0.0
        var arrivals: [(t: Double, asker: DeviceID)] = []
        var rng: SplitMix64
        init(p: DeviceProfile, seed: UInt64) { self.p = p; rng = SplitMix64(seed: seed) }

        func level(at t: Double) -> Int {
            p.thermal.level(p.thermal.advance(heat, busy: running != nil, dtMs: max(0, t - heatAt)))
        }
    }

    struct Job {
        let reqID: UInt32
        let kind: JobKind
        let n: Int
        let device: DeviceID
        let predictedMs: Double
        let enqueuedAt: Double
        var serviceMs = 0.0
    }

    final class Request {
        let id: UInt32
        let query: Int
        let p: PlannedAsk
        let asker: DeviceID
        let sentAt: Double
        let predictedMs: Double
        var arrivedAt = 0.0
        var bytes = 0.0
        var done = false
        var waitMs = 0.0
        var serviceMs = 0.0
        init(id: UInt32, query: Int, p: PlannedAsk, asker: DeviceID, sentAt: Double, predictedMs: Double) {
            self.id = id; self.query = query; self.p = p; self.asker = asker; self.sentAt = sentAt; self.predictedMs = predictedMs
        }
    }

    final class Query {
        let id: Int
        let episode: Episode
        let asker: DeviceID
        let spec: PolicySpec
        let arriveAt: Double
        var policy: AcquisitionPolicy?
        var state: AskerState?
        var pending: Set<UInt32> = []
        var bytes = 0.0
        var rounds = 0
        var asks: [Mode: Int] = [:]
        var timeouts = 0
        var committed = false
        init(id: Int, episode: Episode, asker: DeviceID, spec: PolicySpec, arriveAt: Double) {
            self.id = id; self.episode = episode; self.asker = asker; self.spec = spec; self.arriveAt = arriveAt
        }
    }

    public let ctx: SimContext
    public let settings: SimSettings
    let seed: UInt64
    public private(set) var now = 0.0
    var heap = Heap<Event>()
    var seq = 0
    var devices: [DeviceID: Device] = [:]
    var jobs: [Int: Job] = [:]
    var nextJob = 0
    var requests: [UInt32: Request] = [:]
    var nextReq: UInt32 = 1
    var queries: [Int: Query] = [:]
    var nextQuery = 0
    var costs: [String: CostEstimator] = [:]          // "asker|spec" → cost model
    var linkRng: SplitMix64
    /// shared memo of the reference planner (see Reference.swift)
    public var referenceCache: ReferenceCache?

    public private(set) var queryRecords: [QueryRecord] = []
    public private(set) var askRecords: [AskRecord] = []
    public var onCommit: ((QueryRecord) -> Void)?
    /// called with the asker's state and the time before every decide() (E7 belief samples)
    public var onDecide: ((AskerState, Double) -> Void)?

    public init(ctx: SimContext, settings: SimSettings, seed: UInt64) {
        self.ctx = ctx; self.settings = settings; self.seed = seed
        linkRng = SplitMix64(seed: SplitMix64.derive(seed, 0x11))
        for d in ctx.testbed.devices {
            devices[d.id] = Device(p: d, seed: SplitMix64.derive(seed, 0x22, UInt64(d.id)))
        }
    }

    // MARK: public API

    /// Schedules a query; returns its id.
    @discardableResult
    public func addQuery(at t: Double, asker: DeviceID, episode: Episode, spec: PolicySpec) -> Int {
        let id = nextQuery; nextQuery += 1
        queries[id] = Query(id: id, episode: episode, asker: asker, spec: spec, arriveAt: t)
        schedule(at: t, .arrive(query: id))
        return id
    }

    public func run(until tEnd: Double = .infinity) {
        while let e = heap.min, e.t <= tEnd {
            _ = heap.popMin()
            now = e.t
            switch e.kind {
            case .arrive(let q): start(q)
            case .reqAtResponder(let r): atResponder(r)
            case .jobDone(let d): jobDone(d)
            case .replyAtAsker(let r, let st, let proc, let svc, let gen): reply(r, st, proc, svc, gen)
            case .cropsAtAsker(let r, let st, let proc, let gen): cropsArrived(r, st, proc, gen)
            case .localProbeDone(let r): complete(r)
            case .deadline(let q): deadline(q)
            case .applyState(let a, let spec, let d, let st, let at):
                costs[costKey(a, spec)]?.noteState(d, st, observedAtMs: at)
            }
        }
        if tEnd.isFinite { now = max(now, tEnd) }
    }

    public var hasPendingEvents: Bool { !heap.isEmpty }

    public func deviceRecords(horizonMs: Double) -> [DeviceRecord] {
        devices.values.sorted { $0.p.id < $1.p.id }.map { d in
            DeviceRecord(device: d.p.id, busyMs: d.busyMs, horizonMs: horizonMs, jobs: d.jobs,
                         maxThermal: d.maxLevel, meanQueueAtArrival: d.jobs > 0 ? d.queueAtArrival / Double(d.jobs) : 0)
        }
    }

    /// True remaining work of a device at time t ≥ now (oracle information).
    public func trueQueue(_ d: DeviceID, at t: Double) -> Double {
        guard let dev = devices[d] else { return 0 }
        let queued = dev.queue.reduce(0.0) { $0 + (jobs[$1]?.predictedMs ?? 0) }
        let running = dev.running == nil ? 0 : max(0, dev.runEnd - now)
        return max(0, queued + running - max(0, t - now))
    }

    // MARK: plumbing

    func schedule(at t: Double, _ k: Event.Kind) { seq += 1; heap.insert(Event(t: t, seq: seq, kind: k)) }

    func costKey(_ a: DeviceID, _ spec: String) -> String { "\(a)|\(spec)" }

    func cost(for q: Query) -> CostEstimator {
        let key = costKey(q.asker, q.spec.name)
        if let c = costs[key] { return c }
        let asker = q.asker
        let c = ctx.factory.makeCost(q.spec, asker: asker, localQueueMs: { [unowned self] in self.trueQueue(asker, at: self.now) })
        if let s = c as? StateAwareCost, q.spec.cost == .oracle || settings.info == .oracle || q.spec.kind == .reference {
            installOracle(s, asker: asker)
        }
        costs[key] = c
        return c
    }

    func installOracle(_ s: StateAwareCost, asker: DeviceID) {
        s.queueOracle = { [unowned self] d, t in self.trueQueue(d, at: t) }
        s.thermalOracle = { [unowned self] d in self.devices[d]?.level(at: self.now) ?? 0 }
        s.arrivalOracle = { [unowned self] d in self.arrivalRate(d, excluding: asker) }
    }

    /// Jobs per ms arriving at d from other askers over the last 60 s.
    func arrivalRate(_ d: DeviceID, excluding a: DeviceID) -> Double {
        guard let dev = devices[d] else { return 0 }
        let window = min(60_000.0, max(1, now))
        let n = dev.arrivals.reversed().prefix { $0.t >= now - window }.filter { $0.asker != a }.count
        return Double(n) / window
    }

    func oneWay(_ a: DeviceID, _ b: DeviceID, bytes: Double) -> Double {
        if a == b { return 0 }
        let l = ctx.testbed.link(a, b)
        var rtt = l.rtt_ms.isEmpty ? 8 : l.rtt_ms[Int(linkRng.uniform() * Double(l.rtt_ms.count)) % l.rtt_ms.count]
        var bw = l.bytes_per_ms.isEmpty ? 2500 : l.bytes_per_ms[Int(linkRng.uniform() * Double(l.bytes_per_ms.count)) % l.bytes_per_ms.count]
        let net = ctx.testbed.network ?? settings.network
        rtt += net.extra_rtt_ms
        if let cap = net.bw_cap_bytes_per_ms { bw = min(bw, cap) }
        var t = rtt / 2 + bytes / max(bw, 1)
        if net.loss > 0, linkRng.uniform() < net.loss { t += net.rto_ms }
        return t
    }

    func stateSnapshot(_ d: DeviceID) -> PiggybackState {
        let dev = devices[d]!
        let queued = dev.queue.reduce(0.0) { $0 + (jobs[$1]?.predictedMs ?? 0) }
        let running = dev.running.map { max(0, (jobs[$0]?.predictedMs ?? 0) - (now - dev.runStart)) } ?? 0
        return PiggybackState(queueWorkMs: queued + running, thermal: dev.level(at: now),
                              perCropMs: dev.lastPerCropMs, clockMs: now, modelID: dev.p.model)
    }

    // MARK: query lifecycle

    func start(_ qid: Int) {
        guard let q = queries[qid] else { return }
        let c = cost(for: q)
        let pseed = SplitMix64.derive(seed, 0x33, UInt64(q.episode.id), UInt64(q.asker), SplitMix64.label(q.spec.name))
        do {
            if q.spec.kind == .reference {
                q.policy = ReferencePolicy(spec: q.spec, ctx: ctx, cost: c, cache: referenceCache)
            } else {
                q.policy = try ctx.factory.makePolicy(q.spec, cost: c, asker: q.asker, seed: pseed)
            }
        } catch {
            fatalError("cannot build policy \(q.spec.name): \(error)")
        }
        q.state = AskerState(prior: q.episode.prior, asker: q.asker, startMs: now, deadlineMs: now + settings.tmaxMs)
        schedule(at: now + settings.tmaxMs, .deadline(query: qid))
        step(q)
    }

    func step(_ q: Query) {
        guard !q.committed, var policy = q.policy, var s = q.state else { return }
        onDecide?(s, now)
        let d = policy.decide(s, nowMs: now)
        q.policy = policy
        switch d {
        case .commit(let a):
            commit(q, action: a, by: now >= s.deadlineMs ? "deadline" : "policy")
        case .ask(let g) where g.isEmpty || now >= s.deadlineMs:
            commit(q, action: policy.fallback(s), by: "deadline")
        case .ask(let g):
            s.round += 1
            q.state = s
            q.rounds += 1
            for p in g { issue(q, p) }
        }
    }

    func issue(_ q: Query, _ p: PlannedAsk) {
        let c = cost(for: q)
        let id = nextReq; nextReq += 1
        let pred = settings.recordAsks ? c.makespan([p], asker: q.asker, nowMs: now).mean : 0
        let r = Request(id: id, query: q.id, p: p, asker: q.asker, sentAt: now, predictedMs: pred)
        requests[id] = r
        q.pending.insert(id)
        q.asks[p.ask.mode, default: 0] += 1
        if p.owner == q.asker || p.ask.mode == .synth {
            // local work: no network
            switch p.ask.mode {
            case .probe:
                schedule(at: now + (devices[q.asker]?.p.probe_ms ?? 5), .localProbeDone(id))
            case .think, .show:
                enqueue(id, kind: .judge, n: p.n, on: q.asker)
            case .text:
                enqueue(id, kind: .describe, n: p.n, on: q.asker)
            case .synth:
                enqueue(id, kind: .synth, n: max(1, p.n), on: q.asker)
            }
        } else {
            c.noteSent(p, reqID: id, nowMs: now)
            r.bytes += Double(WireSize.request)
            schedule(at: now + oneWay(q.asker, p.owner, bytes: Double(WireSize.request)), .reqAtResponder(id))
        }
    }

    func atResponder(_ id: UInt32) {
        guard let r = requests[id] else { return }
        r.arrivedAt = now
        let owner = r.p.owner
        let probeMs = devices[owner]?.p.probe_ms ?? 5
        switch r.p.ask.mode {
        case .probe:
            let bytes = Double(WireSize.probeReply(zones: ctx.world.zones))
            r.bytes += bytes
            let st = stateSnapshot(owner)
            schedule(at: now + probeMs + oneWay(owner, r.asker, bytes: bytes),
                     .replyAtAsker(id, state: st, procMs: probeMs, serviceMs: nil, generatedAt: now + probeMs))
        case .think:
            enqueue(id, kind: .judge, n: r.p.n, on: owner)
        case .text:
            enqueue(id, kind: .describe, n: r.p.n, on: owner)
        case .show:
            let crops = ctx.bank.cropBytes(episode: queries[r.query]!.episode.id, camera: r.p.ask.camera,
                                           n: r.p.n, fallback: ctx.world.cropBytes)
            let bytes = Double(WireSize.showReply(cropBytes: [crops]) + 7 * max(0, r.p.n - 1))
            r.bytes += bytes
            schedule(at: now + probeMs + oneWay(owner, r.asker, bytes: bytes),
                     .cropsAtAsker(id, state: stateSnapshot(owner), procMs: probeMs, generatedAt: now + probeMs))
        case .synth:
            break
        }
    }

    func enqueue(_ id: UInt32, kind: JobKind, n: Int, on d: DeviceID) {
        guard let dev = devices[d], let r = requests[id] else { return }
        let lvl = dev.level(at: now)
        let pred = dev.p.profile(kind, level: lvl)?.mean(n) ?? 1000
        let jid = nextJob; nextJob += 1
        jobs[jid] = Job(reqID: id, kind: kind, n: n, device: d, predictedMs: pred, enqueuedAt: now)
        dev.queueAtArrival += trueQueue(d, at: now)
        dev.arrivals.append((now, r.asker))
        if dev.arrivals.count > 4096 { dev.arrivals.removeFirst(dev.arrivals.count - 2048) }
        dev.queue.append(jid)
        if dev.running == nil { startNext(d) }
    }

    func startNext(_ d: DeviceID) {
        guard let dev = devices[d], dev.running == nil, !dev.queue.isEmpty else { return }
        let jid = dev.queue.removeFirst()
        guard var job = jobs[jid] else { return }
        dev.heat = dev.p.thermal.advance(dev.heat, busy: false, dtMs: now - dev.heatAt); dev.heatAt = now
        let lvl = dev.p.thermal.level(dev.heat)
        dev.maxLevel = max(dev.maxLevel, lvl)
        let s = dev.p.profile(job.kind, level: lvl)?.sample(job.n, &dev.rng) ?? 1000
        job.serviceMs = s
        jobs[jid] = job
        dev.running = jid; dev.runStart = now; dev.runEnd = now + s
        requests[job.reqID]?.waitMs = now - job.enqueuedAt
        schedule(at: now + s, .jobDone(d))
    }

    func jobDone(_ d: DeviceID) {
        guard let dev = devices[d], let jid = dev.running, let job = jobs[jid] else { return }
        dev.heat = dev.p.thermal.advance(dev.heat, busy: true, dtMs: now - dev.heatAt); dev.heatAt = now
        dev.busyMs += job.serviceMs
        dev.jobs += 1
        if job.kind == .judge || job.kind == .describe { dev.lastPerCropMs = job.serviceMs / Double(max(1, job.n)) }
        dev.running = nil
        jobs[jid] = nil
        startNext(d)

        guard let r = requests[job.reqID] else { return }
        r.serviceMs = job.serviceMs
        if r.asker == d {
            // a job on the asker's own worker (local T/C, synth, or judging crops shown to it)
            if let q = queries[r.query] {
                cost(for: q).noteLocalJob(kind: job.kind, n: job.n, serviceMs: job.serviceMs, thermal: dev.level(at: now))
            }
            complete(job.reqID)
        } else {
            let bytes: Double = job.kind == .describe
                ? WireSize.textReply(n: job.n, meanTextBytes: ctx.bank.record(queries[r.query]!.episode.id)?.desc_bytes ?? ctx.world.textBytes)
                : Double(WireSize.thinkReply(n: job.n))
            r.bytes += bytes
            schedule(at: now + oneWay(d, r.asker, bytes: bytes),
                     .replyAtAsker(job.reqID, state: stateSnapshot(d), procMs: now - r.arrivedAt,
                                   serviceMs: job.serviceMs, generatedAt: now))
        }
    }

    /// S: the crops (and the owner's piggybacked state) reach the asker, which then judges
    /// them on its own worker; the ask completes when that local job finishes.
    func cropsArrived(_ id: UInt32, _ st: PiggybackState, _ procMs: Double, _ generatedAt: Double) {
        guard let r = requests[id], let q = queries[r.query] else { return }
        let c = cost(for: q)
        let rtt = (c as? StateAwareCost)?.peers[r.p.owner]?.rttMs ?? 0
        observe(q, r, st, procMs, nil)
        c.noteTransfer(from: r.p.owner, bytes: Int(r.bytes), ms: max(1, now - r.sentAt - rtt - procMs))
        enqueue(id, kind: .judge, n: r.p.n, on: r.asker)
    }

    /// Feeds a reply to the asker's cost model according to the information condition.
    func observe(_ q: Query, _ r: Request, _ st: PiggybackState, _ procMs: Double, _ serviceMs: Double?) {
        let c = cost(for: q)
        var obs = ReplyObservation(device: r.p.owner, reqID: r.id, mode: r.p.ask.mode, n: r.p.n, sentAtMs: r.sentAt,
                                   recvAtMs: now, procMs: procMs, serviceMs: serviceMs, state: st, replyBytes: Int(r.bytes))
        switch settings.info {
        case .none:
            obs.state = nil; obs.procMs = nil; obs.serviceMs = nil
            c.noteReply(obs)
        case .piggyback, .oracle:
            if settings.stalenessMs > 0 {
                obs.state = nil
                c.noteReply(obs)
                let rtt = (c as? StateAwareCost)?.peers[r.p.owner]?.rttMs ?? 0
                schedule(at: now + settings.stalenessMs,
                         .applyState(asker: q.asker, spec: q.spec.name, device: r.p.owner, state: st,
                                     observedAt: now - rtt / 2))
            } else {
                c.noteReply(obs)
            }
        }
    }

    func reply(_ id: UInt32, _ st: PiggybackState, _ procMs: Double, _ serviceMs: Double?, _ generatedAt: Double) {
        guard let r = requests[id], let q = queries[r.query] else { return }
        observe(q, r, st, procMs, serviceMs)
        complete(id)
    }

    func complete(_ id: UInt32) {
        guard let r = requests[id], !r.done, let q = queries[r.query] else { return }
        r.done = true
        let late = !q.pending.contains(id)
        var outcome = -1
        if !late, var s = q.state {
            let judgeModel: UInt8 = r.p.ask.mode == .think || r.p.ask.mode == .text
                ? (ctx.world.modelOf[r.p.owner] ?? 0) : (ctx.world.modelOf[r.asker] ?? 0)
            outcome = ctx.bank.outcome(episode: q.episode.id, ask: r.p, judgeModel: judgeModel, meta: ctx.voi.obs.meta)
            let probeMax = r.p.ask.mode == .probe ? ctx.bank.probeMax(episode: q.episode.id, camera: r.p.ask.camera) : nil
            s.record(r.p, outcome: outcome, probeMax: probeMax,
                     descriptions: r.p.ask.mode == .text ? r.p.n : 0, voi: ctx.voi, world: ctx.world)
            q.state = s
            q.pending.remove(id)
            q.bytes += r.bytes
        }
        if settings.recordAsks {
            askRecords.append(AskRecord(query: q.id, reqID: id, asker: r.asker, owner: r.p.owner, camera: r.p.ask.camera,
                                        mode: r.p.ask.mode, n: r.p.n, sentMs: r.sentAt, doneMs: now,
                                        predictedMs: r.predictedMs, outcome: outcome, timeout: late, bytes: r.bytes,
                                        waitMs: r.waitMs, serviceMs: r.serviceMs))
        }
        requests[id] = nil
        if !late && q.pending.isEmpty { step(q) }
    }

    func deadline(_ qid: Int) {
        guard let q = queries[qid], !q.committed, var s = q.state else { return }
        for id in q.pending {
            guard let r = requests[id] else { continue }
            s.record(r.p, outcome: nil, voi: ctx.voi, world: ctx.world)
            q.timeouts += 1
            q.bytes += r.bytes                  // the request was sent either way
        }
        q.pending.removeAll()
        q.state = s
        step(q)
    }

    func commit(_ q: Query, action a: Int, by: String) {
        guard !q.committed, let s = q.state else { return }
        q.committed = true
        let U = ctx.voi.U
        let y = q.episode.zone
        let u = U.utility(action: a, truth: y)
        let best = U.u.map { $0[y] }.max() ?? u
        let rec = QueryRecord(query: q.id, policy: q.spec.name, asker: q.asker, episode: q.episode.id,
                              cluster: q.episode.cluster, split: q.episode.split, truth: y, action: a,
                              actionName: U.actions[a].description, utility: u, correct: u >= best - 1e-12,
                              startMs: s.startMs, elapsedMs: now - s.startMs, bytes: q.bytes, rounds: q.rounds,
                              asks: q.asks, timeouts: q.timeouts, committedBy: by)
        queryRecords.append(rec)
        onCommit?(rec)
        q.policy = nil
    }
}
