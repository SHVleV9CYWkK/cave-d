@testable import CaveCore
import Foundation
import Testing

// Properties of the decision core (value of information, fusion, cost model), wire format and policies.

@Suite struct VoITests {
    @Test func voiIsNonNegative() {
        var rng = SplitMix64(seed: 1)
        let K = 4
        for _ in 0..<200 {
            let key = ObsKey(model: 4, camera: 0, mode: .think, n: 4)
            let obs = ObsModel(zones: K, alpha: 1, table: [key: Fixture.stochastic(K + 1, K + 2, &rng, sharp: 3)])
            let voi = VoIEngine(obs: obs, U: .t1(zones: K))
            let b = Belief(prior: Fixture.randomPrior(K + 1, &rng))
            #expect(voi.expectedBest(b, b, [key][...]) - b.best(voi.U).value >= -1e-12)
        }
    }

    @Test func uninformativeObservationHasZeroValue() {
        var rng = SplitMix64(seed: 2)
        let K = 3
        let row = Array(repeating: 1.0 / Double(K + 2), count: K + 2)
        let key = ObsKey(model: 4, camera: 0, mode: .think, n: 4)
        let obs = ObsModel(zones: K, alpha: 1, table: [key: Array(repeating: row, count: K + 1)])
        let voi = VoIEngine(obs: obs, U: .t1(zones: K))
        for _ in 0..<50 {
            let b = Belief(prior: Fixture.randomPrior(K + 1, &rng))
            #expect(abs(voi.voi(b, b, keys: [key])) < 1e-12)
        }
    }

    /// Two individually partial but jointly perfect asks are worth the value of perfect
    /// information: EVPI = Σ_y p(y) max_a U(a, y) − max_a Σ_y p(y) U(a, y).
    @Test func jointlyPerfectAsksReachEVPI() {
        let K = 3                                   // y ∈ {0, 1, 2, ∅}
        func indicator(_ f: (Int) -> Bool) -> [[Double]] {
            (0...K).map { y in var r = Array(repeating: 0.0, count: K + 2); r[f(y) ? 1 : 0] = 1; return r }
        }
        let a = ObsKey(model: 8, camera: 0, mode: .think, n: 4)
        let b = ObsKey(model: 8, camera: 1, mode: .think, n: 4)
        let obs = ObsModel(zones: K, alpha: 1, table: [a: indicator { $0 == 0 || $0 == 1 },
                                                       b: indicator { $0 == 0 || $0 == 2 }])
        let U = UtilityMatrix.t1(zones: K)
        let voi = VoIEngine(obs: obs, U: U)
        var rng = SplitMix64(seed: 3)
        for _ in 0..<50 {
            let p = Fixture.randomPrior(K + 1, &rng)
            let bel = Belief(prior: p)
            let evpi = (0...K).reduce(0.0) { acc, y in acc + bel.p[y] * U.u.map { $0[y] }.max()! } - bel.best(U).value
            #expect(abs(voi.voi(bel, bel, keys: [a, b]) - evpi) < 1e-9)
            #expect(voi.voi(bel, bel, keys: [a]) <= evpi + 1e-12)
        }
    }

    /// Proposition 3 (Blackwell): if S's channel is a garbling of T's (S = T·G), then
    /// VoI(T) ≥ VoI(S) for every prior and every utility.
    @Test func garblingNeverIncreasesValue() {
        var rng = SplitMix64(seed: 4)
        let K = 5
        let t = ObsKey(model: 4, camera: 0, mode: .think, n: 4)
        let s = ObsKey(model: 4, camera: 0, mode: .show, n: 2)
        for _ in 0..<100 {
            let T = Fixture.stochastic(K + 1, K + 2, &rng, sharp: 4)
            let G = Fixture.stochastic(K + 2, K + 2, &rng, sharp: 2)
            let S = T.map { row in (0..<(K + 2)).map { o2 in (0..<(K + 2)).reduce(0.0) { $0 + row[$1] * G[$1][o2] } } }
            let obs = ObsModel(zones: K, alpha: 1, table: [t: T, s: S])
            let voi = VoIEngine(obs: obs, U: .t1(zones: K))
            let b = Belief(prior: Fixture.randomPrior(K + 1, &rng))
            #expect(voi.voi(b, b, keys: [t]) >= voi.voi(b, b, keys: [s]) - 1e-12)
        }
    }

    @Test func temperedUpdateMatchesClosedForm() {
        let b = Belief(prior: [0.5, 0.3, 0.2])
        let u = b.updated([0.9, 0.1, 0.4], alpha: 0.5)
        let raw = [0.5 * 0.9.squareRoot(), 0.3 * 0.1.squareRoot(), 0.2 * 0.4.squareRoot()]
        let s = raw.reduce(0, +)
        for i in 0..<3 { #expect(abs(u.p[i] - raw[i] / s) < 1e-12) }
    }
}

@Suite struct CostTests {
    @Test func rlsConvergesOnNoiselessData() {
        var r = RLS2(a: 0, c: 0, sd: 100, forget: 0.99)
        for i in 0..<200 { let j = Double(1 + i % 8); r.update(j: j, s: 35 + 410 * j) }
        #expect(abs(r.a - 35) < 1e-3)
        #expect(abs(r.c - 410) < 1e-3)
    }

    @Test func makespanSerialisesSameDeviceAndParallelisesAcrossDevices() {
        let w = Fixture.world()
        let cost = StateAwareCost(peers: Fixture.costInit().peerViews(asker: 1), local: 1, zones: w.zones,
                                  cropBytes: w.cropBytes)
        let t0 = w.plan(0, .think, asker: 1)            // camera 0 on device 0
        let t2 = w.plan(2, .think, asker: 1)            // camera 2 on device 2
        let a = cost.makespan([t0], asker: 1, nowMs: 0).mean
        let b = cost.makespan([t2], asker: 1, nowMs: 0).mean
        #expect(abs(cost.makespan([t0, t2], asker: 1, nowMs: 0).mean - max(a, b)) < 1e-9)

        // two asks executed on device 0 add up
        let w2 = World(zones: 3, owner: [0: 0, 1: 0], modelOf: [0: 8, 1: 4], m: 4, k: 2)
        let c2 = StateAwareCost(peers: Fixture.costInit().peerViews(asker: 1), local: 1, zones: 3, cropBytes: 30_000)
        let x = w2.plan(0, .think, asker: 1), y = w2.plan(1, .think, asker: 1)
        let single = c2.makespan([x], asker: 1, nowMs: 0).mean
        let s = c2.service(0, kind: .judge, n: 4).0
        #expect(abs(c2.makespan([x, y], asker: 1, nowMs: 0).mean - (single + s)) < 1e-9)
    }

    @Test func queueReportDrainsOverTime() {
        var peers = Fixture.costInit().peerViews(asker: 1)
        peers[0]!.repQueueMs = 1000; peers[0]!.repAtMs = 0
        let cost = StateAwareCost(peers: peers, local: 1, zones: 3, cropBytes: 30_000)
        #expect(abs(cost.queue(0, nowMs: 400).mean - 600) < 1e-9)
        #expect(cost.queue(0, nowMs: 5000).mean == 0)
    }

    @Test func piggybackUpdatesStateAndService() {
        let cost = StateAwareCost(peers: Fixture.costInit().peerViews(asker: 1), local: 1, zones: 3, cropBytes: 30_000)
        let before = cost.service(0, kind: .judge, n: 4).0
        let st = PiggybackState(queueWorkMs: 2500, thermal: 0, perCropMs: 700, senderClockMs: 0, modelID: 8)
        for i in 0..<50 {
            cost.noteReply(ReplyObservation(device: 0, reqID: UInt32(i), mode: .think, n: 4, sentAtMs: Double(i) * 10_000,
                                            recvAtMs: Double(i) * 10_000 + 3_000, procMs: 2_990, serviceMs: 2_800,
                                            state: st, replyBytes: 40))
        }
        #expect(cost.service(0, kind: .judge, n: 4).0 > before)
        #expect(abs(cost.service(0, kind: .judge, n: 4).0 - 2800) < 50)
        #expect(cost.peers[0]!.repQueueMs == 2500)
    }

    @Test func byteCostPrefersThinkOverShow() {
        let w = Fixture.world()
        let c = ByteCost(gammaMsPerByte: 0.01, zones: w.zones, cropBytes: w.cropBytes)
        let think = c.makespan([w.plan(0, .think, asker: 1)], asker: 1, nowMs: 0).mean
        let show = c.makespan([w.plan(0, .show, asker: 1)], asker: 1, nowMs: 0).mean
        #expect(think < show)
        #expect(c.makespan([w.plan(1, .think, asker: 1)], asker: 1, nowMs: 0).mean == 0)   // local
    }
}

@Suite struct WireTests {
    @Test func piggybackStateIsTenBytesAndRoundTrips() throws {
        let s = PiggybackState(queueWorkMs: 1234, thermal: 2, perCropMs: 456, senderClockMs: 0xDEADBEEF, modelID: 4)
        var w = ByteWriter(); s.encode(into: &w)
        #expect(w.data.count == PiggybackState.byteCount)
        #expect(w.data.count == 10)
        var r = ByteReader(w.data)
        #expect(try PiggybackState.decode(&r) == s)
    }

    @Test func messagesRoundTrip() throws {
        let st = PiggybackState(queueWorkMs: 1, thermal: 0, perCropMs: 2, senderClockMs: 3, modelID: 8)
        let h = ReplyHeader(reqID: 77, procUs: 123_456, state: st)
        let req = AskRequest(reqID: 9, queryKey: 1234, camera: 5, frame: 1995, n: 4)
        #expect(try AskRequest.decode(req.encode()) == req)
        #expect(Frame.encode(.thinkReq, req.encode()).count == WireSize.request)

        let pr = ProbeReply(header: h, maxScore: [10, 200, 30], count: [1, 2, 0])
        #expect(try ProbeReply.decode(pr.encode()) == pr)
        #expect(Frame.encode(.probeResp, pr.encode()).count == WireSize.probeReply(zones: 3))

        let tr = ThinkReply(header: h, serviceUs: 999, judgments: [.init(candidateID: 3, zone: 1, answer: .yes),
                                                                  .init(candidateID: 4, zone: -1, answer: .no)])
        #expect(try ThinkReply.decode(tr.encode()) == tr)
        #expect(Frame.encode(.thinkResp, tr.encode()).count == WireSize.thinkReply(n: 2))

        let sr = ShowReply(header: h, crops: [.init(candidateID: 1, zone: 2, jpeg: Data(repeating: 7, count: 1000))])
        #expect(try ShowReply.decode(sr.encode()) == sr)
        #expect(Frame.encode(.showResp, sr.encode()).count == WireSize.showReply(cropBytes: [1000]))

        let xr = TextReply(header: h, serviceUs: 5, descriptions: [.init(candidateID: 1, zone: 0, text: "red jacket, backpack")])
        #expect(try TextReply.decode(xr.encode()) == xr)

        let hello = Hello(deviceID: 2, role: .device, modelID: 4, cameras: [3, 4], build: "abc123")
        #expect(try Hello.decode(hello.encode()) == hello)
        let lc = LogChunk(session: "s", file: "dev2.jsonl", index: 3, isLast: true, data: Data([1, 2, 3]))
        #expect(try LogChunk.decode(lc.encode()) == lc)
    }

    @Test func frameDrainHandlesPartialAndMultipleFrames() {
        let a = Frame.encode(.ping, Ping(nonce: 1).encode())
        let b = Frame.encode(.pong, Pong(nonce: 2, state: .init(queueWorkMs: 0, thermal: 0, perCropMs: 0, senderClockMs: 0, modelID: 0)).encode())
        var buf = a + b.prefix(3)
        let first = Frame.drain(&buf)
        #expect(first.count == 1 && first[0].0 == .ping)
        buf.append(b.dropFirst(3))
        let second = Frame.drain(&buf)
        #expect(second.count == 1 && second[0].0 == .pong)
        #expect(buf.isEmpty)
    }

    @Test func outcomeSummaries() {
        let os = OutcomeSpace(zones: 4)
        #expect(os.summarize(flaggedZones: [Int]()) == 0)
        #expect(os.summarize(flaggedZones: [2]) == 3)
        #expect(os.summarize(flaggedZones: [2, 2]) == 3)
        #expect(os.summarize(flaggedZones: [1, 3]) == 5)
        #expect(os.summarize([.init(candidateID: 0, zone: -1, answer: .yes),
                              .init(candidateID: 1, zone: 0, answer: .no)]) == 0)
        #expect(os.summarizeProbe(maxScorePerZone: [10, 200, 130, 5], threshold: 128) == 5)
        #expect(ScoreQuantizer.quantize(1) == 255 && ScoreQuantizer.quantize(-1) == 0)
    }

    @Test func normalQuantile() {
        #expect(abs(Stat.normalQuantile(0.9) - 1.2815515655446004) < 1e-8)
        #expect(abs(Stat.normalQuantile(0.5)) < 1e-9)
        #expect(abs(Stat.normalQuantile(0.001) + 3.090232306167813) < 1e-7)
    }
}

@Suite struct PolicyTests {
    func setup(lambda: Double, asker: DeviceID = 1) -> (CaveD, AskerState) {
        let w = Fixture.world()
        let voi = VoIEngine(obs: Fixture.obsModel(), U: .t1(zones: w.zones))
        let f = PolicyFactory(world: w, voi: voi, costInit: Fixture.costInit())
        var spec = PolicySpec(name: "caved", kind: .caved)
        spec.caved.lambdaPerSec = lambda
        let cost = f.makeCost(spec, asker: asker)
        let p = try! f.makePolicy(spec, cost: cost, asker: asker, seed: 1) as! CaveD
        let s = AskerState(prior: [0.25, 0.25, 0.25, 0.25], asker: asker, startMs: 0, deadlineMs: 5000)
        return (p, s)
    }

    @Test func asksWhenTimeIsCheap() {
        var (p, s) = setup(lambda: 0.01)
        guard case .ask(let g) = p.decide(s, nowMs: 0) else { Issue.record("expected asks"); return }
        #expect(!g.isEmpty && g.count <= 3)
        #expect(Set(g.map(\.ask.camera)).count == g.count)      // one ask per camera
        _ = s
        s.round = 1
    }

    @Test func commitsWhenTimeIsExpensive() {
        var (p, s) = setup(lambda: 1000)
        if case .ask = p.decide(s, nowMs: 0) { Issue.record("expected commit") }
    }

    @Test func respectsDeadline() {
        var (p, s) = setup(lambda: 0.01)
        if case .ask(let g) = p.decide(s, nowMs: 4998) { Issue.record("no ask can finish before the deadline: \(g)") }
        if case .ask(let g) = p.decide(s, nowMs: 4990) { #expect(g.allSatisfy { $0.ask.mode == .probe && $0.owner == 1 }) }
        _ = s
    }

    @Test func sameSeedSameDecision() {
        var (p1, s) = setup(lambda: 0.05)
        var (p2, _) = setup(lambda: 0.05)
        #expect(p1.decide(s, nowMs: 0) == p2.decide(s, nowMs: 0))
        s.round = 0
    }

    @Test func noShowFromModelLessAsker() {
        let (p, s) = setup(lambda: 0.01, asker: 3)
        #expect(p.candidates(s).allSatisfy { $0.ask.mode != .show })
    }

    @Test func textBaselineMapsSynthesis() {
        let w = Fixture.world()
        let voi = VoIEngine(obs: Fixture.obsModel(), U: .t1(zones: w.zones))
        var p = TextCollab(world: w, voi: voi)
        var s = AskerState(prior: [0.25, 0.25, 0.25, 0.25], asker: 1, startMs: 0, deadlineMs: 5000)
        guard case .ask(let g) = p.decide(s, nowMs: 0) else { Issue.record("expected C asks"); return }
        #expect(g.count == 4)
        for a in g { s.record(a, outcome: 0, descriptions: a.ask.mode == .text ? 4 : 0, voi: voi, world: w) }
        s.round = 1
        guard case .ask(let y) = p.decide(s, nowMs: 100), y.first?.ask.mode == .synth else { Issue.record("expected synth"); return }
        s.record(y[0], outcome: 2, voi: voi, world: w)
        #expect(p.decide(s, nowMs: 200) == .commit(actionIndex: voi.U.index(of: .dispatch(zone: 2))!))
    }
}

@Suite struct DeadlineAwareTests {
    static let fixedRules: [PolicyKind] = [.alwaysThink, .alwaysShow, .probeTopK, .fastest, .text]

    func make(_ kind: PolicyKind, aware: Bool, asker: DeviceID = 1, cost: CostKind = .state,
              delta: Double = 0.1) throws -> (AcquisitionPolicy, CostEstimator, VoIEngine, World) {
        let w = Fixture.world()
        let voi = VoIEngine(obs: Fixture.obsModel(), U: .t1(zones: w.zones))
        let f = PolicyFactory(world: w, voi: voi, costInit: Fixture.costInit())
        var spec = PolicySpec(name: "\(kind.rawValue)\(aware ? "_dl" : "")", kind: kind, cost: cost)
        spec.deadlineAware = aware
        spec.caved.delta = delta
        let c = f.makeCost(spec, asker: asker)
        return (try f.makePolicy(spec, cost: c, asker: asker, seed: 1), c, voi, w)
    }

    func state(deadline: Double, asker: DeviceID = 1) -> AskerState {
        AskerState(prior: [0.25, 0.25, 0.25, 0.25], asker: asker, startMs: 0, deadlineMs: deadline)
    }

    func feasible(_ g: [PlannedAsk], _ c: CostEstimator, asker: DeviceID, now: Double, deadline: Double, delta: Double = 0.1) -> Bool {
        let (m, sd) = c.makespan(g, asker: asker, nowMs: now)
        return now + m + Stat.normalQuantile(1 - delta) * sd <= deadline
    }

    @Test func generousDeadlineKeepsEveryAsk() throws {
        for kind in Self.fixedRules {
            var (plain, _, _, _) = try make(kind, aware: false)
            var (aware, _, _, _) = try make(kind, aware: true)
            let s = state(deadline: 600_000)
            #expect(plain.decide(s, nowMs: 0) == aware.decide(s, nowMs: 0), "\(kind)")
        }
    }

    @Test func keptGroupMeetsTheChanceConstraintAndDroppedAsksWouldNot() throws {
        // always_think from the iPad: T on the Mac, the iPad itself and the iPhone Air, and S of the
        // model-less mini's camera, which queues on the iPad behind the local T
        let deadline = 2600.0
        var (plain, _, _, _) = try make(.alwaysThink, aware: false)
        var (aware, cost, _, _) = try make(.alwaysThink, aware: true)
        let s = state(deadline: deadline)
        guard case .ask(let all) = plain.decide(s, nowMs: 0), case .ask(let kept) = aware.decide(s, nowMs: 0) else {
            Issue.record("expected asks"); return
        }
        #expect(kept.count < all.count)
        #expect(feasible(kept, cost, asker: 1, now: 0, deadline: deadline))
        var prefix: [PlannedAsk] = []
        for p in all {                      // kept asks keep the rule's order; dropped ones break the constraint
            if kept.contains(p) { prefix.append(p) } else {
                #expect(!feasible(prefix + [p], cost, asker: 1, now: 0, deadline: deadline), "\(p) was feasible")
            }
        }
        #expect(prefix == kept)
    }

    @Test func largerDeltaIsStricter() throws {
        let s = state(deadline: 2600)
        var (loose, _, _, _) = try make(.alwaysThink, aware: true, delta: 0.4)
        var (strict, _, _, _) = try make(.alwaysThink, aware: true, delta: 0.01)
        guard case .ask(let a) = loose.decide(s, nowMs: 0) else { Issue.record("expected asks"); return }
        switch strict.decide(s, nowMs: 0) {
        case .ask(let b): #expect(b.count <= a.count)
        case .commit: break
        }
    }

    @Test func commitsTheFallbackWhenNothingIsFeasible() throws {
        for kind in Self.fixedRules {
            var (aware, _, _, _) = try make(kind, aware: true)
            let s = state(deadline: 5000)
            #expect(aware.decide(s, nowMs: 4999) == .commit(actionIndex: aware.fallback(s)), "\(kind)")
        }
    }

    @Test func textVariantSkipsAnInfeasibleSynthesis() throws {
        var (aware, cost, voi, w) = try make(.text, aware: true)
        var s = state(deadline: 5000)
        guard case .ask(let g) = aware.decide(s, nowMs: 0) else { Issue.record("expected C asks"); return }
        for a in g { s.record(a, outcome: 0, descriptions: a.ask.mode == .text ? 4 : 0, voi: voi, world: w) }
        s.round = 1
        let synth = PlannedAsk(ask: TextCollab.synthAsk, owner: 1, n: s.descriptions)
        let late = 5000 - cost.makespan([synth], asker: 1, nowMs: 4900).mean / 2
        #expect(aware.decide(s, nowMs: late) == .commit(actionIndex: aware.fallback(s)))
        guard case .ask(let y) = aware.decide(s, nowMs: 100) else { Issue.record("expected synth"); return }
        #expect(y.map(\.ask) == [TextCollab.synthAsk])
    }

    @Test func onlyFixedRulesWithAStateAwareCostModel() throws {
        #expect(throws: CaveError.self) { _ = try make(.caved, aware: true) }
        #expect(throws: CaveError.self) { _ = try make(.alwaysThink, aware: true, cost: .bytes) }
        #expect(throws: CaveError.self) { _ = try make(.alwaysThink, aware: true, cost: .tokens) }
        let (p, _, _, _) = try make(.probeTopK, aware: true)
        #expect(p.name == "probe_topk_dl")
    }

    @Test func specDecodesFromConfigJSON() throws {
        let json = #"{"name":"always_think_dl","kind":"always_think","cost":"state","deadline_aware":true,"caved":{"delta":0.2}}"#
        let s = try JSONDecoder().decode(PolicySpec.self, from: Data(json.utf8))
        #expect(s.deadlineAware && s.caved.delta == 0.2 && s.kind == .alwaysThink && !s.dependsOnLambda)
        let plain = try JSONDecoder().decode(PolicySpec.self, from: Data(#"{"name":"t","kind":"text"}"#.utf8))
        #expect(!plain.deadlineAware)
        let back = try JSONDecoder().decode(PolicySpec.self, from: JSONEncoder().encode(s))
        #expect(back == s)
    }
}

@Suite struct ModelRegistryTests {
    @Test func tagsAndFoldersAreUnique() {
        let tags = ModelRegistry.all.map(\.tag), dirs = ModelRegistry.all.map(\.dir)
        #expect(Set(tags).count == tags.count && Set(dirs).count == dirs.count)
        #expect(!tags.contains(0))                      // 0 means "no VLM"
    }

    @Test func namesForLogs() {
        #expect(ModelRegistry.name(0) == "none")
        #expect(ModelRegistry.name(8) == "Qwen3-VL-8B")
        #expect(ModelRegistry.name(115) == "FastVLM-1.5B")
        #expect(ModelRegistry.name(216) == "LFM2.5-VL-1.6B")
        #expect(ModelRegistry.name(42) == "model42")
    }

    @Test func familySizes() {
        let byFamily = Dictionary(grouping: ModelRegistry.all, by: \.family)
        #expect(byFamily["qwen3-vl"]?.count == 3 && byFamily["fastvlm"]?.count == 3)
        #expect(byFamily["lfm2.5-vl"]?.count == 2)          // 1.6B and 3B (deviations 2026-12-14)
    }
}
