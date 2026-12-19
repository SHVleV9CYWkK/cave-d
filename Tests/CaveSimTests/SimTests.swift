@testable import CaveCore
@testable import CaveSim
import Foundation
import Testing

@Suite struct SimTests {
    static let ctx = Synthetic.context()

    func spec(_ name: String, _ kind: PolicyKind, cost: CostKind = .state, lambda: Double = 0.1) -> PolicySpec {
        var s = PolicySpec(name: name, kind: kind, cost: cost); s.caved.lambdaPerSec = lambda; return s
    }

    func run(_ spec: PolicySpec, episode: Int, asker: DeviceID = 1, seed: UInt64 = 1, tmax: Double = 5000,
             info: InfoCondition = .piggyback, staleness: Double = 0) -> QueryRecord {
        var st = SimSettings(); st.tmaxMs = tmax; st.info = info; st.stalenessMs = staleness
        let sim = Simulation(ctx: Self.ctx, settings: st, seed: seed)
        sim.addQuery(at: 0, asker: asker, episode: Self.ctx.bank.episodes[episode], spec: spec)
        sim.run()
        #expect(sim.queryRecords.count == 1)
        return sim.queryRecords[0]
    }

    @Test func singleRemoteThinkTakesRttPlusService() {
        // local_only on device 0 (two local cameras → serialised on the Mac: 2 × (30 + 4·350))
        let r = run(spec("local", .localOnly), episode: 3, asker: 0)
        #expect(r.elapsedMs > 2 * (30 + 4 * 350) * 0.7 && r.elapsedMs < 2 * (30 + 4 * 350) * 1.3)
        #expect(r.bytes == 0)
        #expect(r.asks[.think] == 2)
    }

    @Test func deterministicGivenSeed() {
        let s = spec("caved", .caved)
        for e in 0..<10 {
            let a = run(s, episode: e, seed: 42), b = run(s, episode: e, seed: 42)
            #expect(a.elapsedMs == b.elapsedMs && a.action == b.action && a.bytes == b.bytes)
        }
    }

    @Test func everyPolicyCommitsWithinDeadline() {
        let specs = [spec("caved", .caved), spec("caved_bytes", .caved, cost: .bytes), spec("caved_tokens", .caved, cost: .tokens),
                     spec("caved_homog", .caved, cost: .homog), spec("caved_static", .caved, cost: .staticCal),
                     spec("always_think", .alwaysThink), spec("always_show", .alwaysShow), spec("probe_topk", .probeTopK),
                     spec("local_only", .localOnly), spec("threshold", .threshold), spec("fastest", .fastest),
                     spec("text", .text), spec("reference", .reference)]
            + [(PolicyKind.alwaysThink, "always_think"), (.alwaysShow, "always_show"), (.probeTopK, "probe_topk"),
               (.fastest, "fastest"), (.text, "text")].map { k, n in var s = spec("\(n)_dl", k); s.deadlineAware = true; return s }
        for s in specs {
            for e in 0..<3 {
                for asker: DeviceID in [1, 3] where !((s.kind == .text || s.kind == .alwaysShow) && asker == 3) {
                    let r = run(s, episode: e, asker: asker, tmax: 3000)
                    #expect(r.elapsedMs <= 3000 + 1e-6, "\(s.name) exceeded T_max")
                }
            }
        }
        for info in InfoCondition.allCases {
            _ = run(spec("caved", .caved), episode: 1, info: info)
            _ = run(spec("caved", .caved), episode: 1, info: info, staleness: 500)
        }
    }

    /// Under a tight deadline the deadline-aware variant of always_think issues fewer asks that
    /// miss the deadline than the plain rule, and never more asks in total.
    @Test func deadlineAwareRuleWastesFewerAsks() {
        var dl = spec("always_think_dl", .alwaysThink); dl.deadlineAware = true
        var plainTimeouts = 0, awareTimeouts = 0
        for e in 0..<20 {
            let p = run(spec("always_think", .alwaysThink), episode: e, tmax: 2500)
            let a = run(dl, episode: e, tmax: 2500)
            plainTimeouts += p.timeouts; awareTimeouts += a.timeouts
            #expect(a.asks.values.reduce(0, +) <= p.asks.values.reduce(0, +))
        }
        #expect(plainTimeouts > 0, "the test needs a deadline the plain rule misses")
        #expect(awareTimeouts < plainTimeouts, "timeouts: plain \(plainTimeouts), deadline-aware \(awareTimeouts)")
    }

    @Test func herdingRaisesTailLatency() {
        func p95(rate: Double, askers: [DeviceID]) -> Double {
            var st = SimSettings(); st.tmaxMs = 60_000
            let sim = Simulation(ctx: Self.ctx, settings: st, seed: 3)
            for a in askers {
                var rng = SplitMix64(seed: UInt64(a) + 10)
                var t = rng.exponential(rate: rate / 1000)
                while t < 600_000 {
                    sim.addQuery(at: t, asker: a, episode: rng.pick(Self.ctx.bank.episodes), spec: spec("fastest", .fastest))
                    t += rng.exponential(rate: rate / 1000)
                }
            }
            sim.run()
            return Stat.quantile(sim.queryRecords.map(\.elapsedMs), 0.95)
        }
        let one = p95(rate: 0.2, askers: [1])
        let three = p95(rate: 0.2, askers: [1, 2, 3])
        #expect(three > 1.5 * one, "p95 one asker \(one) ms, three askers \(three) ms")
    }

    @Test func referenceIsNotWorseThanRestrictedCaveDOnAverage() {
        var ref = spec("reference", .reference, lambda: 0.1)
        ref.refBudget = 3; ref.refL = 6
        var cd = spec("caved_ref", .caved, cost: .oracle, lambda: 0.1)
        cd.caved.maxAsks = 3; cd.caved.candidateLimit = 6; cd.caved.maxGroup = 2; cd.caved.softmax = false
        var jr = 0.0, jc = 0.0, jt = 0.0
        let eps = Array(Self.ctx.bank.episodes.indices.prefix(30))
        for e in eps {
            jr += run(ref, episode: e).net(lambdaPerSec: 0.1, muPerByte: 0)
            jc += run(cd, episode: e).net(lambdaPerSec: 0.1, muPerByte: 0)
            jt += run(spec("always_think", .alwaysThink), episode: e).net(lambdaPerSec: 0.1, muPerByte: 0)
        }
        let n = Double(eps.count)
        #expect(jr / n >= jc / n - 0.05, "reference \(jr / n) vs caved \(jc / n)")
        #expect(jr / n >= jt / n - 0.05, "reference \(jr / n) vs always_think \(jt / n)")
    }

    @Test func experimentRunnerIsOrderIndependentOfThreads() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("cave-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let json = """
        {"name":"t","inputs":{"episodes":"x","bank":"x","obs_model":"x","testbed":"x","world":"x"},
         "split":"test","mode":"isolated","askers":[0,1],"lambdas":[0.1,0.4],"tmax_s":[3],"seeds":[0,1],
         "max_episodes":3,
         "policies":[{"name":"caved","kind":"caved"},{"name":"always_think","kind":"always_think"},
                     {"name":"reference","kind":"reference"}]}
        """
        let cfg = try JSONDecoder().decode(ExperimentConfig.self, from: Data(json.utf8))
        let r1 = ExperimentRunner(cfg: cfg, ctx: Self.ctx); r1.threads = 1
        let r4 = ExperimentRunner(cfg: cfg, ctx: Self.ctx); r4.threads = 4
        let n1 = try r1.run(out: dir.appendingPathComponent("a"))
        let n4 = try r4.run(out: dir.appendingPathComponent("b"))
        #expect(n1 == n4 && n1 == 3 * 2 * 2 * 3 * 2)
        let a = try String(contentsOf: dir.appendingPathComponent("a/queries.csv"), encoding: .utf8)
        let b = try String(contentsOf: dir.appendingPathComponent("b/queries.csv"), encoding: .utf8)
        #expect(a == b)
    }
}

@Suite struct ServiceProfileTests {
    @Test func constantProfileUsesItsSamplesForEverySize() {
        let synth = ServiceProfile(a: 5000, c: 0, sd: 100, samples: ["1": [4000, 6000]])
        #expect(synth.mean(28) == 5000 && synth.mean(1) == 5000)
        var rng = SplitMix64(seed: 1)
        for _ in 0..<20 { #expect([4000.0, 6000.0].contains(synth.sample(28, &rng))) }
        let judge = ServiceProfile(a: 50, c: 1000, sd: 10, samples: ["1": [1050]])
        #expect(judge.mean(1) == 1050 && judge.mean(4) == 4050)       // size-dependent: no fallback
    }
}
