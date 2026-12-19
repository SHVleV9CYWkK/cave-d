@testable import CaveCore
@testable import CaveSim
import Foundation
import Testing

/// Scale-out (prereg.md): device copies, the suite runner and its N = 4 check, decide() benchmark.
@Suite struct ScaleTests {
    static let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    /// The synthetic testbed with a distinct measured link for every ordered pair.
    static func testbed() -> Testbed {
        var tb = Synthetic.testbed()
        tb.default_link = nil
        for a: DeviceID in 0..<4 {
            for b: DeviceID in 0..<4 where a != b {
                let base = Double(10 * a + b)
                tb.links.append(LinkProfile(from: a, to: b, rtt_ms: [base + 1, base + 2, base + 3],
                                            bytes_per_ms: [1000 + base, 2000 + base]))
            }
        }
        return tb
    }

    @Test func copiesTakeTheOriginalsProfilesAndLinks() throws {
        let tb = Self.testbed()
        let x = try tb.withCopies([4: 2, 5: 1])
        #expect(x.devices.map(\.id) == [0, 1, 2, 3, 4, 5])
        let c = x.device(4)!, o = tb.device(2)!
        #expect(c.name == "iphone_air_copy" && c.model == o.model && c.probe_ms == o.probe_ms)
        #expect(c.thermal.thresholds == o.thermal.thresholds && c.thermal.cool_per_s == o.thermal.cool_per_s)
        #expect(c.service["judge"]![0].c == o.service["judge"]![0].c)
        // links among measured devices are unchanged; a link with a copy is the originals' link
        for a: DeviceID in 0..<4 { for b: DeviceID in 0..<4 where a != b { #expect(x.link(a, b).rtt_ms == tb.link(a, b).rtt_ms) } }
        #expect(x.link(4, 0).rtt_ms == tb.link(2, 0).rtt_ms && x.link(0, 4).bytes_per_ms == tb.link(0, 2).bytes_per_ms)
        #expect(x.link(4, 5).rtt_ms == tb.link(2, 1).rtt_ms && x.link(5, 4).rtt_ms == tb.link(1, 2).rtt_ms)
        // device ↔ own copy: the original's links to all other measured devices, pooled
        let pooled = tb.link(2, 0).rtt_ms + tb.link(2, 1).rtt_ms + tb.link(2, 3).rtt_ms
        #expect(x.link(2, 4).rtt_ms == pooled && x.link(4, 2).rtt_ms == pooled)
        #expect(x.link(1, 5).bytes_per_ms == tb.link(1, 0).bytes_per_ms + tb.link(1, 2).bytes_per_ms + tb.link(1, 3).bytes_per_ms)
        #expect(throws: CaveError.self) { try tb.withCopies([4: 9]) }
        #expect(throws: CaveError.self) { try tb.withCopies([2: 1]) }
    }

    @Test func calibrationCopies() throws {
        let tb = Self.testbed()
        let ci = tb.costInit()
        let x = try ci.withCopies([4: 2], pooled: tb.pooledMedians([4: 2]))
        #expect(x.devices.count == 5 && x.device(4)!.name == "iphone_air_copy")
        #expect(x.device(4)!.service["judge"]![0] == ci.device(2)!.service["judge"]![0])
        #expect(x.link(4, 0) == ci.link(2, 0) && x.link(1, 4) == ci.link(1, 2))
        let p = tb.pooledLink(2)
        #expect(x.link(2, 4).rtt == Stat.quantile(p.rtt_ms, 0.5) && x.link(4, 2).bw == Stat.quantile(p.bytes_per_ms, 0.5))
        // without samples (decide() benchmark): median of the original's calibrated links
        let y = try ci.withCopies([4: 2])
        #expect(y.link(2, 4).rtt == Stat.quantile([ci.link(2, 0).rtt, ci.link(2, 1).rtt, ci.link(2, 3).rtt], 0.5))
    }

    /// Writes the synthetic inputs, with `world`, as files loadContext reads.
    static func files(world: String, dir: URL) throws -> ExperimentConfig {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let (eps, recs) = Synthetic.data(n: 60)
        let bank = ReplayBank(episodes: eps, records: recs, zones: Synthetic.K)
        let enc = JSONEncoder()
        func jsonl<T: Encodable>(_ xs: [T]) throws -> Data {
            Data(try xs.map { String(decoding: try enc.encode($0), as: UTF8.self) }.joined(separator: "\n").utf8)
        }
        try jsonl(eps).write(to: dir.appendingPathComponent("episodes.jsonl"))
        try jsonl(recs).write(to: dir.appendingPathComponent("bank.jsonl"))
        try Synthetic.obsModel(bank).jsonData().write(to: dir.appendingPathComponent("obs.json"))
        try enc.encode(testbed()).write(to: dir.appendingPathComponent("testbed.json"))
        try enc.encode(testbed().costInit()).write(to: dir.appendingPathComponent("cost_init.json"))
        try Data(world.utf8).write(to: dir.appendingPathComponent("world.json"))
        let json = """
        {"name":"t","inputs":{"episodes":"episodes.jsonl","bank":"bank.jsonl","obs_model":"obs.json",
         "testbed":"testbed.json","world":"world.json","cost_init":"cost_init.json"},
         "split":"test","mode":"isolated","lambdas":[0.2],"tmax_s":[5],"seeds":[0],"record_asks":true,
         "policies":[{"name":"always_think","kind":"always_think"}]}
        """
        return try JSONDecoder().decode(ExperimentConfig.self, from: Data(json.utf8))
    }

    @Test func worldWithCopiesLoadsExpandedProfilesAndJudgesWithTheCopysModel() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("cave-scale-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        // N = 5 on the synthetic world: the iPhone Air's copy (4B) takes camera 1 from the Mac (8B)
        let world = """
        {"zones":4,"cameras":[{"camera":0,"device":0},{"camera":1,"device":4},{"camera":2,"device":1},
         {"camera":3,"device":1},{"camera":4,"device":2},{"camera":5,"device":3}],
         "devices":[{"id":0,"model":8},{"id":1,"model":4},{"id":2,"model":4},{"id":3,"model":0},
                    {"id":4,"model":4,"copy_of":2}],"m":4,"k":2}
        """
        let cfg = try Self.files(world: world, dir: dir)
        let ctx = try loadContext(cfg, base: dir)
        #expect(ctx.world.devices == [0, 1, 2, 3, 4] && ctx.world.owner[1] == 4)
        #expect(ctx.testbed.devices.count == 5 && ctx.costInit.devices.count == 5)
        #expect(ctx.testbed.link(4, 2).rtt_ms == Self.testbed().pooledLink(2).rtt_ms)
        var st = SimSettings(); st.recordAsks = true; st.tmaxMs = 20_000
        var think = PolicySpec(name: "always_think", kind: .alwaysThink); think.caved.lambdaPerSec = 0.2
        var copyServed = 0
        for e in ctx.bank.episodes.prefix(10) {
            let sim = Simulation(ctx: ctx, settings: st, seed: 3)
            sim.addQuery(at: 0, asker: 0, episode: e, spec: think)
            sim.run()
            for a in sim.askRecords where a.camera == 1 && a.outcome >= 0 {
                #expect(a.owner == 4)
                copyServed += 1
                let p = PlannedAsk(ask: Ask(camera: 1, mode: .think), owner: 4, n: 4)
                #expect(a.outcome == ctx.bank.outcome(episode: e.id, ask: p, judgeModel: 4, meta: ctx.voi.obs.meta))
                let svc = ctx.testbed.device(2)!.service["judge"]![0]
                #expect(abs(a.serviceMs - (svc.a + svc.c * 4)) < 6 * svc.sd + 1)      // the Air's profile
            }
        }
        #expect(copyServed > 0)
        // a copy must run its original's model
        let bad = world.replacingOccurrences(of: "{\"id\":4,\"model\":4,\"copy_of\":2}", with: "{\"id\":4,\"model\":8,\"copy_of\":2}")
        try Data(bad.utf8).write(to: dir.appendingPathComponent("world.json"))
        #expect(throws: CaveError.self) { try loadContext(cfg, base: dir) }
    }

    @Test func copyDrawsItsOwnServiceTimes() {
        var tb = Synthetic.testbed()
        tb = (try? tb.withCopies([4: 2])) ?? tb
        let sim = Simulation(ctx: SimTests.ctx, settings: SimSettings(), seed: 11)
        let sim2 = Simulation(ctx: SimContext(world: SimTests.ctx.world, voi: SimTests.ctx.voi, costInit: SimTests.ctx.costInit,
                                              testbed: tb, bank: SimTests.ctx.bank), settings: SimSettings(), seed: 11)
        #expect(sim.devices[4] == nil && sim2.devices[4] != nil)
        var a = sim2.devices[2]!.rng, b = sim2.devices[4]!.rng
        #expect((0..<4).map { _ in a.next() } != (0..<4).map { _ in b.next() })
        var c = sim.devices[2]!.rng
        var a2 = sim2.devices[2]!.rng
        #expect(c.next() == a2.next())          // adding a copy leaves the original's stream unchanged
    }

    // MARK: suite and the N = 4 check

    static let isoRef = """
    {"name":"ref_iso","inputs":{"episodes":"x","bank":"x","obs_model":"x","testbed":"x","world":"w4"},
     "split":"test","mode":"isolated","lambdas":[0.1,0.4],"tmax_s":[3,5],"seeds":[0,1],"max_episodes":3,"record_asks":true,
     "policies":[{"name":"caved","kind":"caved"},{"name":"always_think","kind":"always_think"},
                 {"name":"reference","kind":"reference","cost":"oracle","ref_budget":2,"ref_l":3},{"name":"text_dl","kind":"text","deadline_aware":true}]}
    """
    static let conRef = """
    {"name":"ref_con","inputs":{"episodes":"x","bank":"x","obs_model":"x","testbed":"x","world":"w4"},
     "split":"test","mode":"concurrent","lambdas":[0.2],"tmax_s":[5],"seeds":[0,1],"info":["none","piggyback","oracle"],
     "concurrency":{"asker_sets":[[1],[0,1,2,3]],"rate_per_s":[0.1,0.3],"horizon_s":60,"warmup_s":10},
     "policies":[{"name":"caved","kind":"caved"},{"name":"fastest_dl","kind":"fastest","deadline_aware":true}]}
    """

    static func suite(policiesIso: String? = nil, lambdaIso: Double = 0.4) throws -> ExperimentSuite {
        let iso = try JSONSerialization.jsonObject(with: Data(isoRef.utf8)) as! [String: Any]
        let con = try JSONSerialization.jsonObject(with: Data(conRef.utf8)) as! [String: Any]
        var p1 = iso, p2 = con
        p1["name"] = "isolated"; p1["lambdas"] = [lambdaIso]; p1["tmax_s"] = [5]
        if let p = policiesIso { p1["policies"] = try JSONSerialization.jsonObject(with: Data(p.utf8)) }
        p2["name"] = "concurrent"; p2["seeds"] = [1]
        p2["concurrency"] = ["asker_sets": ["all"], "rate_per_s": [0.1], "horizon_s": 60, "warmup_s": 10]
        let s: [String: Any] = ["name": "scale", "worlds": ["4": "w4", "5": "w5"], "parts": [p1, p2]]
        return try JSONDecoder().decode(ExperimentSuite.self, from: JSONSerialization.data(withJSONObject: s))
    }

    @Test func n4PartsReproduceTheReferenceCellsExactly() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("cave-check-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let s = try Self.suite()
        let refs = try [Self.isoRef, Self.conRef].map { try JSONDecoder().decode(ExperimentConfig.self, from: Data($0.utf8)) }
        for (p, ref) in zip(s.parts, refs) {
            let part = try s.config(p, n: 4)
            #expect(part.inputs.world == "w4" && part.name == "scale_\(p.name)_n4")
            let (rows, diffs) = try ScaleCheck.run(part: part, partContext: SimTests.ctx, reference: ref,
                                                   referenceContext: SimTests.ctx, dir: dir.appendingPathComponent(p.name), threads: 4)
            #expect(rows > 0)
            #expect(diffs.isEmpty, "\(diffs)")
            // and the restricted reference really is a part of the full reference run
            let full = ExperimentRunner(cfg: ref, ctx: SimTests.ctx); full.threads = 4
            _ = try full.run(out: dir.appendingPathComponent("\(p.name)_full"))
            let cells = try String(contentsOf: dir.appendingPathComponent("\(p.name)/scale/queries.csv"), encoding: .utf8)
                .split(separator: "\n").dropFirst()
            let all = Set(try String(contentsOf: dir.appendingPathComponent("\(p.name)_full/queries.csv"), encoding: .utf8)
                .split(separator: "\n").dropFirst())
            #expect(cells.allSatisfy { all.contains($0) })
        }
        // the concurrent part's "all" is the four devices, labelled like the reference's [0,1,2,3]
        let q = try String(contentsOf: dir.appendingPathComponent("concurrent/scale/queries.csv"), encoding: .utf8)
        #expect(q.contains(",0+1+2+3,0.1,"))
    }

    @Test func checkRejectsPartsThatAreNotSubGrids() throws {
        let ref = try JSONDecoder().decode(ExperimentConfig.self, from: Data(Self.isoRef.utf8))
        let fewer = try Self.suite(policiesIso: #"[{"name":"caved","kind":"caved"}]"#)
        #expect(throws: CaveError.self) {
            try ScaleCheck.referenceCells(part: fewer.config(fewer.parts[0], n: 4), reference: ref, devices: [0, 1, 2, 3])
        }
        let otherLambda = try Self.suite(lambdaIso: 0.2)
        #expect(throws: CaveError.self) {
            try ScaleCheck.referenceCells(part: otherLambda.config(otherLambda.parts[0], n: 4), reference: ref, devices: [0, 1, 2, 3])
        }
    }

    /// configs/e2_scale.json is a sub-grid of configs/e2_main.json and configs/e3_concurrency.json
    /// at N = 4, as registered: T_max 5 s, λ 0.2, seeds 0–4, all policies, every device asking.
    @Test func registeredSuiteMatchesE2MainAndE3Concurrency() throws {
        let s = try ExperimentSuite.load(Self.repo.appendingPathComponent("configs/e2_scale.json"))
        let e2 = try ExperimentConfig.load(Self.repo.appendingPathComponent("configs/e2_main.json"))
        let e3 = try ExperimentConfig.load(Self.repo.appendingPathComponent("configs/e3_concurrency.json"))
        #expect(s.sizes == [4, 5, 6, 7] && s.worlds["4"] == e2.inputs.world && s.worlds["4"] == e3.inputs.world)
        let iso = try s.part("isolated"), con = try s.part("concurrent")
        #expect(iso.mode == "isolated" && iso.askers == nil && iso.tmax_s == [5] && iso.lambdas == [0.2] && iso.seeds == [0, 1, 2, 3, 4])
        #expect(con.concurrency?.asker_sets == [[]] && con.concurrency?.rate_per_s == [0.2] && con.info == InfoCondition.allCases)
        _ = try ScaleCheck.referenceCells(part: s.config(iso, n: 4), reference: e2, devices: [0, 1, 2, 3])
        _ = try ScaleCheck.referenceCells(part: s.config(con, n: 4), reference: e3, devices: [0, 1, 2, 3])
        for n in [5, 6, 7] { #expect(try s.config(iso, n: n).inputs.world == "data/wildtrack/scale/world_n\(n).json") }
    }

    // MARK: decide() benchmark

    @Test func decideBenchSyntheticWorldCyclesTheMeasuredDevices() throws {
        let ctx = SimTests.ctx
        var ci = ctx.costInit
        ci.devices = ci.devices.sorted { $0.id < $1.id }
        let (w, c, o) = try DecideBench.synthetic(world: ctx.world, costInit: ci, obs: ctx.voi.obs, cameras: 16)
        #expect(w.cameras.count == 16 && w.devices.count == 16 && w.owner[13] == 13)
        #expect(w.modelOf[5] == ctx.world.modelOf[1] && w.modelOf[14] == ctx.world.modelOf[2])
        #expect(c.devices.count == 16 && c.device(9)!.service["judge"]![0] == ci.device(1)!.service["judge"]![0])
        // camera j has the matrices of base camera j mod 6
        let k = ObsKey(model: 8, camera: 2, mode: .think, n: 4)
        #expect(o.matrix(ObsKey(model: 8, camera: 14, mode: .think, n: 4))! == ctx.voi.obs.matrix(k)!)
        #expect(o.keys.count == 16 * (ctx.voi.obs.keys.count / 6))
    }

    @Test func decideBeliefsAreStatesCaveDDecidedFrom() throws {
        let ctx = SimTests.ctx
        let a = try DecideBeliefs.sample(ctx: ctx, count: 40, seed: 1)
        let b = try DecideBeliefs.sample(ctx: ctx, count: 40, seed: 1)
        #expect(a == b && a.count == 40)
        let test = Set(ctx.bank.episodes.filter { $0.split == "test" }.map(\.id))
        #expect(a.allSatisfy { test.contains($0.episode) && $0.remaining_ms > 0 && $0.remaining_ms <= 5000 })
        #expect(a.allSatisfy { abs($0.b.reduce(0, +) - 1) < 1e-9 && $0.b.count == Synthetic.K + 1 })
        #expect(a.contains { $0.round > 0 } && a.contains { $0.round == 0 })      // posteriors, not only priors
    }

    @Test func decideBenchRuns() throws {
        let ctx = SimTests.ctx
        let bf = DecideBench.BeliefFile(source: "test", zones: Synthetic.K, samples: try DecideBeliefs.sample(ctx: ctx, count: 6))
        var st = DecideBench.Settings()
        st.cameras = [7, 9]; st.calls = 8; st.warmup = 1
        let rows = try DecideBench.run(settings: st, world: ctx.world, costInit: ctx.costInit, obs: ctx.voi.obs, beliefs: bf)
        #expect(rows.map(\.cameras) == [7, 7, 9, 9] && rows.map(\.policy) == ["caved", "caved_restricted", "caved", "caved_restricted"])
        for r in rows {
            #expect(r.median_ms > 0 && r.p95_ms >= r.median_ms && r.max_ms >= r.p95_ms)
            #expect(r.peak_mb != nil && r.base_mb != nil)
            #expect(r.asks_per_call <= (r.policy == "caved" ? 3 : 2))
        }
        let report = DecideBench.Report(machine: DecideBench.machine, os: "x", build: "y", settings: st, beliefs: bf.source, rows: rows)
        let back = try JSONDecoder().decode(DecideBench.Report.self, from: JSONEncoder().encode(report))
        #expect(back.rows.count == 4 && !DecideBench.machine.isEmpty)
        let wrongK = DecideBench.BeliefFile(source: "x", zones: Synthetic.K + 1, samples: bf.samples)
        #expect(throws: CaveError.self) {
            try DecideBench.run(settings: st, world: ctx.world, costInit: ctx.costInit, obs: ctx.voi.obs, beliefs: wrongK)
        }
    }
}
