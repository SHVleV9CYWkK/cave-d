@testable import CaveCore
@testable import CaveSim
import Foundation

/// A small synthetic testbed: 4 devices (Mac 8B, iPad 4B, iPhone 4B, mini without model),
/// 6 cameras, K = 4 zones. The Evidence Bank is sampled from simple per-model accuracies and
/// the observation model is then estimated from that bank by counting, as the real pipeline does.
enum Synthetic {
    static let K = 4

    static func world() -> World {
        World(zones: K, owner: [0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 3], modelOf: [0: 8, 1: 4, 2: 4, 3: 0],
              m: 4, k: 2, cropBytes: 30_000)
    }

    static func testbed() -> Testbed {
        func dev(_ id: DeviceID, _ name: String, _ model: UInt8, c: Double, thresholds: [Double] = []) -> DeviceProfile {
            DeviceProfile(id: id, name: name, model: model,
                          service: model == 0 ? [:] : ["judge": [ServiceProfile(a: 30, c: c, sd: 0.08 * c)],
                                                       "describe": [ServiceProfile(a: 30, c: 5 * c, sd: 0.3 * c)],
                                                       "synth": [ServiceProfile(a: 200, c: 60, sd: 30)]],
                          thermal: ThermalModel(cool_per_s: 0.01, thresholds: thresholds), probe_ms: 4)
        }
        return Testbed(devices: [dev(0, "mac", 8, c: 350), dev(1, "ipad", 4, c: 700),
                                 dev(2, "iphone_air", 4, c: 600, thresholds: [20, 40, 80]), dev(3, "iphone_mini", 0, c: 0)],
                       default_link: LinkProfile(from: 0, to: 0, rtt_ms: [6, 7, 8, 9, 12], bytes_per_ms: [2000, 2500, 3000]))
    }

    static func accuracy(_ model: UInt8) -> Double { model == 8 ? 0.85 : model == 4 ? 0.75 : 0.6 }

    /// Episodes + bank.
    static func data(n: Int, seed: UInt64 = 7) -> ([Episode], [ReplayEpisode]) {
        var rng = SplitMix64(seed: seed)
        let w = world()
        var eps: [Episode] = [], recs: [ReplayEpisode] = []
        let prior = Array(repeating: 0.75 / Double(K), count: K) + [0.25]
        for i in 0..<n {
            let u = rng.uniform()
            var y = K
            var acc = 0.0
            for (z, p) in prior.enumerated() { acc += p; if u < acc { y = z; break } }
            var cams: [RecordedCamera] = []
            for cam in w.cameras {
                let sees = y < K && rng.uniform() < 0.7 && (Int(cam) % K == y || rng.uniform() < 0.5)
                var judge: [String: [RecordedJudgment]] = [:]
                for g: UInt8 in [2, 4, 8] {
                    var js: [RecordedJudgment] = []
                    for rank in 0..<4 {
                        let isTarget = sees && rank == 0
                        let zone = isTarget ? Int8(y) : Int8(Int(rng.uniform() * Double(K)))
                        let yes = isTarget ? rng.uniform() < accuracy(g) : rng.uniform() < (1 - accuracy(g)) * 0.4
                        js.append(RecordedJudgment(zone: zone, answer: yes ? .yes : .no))
                    }
                    judge[String(g)] = js
                }
                var probe = (0..<K).map { _ in UInt8(100 + Int(rng.uniform() * 40)) }
                if sees { probe[y] = UInt8(140 + Int(rng.uniform() * 40)) }
                cams.append(RecordedCamera(camera: cam, probe: probe, counts: nil, judge: judge,
                                           crop_bytes: [28_000, 31_000, 30_000, 29_000]))
            }
            let synth: [String: Int] = ["4": rng.uniform() < 0.6 ? y : Int(rng.uniform() * Double(K + 1)),
                                        "8": rng.uniform() < 0.7 ? y : Int(rng.uniform() * Double(K + 1))]
            eps.append(Episode(id: i, dataset: "synthetic", frame: i, target: y < K ? 1 : -1, zone: y, qk: UInt32(i),
                               text: "red upper clothing", distractors: 0, split: i % 5 == 0 ? "train" : "test",
                               cluster: "c\(i / 10)", prior: prior))
            recs.append(ReplayEpisode(episode: i, cams: cams, synth: synth, desc_bytes: 120))
        }
        return (eps, recs)
    }

    /// Observation model estimated from the bank by counting (Dirichlet smoothing 1).
    static func obsModel(_ bank: ReplayBank, alpha: Double = 1) -> ObsModel {
        let w = world()
        var counts: [ObsKey: [[Double]]] = [:]
        let meta = ObsMeta()
        for e in bank.episodes {
            for cam in w.cameras {
                var keys: [(ObsKey, PlannedAsk, UInt8)] = [(ObsKey(model: 0, camera: cam, mode: .probe, n: 0), w.plan(cam, .probe, asker: 255), 0)]
                for g: UInt8 in [4, 8] {
                    keys.append((ObsKey(model: g, camera: cam, mode: .think, n: 4), w.plan(cam, .think, asker: 255), g))
                    keys.append((ObsKey(model: g, camera: cam, mode: .show, n: 2), w.plan(cam, .show, asker: 255), g))
                }
                for (k, p, g) in keys {
                    let o = bank.outcome(episode: e.id, ask: p, judgeModel: g, meta: meta)
                    counts[k, default: Array(repeating: Array(repeating: 1.0, count: K + 2), count: K + 1)][e.zone][o] += 1
                }
            }
        }
        let table = counts.mapValues { rows in rows.map { r in let s = r.reduce(0, +); return r.map { $0 / s } } }
        return ObsModel(zones: K, alpha: alpha, table: table, meta: meta)
    }

    static func context(n: Int = 200) -> SimContext {
        let (eps, recs) = data(n: n)
        let bank = ReplayBank(episodes: eps, records: recs, zones: K)
        let obs = obsModel(bank)
        let tb = testbed()
        var ci = tb.costInit(byteGamma: 0.02, tokenGamma: 3)
        ci.default_rtt_ms = 8
        return SimContext(world: world(), voi: VoIEngine(obs: obs, U: .t1(zones: K)), costInit: ci, testbed: tb, bank: bank)
    }
}
