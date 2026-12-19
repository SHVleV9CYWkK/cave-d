@testable import CaveCore
import Foundation

/// Small synthetic testbed used by several tests.
enum Fixture {
    static let K = 3

    /// Random row-stochastic matrix with `rows` rows and `cols` columns.
    static func stochastic(_ rows: Int, _ cols: Int, _ rng: inout SplitMix64, sharp: Double = 1) -> [[Double]] {
        (0..<rows).map { _ in
            let r = (0..<cols).map { _ in pow(rng.uniform(), sharp) }
            let s = r.reduce(0, +)
            return r.map { $0 / s }
        }
    }

    static func randomPrior(_ n: Int, _ rng: inout SplitMix64) -> [Double] {
        let r = (0..<n).map { _ in rng.uniform() + 0.01 }
        let s = r.reduce(0, +)
        return r.map { $0 / s }
    }

    /// A reasonably informative T matrix: the right zone is flagged with probability `acc`.
    static func informative(K: Int, acc: Double) -> [[Double]] {
        (0...K).map { y in
            var row = Array(repeating: (1 - acc) / Double(K + 1), count: K + 2)
            if y < K { row[y + 1] += acc } else { row[0] += acc }
            let s = row.reduce(0, +)
            return row.map { $0 / s }
        }
    }

    /// 4 devices, 4 cameras (one each), all can infer except device 3.
    static func world(K: Int = K) -> World {
        World(zones: K, owner: [0: 0, 1: 1, 2: 2, 3: 3], modelOf: [0: 8, 1: 4, 2: 4, 3: 0], m: 4, k: 2, cropBytes: 30_000)
    }

    static func obsModel(K: Int = K, acc: Double = 0.8, alpha: Double = 1) -> ObsModel {
        var t: [ObsKey: [[Double]]] = [:]
        for cam: CameraID in 0..<4 {
            t[ObsKey(model: 0, camera: cam, mode: .probe, n: 0)] = informative(K: K, acc: 0.3)
            for g: UInt8 in [4, 8] {
                t[ObsKey(model: g, camera: cam, mode: .think, n: 4)] = informative(K: K, acc: acc)
                t[ObsKey(model: g, camera: cam, mode: .show, n: 2)] = informative(K: K, acc: acc * 0.9)
            }
        }
        return ObsModel(zones: K, alpha: alpha, table: t)
    }

    static func costInit() -> CostInit {
        func dev(_ id: DeviceID, _ name: String, _ model: UInt8, c: Double) -> CostInit.Device {
            CostInit.Device(id: id, name: name, model: model,
                            service: model == 0 ? [:] : ["judge": [.init(a: 20, c: c, sd: 10)],
                                                         "describe": [.init(a: 20, c: 4 * c, sd: 40)],
                                                         "synth": [.init(a: 50, c: 30, sd: 20)]],
                            probe_ms: 5)
        }
        var ci = CostInit(devices: [dev(0, "mac", 8, c: 300), dev(1, "ipad", 4, c: 600),
                                    dev(2, "iphone_air", 4, c: 500), dev(3, "iphone_mini", 0, c: 0)])
        ci.default_rtt_ms = 8
        ci.default_bytes_per_ms = 2500
        ci.byte_gamma = 0.01
        ci.token_gamma = 2
        return ci
    }
}
