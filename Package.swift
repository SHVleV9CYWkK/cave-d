// swift-tools-version: 6.1
//
// Root package: everything that does NOT depend on MLX.
//
//   CaveCore       platform-independent decision core (types, wire format, observation
//                  model, Bayesian fusion, exact VoI, cost models, CAVE-D and baselines).
//                  Shared verbatim by the on-device app and the Replay simulator.
//   CaveSim        discrete-event Replay simulator and the Bayes-optimal reference planner.
//   cave-replay    command-line front end of CaveSim (E2 / E3 / E5 / simulator validation).
//   CaveNet        Bonjour + TCP mesh used by the app and the experiment controller
//                  (Network.framework; compiles to an empty module elsewhere).
//   cave-controller  experiment controller: distributes session configs and schedules,
//                  collects logs. It never takes part in acquisition decisions.
//
// The MLX-dependent code (on-device inference, Evidence Bank generation, the app) lives in
// the separate package under `device/`, so `swift build` / `swift test` here never needs to
// fetch or compile MLX.

import PackageDescription

let package = Package(
    name: "cave",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [
        .library(name: "CaveCore", targets: ["CaveCore"]),
        .library(name: "CaveSim", targets: ["CaveSim"]),
        .library(name: "CaveNet", targets: ["CaveNet"]),
        .executable(name: "cave-replay", targets: ["cave-replay"]),
        .executable(name: "cave-controller", targets: ["cave-controller"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser", exact: "1.8.2"),
    ],
    targets: [
        .target(name: "CaveCore"),
        .target(name: "CaveSim", dependencies: ["CaveCore"]),
        .target(name: "CaveNet", dependencies: ["CaveCore"]),
        .executableTarget(
            name: "cave-replay",
            dependencies: [
                "CaveCore", "CaveSim",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]),
        .executableTarget(
            name: "cave-controller",
            dependencies: [
                "CaveCore", "CaveNet",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]),
        .testTarget(name: "CaveCoreTests", dependencies: ["CaveCore"]),
        .testTarget(name: "CaveSimTests", dependencies: ["CaveCore", "CaveSim"]),
    ]
)
