// swift-tools-version: 6.1
//
// Device-side package: everything that depends on MLX.
//
//   CaveDevice   library linked by the app (iOS / iPadOS / macOS) and by cave-bank:
//                serial VLM worker, prompts, device data pack, telemetry, agent node
//                (responder + asker), session runner.
//   cave-bank    macOS CLI: person detection (Apple Vision), Evidence Bank generation,
//                text-baseline descriptions and synthesis, consistency checks.
//
// Builds with Xcode / xcodebuild (MLX needs its Metal shaders compiled):
//   xcodebuild -scheme cave-bank -configuration Release -destination 'platform=macOS' build
//
// Versions are pinned exactly; Package.resolved is committed.

import Foundation
import PackageDescription

// SwiftPM names a local package after its folder, so the root package's identity is the name of the
// folder the repository was cloned into (for example "cave-d"). Read it instead of hard-coding it.
let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().lastPathComponent

let package = Package(
    name: "cave-device",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [
        .library(name: "CaveDevice", targets: ["CaveDevice"]),
        .executable(name: "cave-bank", targets: ["cave-bank"]),
    ],
    dependencies: [
        .package(path: ".."),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.32.3"),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.3.5"),
        .package(url: "https://github.com/apple/swift-argument-parser", exact: "1.8.2"),
    ],
    targets: [
        .target(
            name: "CaveDevice",
            dependencies: [
                .product(name: "CaveCore", package: root),
                .product(name: "CaveNet", package: root),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]),
        .executableTarget(
            name: "cave-bank",
            dependencies: [
                "CaveDevice",
                .product(name: "CaveCore", package: root),
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]),
        .testTarget(name: "CaveDeviceTests", dependencies: ["CaveDevice"]),
    ]
)
