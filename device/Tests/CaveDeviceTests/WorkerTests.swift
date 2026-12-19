@testable import CaveDevice
import Foundation
import Testing

/// Timing-only backend: every judgment takes `ms`.
struct SlowBackend: VLMBackend {
    let ms: Int
    var modelTag: UInt8 { 0 }
    func judge(jpeg: Data, query: String) async throws -> JudgeResult {
        try await Task.sleep(for: .milliseconds(ms))
        return JudgeResult(answer: .no, raw: "no", pyes: nil, promptTokens: 0, generatedTokens: 1, prefillMs: 0, decodeMs: 0)
    }
    func describe(jpeg: Data) async throws -> TextResult { throw CancellationError() }
    func synthesize(prompt: String) async throws -> TextResult { throw CancellationError() }
}

final class Tally: @unchecked Sendable {
    let lock = NSLock(); var ok = 0, cancelled = 0
    func add(_ r: Result<JobResult, Error>) {
        lock.withLock { if case .success = r { ok += 1 } else { cancelled += 1 } }
    }
}

@Suite struct WorkerTests {
    func job() -> VLMWorker.Work { .judge([CropInput(candidateID: 0, zone: 0, jpeg: Data())], query: "q") }

    @Test func dropPendingFailsQueuedJobsAndLetsTheRunningOneFinish() async throws {
        let w = VLMWorker(backend: SlowBackend(ms: 200), serviceModel: [:])
        w.start()
        let tally = Tally()
        for _ in 0..<10 { w.enqueue(job(), tag: "t") { tally.add($0) } }
        try await Task.sleep(for: .milliseconds(50))          // first job running
        w.dropPending()
        #expect(w.snapshot().waiting == 0)
        let t0 = Date()
        try await Task.sleep(for: .milliseconds(400))
        #expect(tally.ok == 1)
        #expect(tally.cancelled == 9)
        #expect(Date().timeIntervalSince(t0) < 1.0)
    }

    @Test func jobsAfterDropRunNormally() async throws {
        let w = VLMWorker(backend: SlowBackend(ms: 20), serviceModel: [:])
        w.start()
        w.dropPending()
        let r = try await w.submit(job(), tag: "t")
        #expect(r.judgments.count == 1)
        #expect(w.snapshot().waiting == 0)
    }
}
