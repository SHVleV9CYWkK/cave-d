// Deadline race used by the device asker (device/Sources/CaveDevice/AgentNode.swift).
//
// The work is never cancelled (as in the simulator): a job that misses the deadline still
// occupies its queue. The caller, however, must get `nil` as soon as the wait is over.
// A task group cannot do this: `withTaskGroup` awaits every child before it returns, so a
// non-cancellable inference job held the caller until the job finished (E6, 2026-12-17:
// commits minutes after T_max under load). Here the work runs in an unstructured task and
// the first of work or timer resumes the caller.

import Foundation

/// The result of `op` if it finishes within `waitMs` milliseconds, otherwise `nil` when the
/// wait is over. `op` is not cancelled; a thrown error gives `nil`.
public func raceWithin<T: Sendable>(waitMs: Double, _ op: @escaping @Sendable () async throws -> T) async -> T? {
    let gate = RaceGate<T>()
    return await withCheckedContinuation { (c: CheckedContinuation<T?, Never>) in
        gate.arm(c)
        Task { let r = try? await op(); gate.finish(r) }
        Task {
            if waitMs > 0 { try? await Task.sleep(for: .milliseconds(waitMs)) }
            gate.finish(nil)
        }
    }
}

/// Resumes the continuation exactly once.
final class RaceGate<T: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var cont: CheckedContinuation<T?, Never>?

    func arm(_ c: CheckedContinuation<T?, Never>) { lock.withLock { cont = c } }

    func finish(_ value: T?) {
        let c: CheckedContinuation<T?, Never>? = lock.withLock { let c = cont; cont = nil; return c }
        c?.resume(returning: value)
    }
}
