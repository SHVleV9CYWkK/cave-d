@testable import CaveCore
import Foundation
import Testing

// raceWithin must return at the deadline even though the work is not cancellable
// (E6 2026-12-17: a task-group race waited for the inference job; commits came minutes late).
@Suite struct DeadlineRaceTests {
    struct Boom: Error {}

    /// Work that ignores cancellation, like an MLX inference job.
    static func stubborn(_ ms: Int) async -> Int {
        let end = ContinuousClock.now + .milliseconds(ms)
        while ContinuousClock.now < end { try? await Task.sleep(for: .milliseconds(10)) }
        return 7
    }

    @Test func returnsAtDeadlineWhileWorkContinues() async {
        let t0 = ContinuousClock.now
        let r = await raceWithin(waitMs: 100) { await Self.stubborn(1500) }
        let waited = ContinuousClock.now - t0
        #expect(r == nil)
        #expect(waited < .milliseconds(600))
    }

    @Test func returnsResultBeforeDeadline() async {
        let r = await raceWithin(waitMs: 2000) { await Self.stubborn(50) }
        #expect(r == 7)
    }

    @Test func errorGivesNilWithoutWaiting() async {
        let t0 = ContinuousClock.now
        let r: Int? = await raceWithin(waitMs: 2000) { throw Boom() }
        #expect(r == nil)
        #expect(ContinuousClock.now - t0 < .milliseconds(1000))
    }

    @Test func pastDeadlineGivesNil() async {
        let r = await raceWithin(waitMs: -5) { await Self.stubborn(500) }
        #expect(r == nil)
    }
}
