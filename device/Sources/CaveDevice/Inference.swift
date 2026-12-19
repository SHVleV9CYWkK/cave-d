// Single-stream VLM inference.
//
// * One inference at a time per device. Swift actors are re-entrant at `await`, so calling
//   the model from an actor method would let a second job start while the first awaits the
//   GPU. Jobs therefore go through an AsyncStream drained by exactly one consumer loop, which
//   gives strict FIFO order; the queue's remaining work is book-kept for the piggybacked state.
// * Every crop is judged in a fresh context (no chat history); at most 3 tokens, greedy.
// * Crops are fed at exactly 224 × 448. NOTE: ChatSession resizes images to 512 × 512 by
//   default, which would distort the crops, so the processing size is always set explicitly.
// * The first output token's log-probabilities over yes/no words are captured for the
//   soft-observation ablation.
// * MLX errors (e.g. a failed Metal command buffer, "Invalid Resource") are caught with
//   mlx-swift's `withError` and thrown as Swift errors; without it mlx-swift calls fatalError.
//   The worker retries a failed job once and otherwise reports the failure (never a result).
//   Logged error text goes through `ErrorText.clean`: MLX messages carry the absolute path of
//   the C++ source file (a build-machine path), which must not reach the published logs.
// * No MLX buffer-cache clearing during a generation. mlx-swift-lm 3.32 (#620) calls
//   `Memory.clearCache()` on the first generated token, i.e. while the prefill and the next
//   decode step are still on the GPU. On the iPhone 13 mini (A15, iOS 27.2.1) releasing Metal
//   buffers while the GPU is busy fails command buffers with "Invalid Resource" (167 of 200
//   jobs in a G0 memory test). The iterator's public token counter therefore starts at 1, so the
//   next clear would fall on token 256, beyond every limit used here (≤ 40): the cache behaves
//   as with 3.31.4, bounded by `Memory.cacheLimit`.

import CaveCore
import CoreImage
import Foundation
import Metal
import MLX
import MLXLMCommon
import MLXVLM
import Tokenizers

public struct JudgeResult: Sendable {
    public var answer: Answer
    public var raw: String
    public var pyes: Double?            // P(yes) / (P(yes) + P(no)) of the first token
    public var promptTokens: Int
    public var generatedTokens: Int
    public var prefillMs: Double
    public var decodeMs: Double
}

public struct TextResult: Sendable {
    public var text: String
    public var promptTokens: Int
    public var generatedTokens: Int
    public var prefillMs: Double
    public var decodeMs: Double
}

/// Anything that can judge, describe and synthesise. `MLXBackend` is the real one; tests and
/// dry runs can substitute a timing-only backend.
public protocol VLMBackend: Sendable {
    var modelTag: UInt8 { get }
    func judge(jpeg: Data, query: String) async throws -> JudgeResult
    func describe(jpeg: Data) async throws -> TextResult
    func synthesize(prompt: String) async throws -> TextResult
}

// MARK: - MLX backend

/// Adapts swift-transformers' tokenizer to MLXLMCommon (local folders only; no downloader).
struct TransformersTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        TokenizerBridge(try await AutoTokenizer.from(modelFolder: directory))
    }
}

struct TokenizerBridge: MLXLMCommon.Tokenizer {
    let upstream: any Tokenizers.Tokenizer
    init(_ u: any Tokenizers.Tokenizer) { upstream = u }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { upstream.encode(text: text, addSpecialTokens: addSpecialTokens) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens) }
    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }
    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

/// Captures log-probabilities of selected token ids at the first generation step.
final class FirstTokenCapture: @unchecked Sendable {
    let yes: [Int], no: [Int]
    var pyes: Double?
    var seen = false
    init(yes: [Int], no: [Int]) { self.yes = yes; self.no = no }
}

struct CaptureProcessor: LogitProcessor {
    let box: FirstTokenCapture
    mutating func prompt(_ prompt: MLXArray) {}
    func process(logits: MLXArray) -> MLXArray {
        if !box.seen {
            box.seen = true
            let lp = logits - logSumExp(logits, axis: -1, keepDims: true)
            let flat = lp.reshaped(-1).asType(.float32)
            func mass(_ ids: [Int]) -> Double {
                ids.reduce(0.0) { $0 + exp(Double(flat[$1].item(Float.self))) }
            }
            let y = mass(box.yes), n = mass(box.no)
            if y + n > 0 { box.pyes = y / (y + n) }
        }
        return logits
    }
    mutating func didSample(token: MLXArray) {}
}

public final class MLXBackend: VLMBackend, @unchecked Sendable {
    public let modelTag: UInt8
    public let container: ModelContainer
    public let modelDir: URL
    let yesIDs: [Int], noIDs: [Int]
    let eos: Set<Int>
    public static let cropSize = CGSize(width: 224, height: 448)

    /// Loads weights and tokenizer from a local directory (no network access). The tag must be
    /// registered and the folder must be that model's (ModelRegistry), so that judgments and logs
    /// can never be attributed to the wrong model.
    public static func load(modelDir: URL, modelTag: UInt8, cacheLimitBytes: Int = 256 << 20,
                            memoryLimitBytes: Int? = nil) async throws -> MLXBackend {
        guard let spec = ModelRegistry.spec(modelTag) else {
            throw CaveError.format("model tag \(modelTag) is not registered (ModelRegistry)")
        }
        guard modelDir.standardizedFileURL.lastPathComponent == spec.dir else {
            throw CaveError.format("model tag \(modelTag) is \(spec.name), expected folder \(spec.dir), got \(modelDir.lastPathComponent)")
        }
        Memory.cacheLimit = cacheLimitBytes
        if let m = memoryLimitBytes { Memory.memoryLimit = m }
        let container = try await withError {
            try await VLMModelFactory.shared.loadContainer(from: modelDir, using: TransformersTokenizerLoader())
        }
        let (yes, no, eos) = await container.perform { (ctx: ModelContext) -> ([Int], [Int], Set<Int>) in
            func firstIDs(_ words: [String]) -> [Int] {
                Array(Set(words.compactMap { ctx.tokenizer.encode(text: $0, addSpecialTokens: false).first }))
            }
            var e = ctx.configuration.eosTokenIds
            if let id = ctx.tokenizer.eosTokenId { e.insert(id) }
            for t in ctx.configuration.extraEOSTokens { if let id = ctx.tokenizer.convertTokenToId(t) { e.insert(id) } }
            return (firstIDs(Prompt.yesWords), firstIDs(Prompt.noWords), e)
        }
        return MLXBackend(modelTag: modelTag, container: container, modelDir: modelDir, yes: yes, no: no, eos: eos)
    }

    init(modelTag: UInt8, container: ModelContainer, modelDir: URL, yes: [Int], no: [Int], eos: Set<Int>) {
        self.modelTag = modelTag; self.container = container; self.modelDir = modelDir
        yesIDs = yes; noIDs = no; self.eos = eos
    }

    struct Gen: Sendable { var text: String; var prompt: Int; var gen: Int; var prefill: Double; var decode: Double; var pyes: Double? }

    private func generate(_ chat: [Chat.Message], maxTokens: Int, capture: Bool) async throws -> Gen {
        let input = UserInput(chat: chat, processing: .init(resize: Self.cropSize))
        let yes = yesIDs, no = noIDs, eos = eos
        return try await withError { try await container.perform(nonSendable: input) { ctx, input in
            let lm = try await ctx.processor.prepare(input: input)
            let box = FirstTokenCapture(yes: yes, no: no)
            let t0 = ContinuousClock.now
            // Prompts are < 200 tokens, so the prefill is a single chunk under any chunking mode.
            var it = try TokenIterator(input: lm, model: ctx.model, cache: nil,
                                       processor: capture ? CaptureProcessor(box: box) : nil,
                                       sampler: ArgMaxSampler(), prefill: .init(stepSize: 512),
                                       maxTokens: maxTokens + 1)
            it.tokenCount = 1                       // skip the first-token cache clear (see header)
            let t1 = ContinuousClock.now
            var tokens: [Int] = []
            while let tok = it.next() {
                if eos.contains(tok) { break }
                tokens.append(tok)
            }
            let t2 = ContinuousClock.now
            let text = ctx.tokenizer.decode(tokenIds: tokens, skipSpecialTokens: true)
            return Gen(text: text, prompt: lm.text.tokens.size, gen: tokens.count,
                       prefill: (t1 - t0).milliseconds, decode: (t2 - t1).milliseconds, pyes: box.pyes)
        } }
    }

    public func judge(jpeg: Data, query: String) async throws -> JudgeResult {
        guard let img = CIImage(data: jpeg) else { throw CaveError.format("undecodable crop") }
        let g = try await generate([.system(Prompt.system), .user(Prompt.user(query), images: [.ciImage(img)])],
                                   maxTokens: Prompt.judgeMaxTokens, capture: true)
        return JudgeResult(answer: Prompt.parse(g.text), raw: g.text, pyes: g.pyes, promptTokens: g.prompt,
                           generatedTokens: g.gen, prefillMs: g.prefill, decodeMs: g.decode)
    }

    public func describe(jpeg: Data) async throws -> TextResult {
        guard let img = CIImage(data: jpeg) else { throw CaveError.format("undecodable crop") }
        let g = try await generate([.user(Prompt.describe, images: [.ciImage(img)])],
                                   maxTokens: Prompt.describeMaxTokens, capture: false)
        return TextResult(text: g.text, promptTokens: g.prompt, generatedTokens: g.gen, prefillMs: g.prefill, decodeMs: g.decode)
    }

    public func synthesize(prompt: String) async throws -> TextResult {
        let g = try await generate([.system(Prompt.synthSystem), .user(prompt)], maxTokens: Prompt.synthMaxTokens, capture: false)
        return TextResult(text: g.text, promptTokens: g.prompt, generatedTokens: g.gen, prefillMs: g.prefill, decodeMs: g.decode)
    }
}

/// MLX / Metal memory figures for logs (MB).
public enum MLXMemory {
    public static var report: [String: Int] {
        var r = ["mlx_active_mb": Memory.activeMemory >> 20, "mlx_cache_mb": Memory.cacheMemory >> 20,
                 "mlx_peak_mb": Memory.peakMemory >> 20, "mlx_cache_limit_mb": Memory.cacheLimit >> 20,
                 "mlx_memory_limit_mb": Memory.memoryLimit >> 20]
        if let d = MTLCreateSystemDefaultDevice() { r["metal_recommended_working_set_mb"] = Int(d.recommendedMaxWorkingSetSize >> 20) }
        return r
    }
}

/// Error text that is safe to log. MLX messages end with the absolute path of the C++ source
/// file that raised them (e.g. "… at /<build dir>/…/mlx/c/array.cpp:352"); every absolute path
/// is reduced to its last component.
public enum ErrorText {
    public static func clean(_ error: Error) -> String { clean("\(error)") }

    public static func clean(_ s: String) -> String {
        guard let re = try? NSRegularExpression(pattern: #"(?<![\w.~])(?:/[^/\s"'()]+)+/([^/\s"'()]+)"#) else { return s }
        return re.stringByReplacingMatches(in: s, range: NSRange(s.startIndex..., in: s), withTemplate: "$1")
    }
}

// MARK: - serial worker

public struct CropInput: Sendable {
    public let candidateID: UInt16
    public let zone: Int8
    public let jpeg: Data
    public init(candidateID: UInt16, zone: Int8, jpeg: Data) { self.candidateID = candidateID; self.zone = zone; self.jpeg = jpeg }
}

public struct JobResult: Sendable {
    public var judgments: [CandidateJudgment] = []
    public var details: [JudgeResult] = []
    public var texts: [TextResult] = []
    public var serviceMs: Double = 0
    public var waitMs: Double = 0
}

/// FIFO inference worker. `enqueue` is synchronous, so jobs enter the queue in exactly the
/// order requests arrive (the mesh delivers them on one serial queue); a single consumer task
/// executes them one at a time. The worker also owns this device's service-time model, used
/// to size its own jobs for the piggybacked queue length.
public final class VLMWorker: @unchecked Sendable {
    public enum Work: Sendable {
        case judge([CropInput], query: String)
        case describe([CropInput])
        case synth(prompt: String)
        public var count: Int {
            switch self { case .judge(let c, _), .describe(let c): return c.count; case .synth: return 1 }
        }
        public var kind: JobKind {
            switch self { case .judge: return .judge; case .describe: return .describe; case .synth: return .synth }
        }
    }
    struct Job: Sendable {
        let work: Work
        let predictedMs: Double
        let tag: String
        let enqueuedAt: Double
        let generation: Int
        let done: @Sendable (Result<JobResult, Error>) -> Void
    }

    public let backend: any VLMBackend
    private let jobs: AsyncStream<Job>
    private let inbox: AsyncStream<Job>.Continuation
    private let lock = NSLock()
    private var pendingMs = 0.0
    private var pendingJobs = 0
    private var running: (start: Double, predictedMs: Double)?
    private var _lastPerCropMs = 0.0
    private var model: [JobKind: [RLS2]]
    private var started = false
    private var generation = 0

    /// - Parameter serviceModel: initial (a, c) per kind and thermal level, from cost_init.json
    public init(backend: any VLMBackend, serviceModel: [JobKind: [RLS2]]) {
        self.backend = backend
        model = serviceModel
        (jobs, inbox) = AsyncStream.makeStream(of: Job.self, bufferingPolicy: .unbounded)
    }

    /// Starts the single consumer loop (idempotent). The loop runs on `DrainingExecutor`, so
    /// objects autoreleased during inference are freed after every step (see there).
    public func start() {
        let go: Bool = lock.withLock { defer { started = true }; return !started }
        guard go else { return }
        let stream = jobs
        Task.detached(executorPreference: DrainingExecutor.shared) { [weak self] in
            for await job in stream { await self?.run(job) }
        }
    }

    /// Predicted service time of an n-item job at the current thermal level.
    public func predict(_ kind: JobKind, n: Int) -> Double {
        lock.withLock {
            guard let lv = model[kind], !lv.isEmpty else { return 1000 }
            let t = min(ProcessInfo.processInfo.thermalState.rawValue, lv.count - 1)
            return max(1, lv[t].predict(Double(n)))
        }
    }

    /// (remaining queued work incl. the running job in ms, per-crop time of the last job, jobs waiting)
    public func snapshot() -> (remainingMs: Double, lastPerCropMs: Double, waiting: Int) {
        lock.withLock {
            var r = pendingMs
            if let run = running { r += max(0, run.predictedMs - (Clock.ms() - run.start)) }
            return (r, _lastPerCropMs, pendingJobs)
        }
    }

    public var lastPerCropMs: Double { lock.withLock { _lastPerCropMs } }

    /// Enqueues synchronously; `done` is called from the worker task.
    public func enqueue(_ w: Work, predictedMs: Double? = nil, tag: String,
                        done: @escaping @Sendable (Result<JobResult, Error>) -> Void) {
        let pred = predictedMs ?? predict(w.kind, n: w.count)
        let gen: Int = lock.withLock { pendingMs += pred; pendingJobs += 1; return generation }
        inbox.yield(Job(work: w, predictedMs: pred, tag: tag, enqueuedAt: Clock.ms(), generation: gen, done: done))
    }

    /// Drops every job that has not started yet (each fails with CancellationError, unlogged);
    /// the running job finishes. Called when a session stops: work queued for it would only
    /// heat the device afterwards (E6 2026-12-18, deviations.md).
    public func dropPending() {
        lock.withLock { generation += 1; pendingMs = 0; pendingJobs = 0 }
    }

    public func submit(_ w: Work, predictedMs: Double? = nil, tag: String) async throws -> JobResult {
        try await withCheckedThrowingContinuation { cont in
            enqueue(w, predictedMs: predictedMs, tag: tag) { cont.resume(with: $0) }
        }
    }

    private func run(_ job: Job) async {
        let start = Clock.ms()
        let dropped: Bool = lock.withLock {
            if job.generation != generation { return true }   // already taken off the books
            pendingMs = max(0, pendingMs - job.predictedMs); pendingJobs -= 1
            running = (start, job.predictedMs)
            return false
        }
        if dropped { job.done(.failure(CancellationError())); return }
        let sp = Telemetry.shared.begin("infer", job.tag)
        var res = JobResult()
        res.waitMs = start - job.enqueuedAt
        var attempt = 0
        while true {
        attempt += 1
        res.judgments = []; res.details = []; res.texts = []
        do {
            switch job.work {
            case .judge(let crops, let q):
                for c in crops {
                    let r = try await backend.judge(jpeg: c.jpeg, query: q)
                    res.judgments.append(CandidateJudgment(candidateID: c.candidateID, zone: c.zone, answer: r.answer))
                    res.details.append(r)
                    Telemetry.shared.event("judgment", ["cand": Int(c.candidateID), "zone": Int(c.zone), "raw": r.raw,
                                                        "answer": Int(r.answer.rawValue), "pyes": r.pyes ?? -1,
                                                        "tok_in": r.promptTokens, "tok_out": r.generatedTokens,
                                                        "prefill_ms": r.prefillMs, "decode_ms": r.decodeMs, "tag": job.tag])
                }
            case .describe(let crops):
                for c in crops { res.texts.append(try await backend.describe(jpeg: c.jpeg)) }
            case .synth(let p):
                res.texts.append(try await backend.synthesize(prompt: p))
            }
            res.serviceMs = Clock.ms() - start
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            lock.withLock {
                running = nil
                if job.work.kind != .synth, job.work.count > 0 { _lastPerCropMs = res.serviceMs / Double(job.work.count) }
                if job.tag != "warmup" { model[job.work.kind]?[safe: min(thermal, 3)]?.update(j: Double(job.work.count), s: res.serviceMs) }
            }
            Telemetry.shared.end(sp, ["n": job.work.count, "kind": job.work.kind.rawValue, "service_ms": res.serviceMs,
                                      "wait_ms": res.waitMs, "pred_ms": job.predictedMs, "thermal": thermal,
                                      "mlx_active_mb": Memory.activeMemory >> 20, "mlx_cache_mb": Memory.cacheMemory >> 20,
                                      "mlx_peak_mb": Memory.peakMemory >> 20, "attempts": attempt])
            job.done(.success(res))
            return
        } catch {
            Telemetry.shared.event("infer_error", ["tag": job.tag, "attempt": attempt, "error": ErrorText.clean(error),
                                                   "elapsed_ms": Clock.ms() - start])
            if attempt < 2 { continue }                       // one retry
            lock.withLock { running = nil }
            Telemetry.shared.end(sp, ["error": ErrorText.clean(error), "attempts": attempt])
            job.done(.failure(error))
            return
        }
        }
    }
}

/// Task executor for the inference loop: a serial dispatch queue that drains its autorelease
/// pool after every work item. The tokenizer (swift-transformers) autoreleases regex match
/// objects on every encode (~80 matches, ~200 KB per judgment). On the shared cooperative pool
/// they were freed only when a thread went idle, so a device with a backlog never freed them:
/// memory grew by hundreds of MB per overloaded session and the iPhone 13 mini was terminated
/// (E6 2026-12-18, deviations.md). Nonisolated async code (the model container's lock, the
/// processor, the token loop) follows the task's executor preference, so it all runs here.
final class DrainingExecutor: TaskExecutor, @unchecked Sendable {
    static let shared = DrainingExecutor()
    private let queue = DispatchQueue(label: "cave.inference", qos: .default, autoreleaseFrequency: .workItem)

    func enqueue(_ job: consuming ExecutorJob) {
        let j = UnownedJob(job)
        let me = asUnownedTaskExecutor()
        queue.async { j.runSynchronously(on: me) }
    }
}

extension Array {
    subscript(safe i: Int) -> Element? {
        get { indices.contains(i) ? self[i] : nil }
        set { if let v = newValue, indices.contains(i) { self[i] = v } }
    }
}
