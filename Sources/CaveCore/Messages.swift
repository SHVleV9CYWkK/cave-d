// Message frames.
//
// Frame:  4-byte big-endian length L | 1-byte type | payload (L − 1 bytes)
//
// Requests never carry query text, only the key into the query table every device loads at
// session start. Replies to P and T use compact binary encodings so that the byte counts in
// the logs are the real wire sizes. `WireSize` computes the same sizes analytically; the byte
// cost model and the simulator use it, so measured and modelled byte counts agree exactly.

import Foundation

public enum MsgType: UInt8, Sendable, CaseIterable {
    case hello = 0
    case probeReq = 1, probeResp = 2
    case thinkReq = 3, thinkResp = 4
    case showReq = 5, showResp = 6
    case textReq = 7, textResp = 8
    case control = 9, log = 10
    case ping = 11, pong = 12

    public static func request(for m: Mode) -> MsgType? {
        switch m {
        case .probe: return .probeReq
        case .think: return .thinkReq
        case .show: return .showReq
        case .text: return .textReq
        case .synth: return nil
        }
    }
}

public enum Frame {
    public static let headerBytes = 5

    public static func encode(_ t: MsgType, _ payload: Data) -> Data {
        var w = ByteWriter()
        w.u32(UInt32(payload.count + 1)); w.u8(t.rawValue); w.raw(payload)
        return w.data
    }

    /// Extracts complete frames from `buffer` (consumed in place).
    public static func drain(_ buffer: inout Data) -> [(MsgType?, Data)] {
        var out: [(MsgType?, Data)] = []
        while buffer.count >= headerBytes {
            let s = buffer.startIndex
            let len = Int(buffer[s]) << 24 | Int(buffer[s + 1]) << 16 | Int(buffer[s + 2]) << 8 | Int(buffer[s + 3])
            guard len >= 1, buffer.count >= 4 + len else { break }
            let type = MsgType(rawValue: buffer[s + 4])
            let payload = buffer.subdata(in: (s + 5) ..< (s + 4 + len))
            buffer = buffer.subdata(in: (s + 4 + len) ..< buffer.endIndex)
            out.append((type, payload))
        }
        return out
    }
}

/// P / T / S / C request (payload 14 bytes).
public struct AskRequest: Equatable, Sendable {
    public var reqID: UInt32
    public var queryKey: QueryKey
    public var camera: CameraID
    public var frame: UInt32
    public var n: UInt8               // m for T and C, k for S, 0 for P
    public init(reqID: UInt32, queryKey: QueryKey, camera: CameraID, frame: UInt32, n: UInt8) {
        self.reqID = reqID; self.queryKey = queryKey; self.camera = camera; self.frame = frame; self.n = n
    }
    public static let payloadBytes = 14

    public func encode() -> Data {
        var w = ByteWriter()
        w.u32(reqID); w.u32(queryKey); w.u8(camera); w.u32(frame); w.u8(n)
        return w.data
    }
    public static func decode(_ d: Data) throws -> AskRequest {
        var r = ByteReader(d)
        return AskRequest(reqID: try r.u32(), queryKey: try r.u32(), camera: try r.u8(),
                          frame: try r.u32(), n: try r.u8())
    }
}

/// Header shared by every reply (payload 18 bytes): request id, responder-side processing
/// time (queueing + service, µs, measured on the responder's monotonic clock) and the
/// piggybacked state.
public struct ReplyHeader: Equatable, Sendable {
    public var reqID: UInt32
    public var procUs: UInt32
    public var state: PiggybackState
    public init(reqID: UInt32, procUs: UInt32, state: PiggybackState) {
        self.reqID = reqID; self.procUs = procUs; self.state = state
    }
    public static let payloadBytes = 8 + PiggybackState.byteCount

    public func encode(into w: inout ByteWriter) { w.u32(reqID); w.u32(procUs); state.encode(into: &w) }
    public static func decode(_ r: inout ByteReader) throws -> ReplyHeader {
        ReplyHeader(reqID: try r.u32(), procUs: try r.u32(), state: try PiggybackState.decode(&r))
    }
    public static func peekReqID(_ d: Data) -> UInt32? {
        var r = ByteReader(d); return try? r.u32()
    }
}

public struct ProbeReply: Equatable, Sendable {
    public var header: ReplyHeader
    public var maxScore: [UInt8]       // per zone, quantised relevance (ScoreQuantizer)
    public var count: [UInt8]          // per zone, number of local candidates
    public init(header: ReplyHeader, maxScore: [UInt8], count: [UInt8]) {
        self.header = header; self.maxScore = maxScore; self.count = count
    }
    public func encode() -> Data {
        var w = ByteWriter(); header.encode(into: &w)
        w.u8(UInt8(maxScore.count))
        for s in maxScore { w.u8(s) }
        for c in count { w.u8(c) }
        return w.data
    }
    public static func decode(_ d: Data) throws -> ProbeReply {
        var r = ByteReader(d)
        let h = try ReplyHeader.decode(&r)
        let k = Int(try r.u8())
        let s = try (0..<k).map { _ in try r.u8() }
        let c = try (0..<k).map { _ in try r.u8() }
        return ProbeReply(header: h, maxScore: s, count: c)
    }
}

/// T reply: the responder's per-candidate judgments, plus the pure service time of the job
/// (µs). `serviceUs` lets the asker update its service-time model without confounding it
/// with queueing.
public struct ThinkReply: Equatable, Sendable {
    public var header: ReplyHeader
    public var serviceUs: UInt32
    public var judgments: [CandidateJudgment]
    public init(header: ReplyHeader, serviceUs: UInt32, judgments: [CandidateJudgment]) {
        self.header = header; self.serviceUs = serviceUs; self.judgments = judgments
    }
    public func encode() -> Data {
        var w = ByteWriter(); header.encode(into: &w)
        w.u32(serviceUs); w.u8(UInt8(judgments.count))
        for j in judgments { w.u16(j.candidateID); w.i8(j.zone); w.u8(j.answer.rawValue) }
        return w.data
    }
    public static func decode(_ d: Data) throws -> ThinkReply {
        var r = ByteReader(d)
        let h = try ReplyHeader.decode(&r)
        let s = try r.u32()
        let n = Int(try r.u8())
        let js = try (0..<n).map { _ in
            CandidateJudgment(candidateID: try r.u16(), zone: try r.i8(),
                              answer: Answer(rawValue: try r.u8()) ?? .unsure)
        }
        return ThinkReply(header: h, serviceUs: s, judgments: js)
    }
}

public struct ShownCrop: Equatable, Sendable {
    public var candidateID: UInt16
    public var zone: Int8
    public var jpeg: Data
    public init(candidateID: UInt16, zone: Int8, jpeg: Data) {
        self.candidateID = candidateID; self.zone = zone; self.jpeg = jpeg
    }
}

/// S reply: the top-k crops themselves.
public struct ShowReply: Equatable, Sendable {
    public var header: ReplyHeader
    public var crops: [ShownCrop]
    public init(header: ReplyHeader, crops: [ShownCrop]) { self.header = header; self.crops = crops }
    public func encode() -> Data {
        var w = ByteWriter(); header.encode(into: &w)
        w.u8(UInt8(crops.count))
        for c in crops { w.u16(c.candidateID); w.i8(c.zone); w.bytes(c.jpeg) }
        return w.data
    }
    public static func decode(_ d: Data) throws -> ShowReply {
        var r = ByteReader(d)
        let h = try ReplyHeader.decode(&r)
        let n = Int(try r.u8())
        let cs = try (0..<n).map { _ in ShownCrop(candidateID: try r.u16(), zone: try r.i8(), jpeg: try r.bytes()) }
        return ShowReply(header: h, crops: cs)
    }
}

public struct CandidateDescription: Equatable, Sendable {
    public var candidateID: UInt16
    public var zone: Int8
    public var text: String
    public init(candidateID: UInt16, zone: Int8, text: String) {
        self.candidateID = candidateID; self.zone = zone; self.text = text
    }
}

/// C reply (text baseline): one free-text description per candidate.
public struct TextReply: Equatable, Sendable {
    public var header: ReplyHeader
    public var serviceUs: UInt32
    public var descriptions: [CandidateDescription]
    public init(header: ReplyHeader, serviceUs: UInt32, descriptions: [CandidateDescription]) {
        self.header = header; self.serviceUs = serviceUs; self.descriptions = descriptions
    }
    public func encode() -> Data {
        var w = ByteWriter(); header.encode(into: &w)
        w.u32(serviceUs); w.u8(UInt8(descriptions.count))
        for c in descriptions { w.u16(c.candidateID); w.i8(c.zone); w.string(c.text) }
        return w.data
    }
    public static func decode(_ d: Data) throws -> TextReply {
        var r = ByteReader(d)
        let h = try ReplyHeader.decode(&r)
        let s = try r.u32()
        let n = Int(try r.u8())
        let ds = try (0..<n).map { _ in
            CandidateDescription(candidateID: try r.u16(), zone: try r.i8(), text: try r.string())
        }
        return TextReply(header: h, serviceUs: s, descriptions: ds)
    }
}

/// First message on every connection.
public struct Hello: Equatable, Sendable {
    public enum Role: UInt8, Sendable { case device = 0, controller = 1 }
    public var deviceID: DeviceID
    public var role: Role
    public var modelID: UInt8
    public var cameras: [CameraID]
    public var build: String            // git commit of the binary, for traceability
    public init(deviceID: DeviceID, role: Role, modelID: UInt8, cameras: [CameraID], build: String) {
        self.deviceID = deviceID; self.role = role; self.modelID = modelID; self.cameras = cameras; self.build = build
    }
    public func encode() -> Data {
        var w = ByteWriter()
        w.u8(deviceID); w.u8(role.rawValue); w.u8(modelID); w.u8(UInt8(cameras.count))
        for c in cameras { w.u8(c) }
        w.string(build)
        return w.data
    }
    public static func decode(_ d: Data) throws -> Hello {
        var r = ByteReader(d)
        let id = try r.u8(), role = Role(rawValue: try r.u8()) ?? .device, model = try r.u8()
        let n = Int(try r.u8())
        let cams = try (0..<n).map { _ in try r.u8() }
        let build = (try? r.string()) ?? ""
        return Hello(deviceID: id, role: role, modelID: model, cameras: cams, build: build)
    }
}

/// Ping / pong used for the per-pair RTT baseline before every session.
public struct Ping: Equatable, Sendable {
    public var nonce: UInt32
    public init(nonce: UInt32) { self.nonce = nonce }
    public func encode() -> Data { var w = ByteWriter(); w.u32(nonce); return w.data }
    public static func decode(_ d: Data) throws -> Ping { var r = ByteReader(d); return Ping(nonce: try r.u32()) }
}

public struct Pong: Equatable, Sendable {
    public var nonce: UInt32
    public var state: PiggybackState
    public init(nonce: UInt32, state: PiggybackState) { self.nonce = nonce; self.state = state }
    public func encode() -> Data { var w = ByteWriter(); w.u32(nonce); state.encode(into: &w); return w.data }
    public static func decode(_ d: Data) throws -> Pong {
        var r = ByteReader(d); return Pong(nonce: try r.u32(), state: try PiggybackState.decode(&r))
    }
}

/// Log upload chunk (device → controller).
public struct LogChunk: Equatable, Sendable {
    public var session: String
    public var file: String
    public var index: UInt32
    public var isLast: Bool
    public var data: Data
    public init(session: String, file: String, index: UInt32, isLast: Bool, data: Data) {
        self.session = session; self.file = file; self.index = index; self.isLast = isLast; self.data = data
    }
    public func encode() -> Data {
        var w = ByteWriter()
        w.string(session); w.string(file); w.u32(index); w.u8(isLast ? 1 : 0); w.bytes(data)
        return w.data
    }
    public static func decode(_ d: Data) throws -> LogChunk {
        var r = ByteReader(d)
        return LogChunk(session: try r.string(), file: try r.string(), index: try r.u32(),
                        isLast: try r.u8() != 0, data: try r.bytes())
    }
}

/// Wire sizes in bytes, including the 5-byte frame header.
public enum WireSize {
    public static let request = Frame.headerBytes + AskRequest.payloadBytes
    static let replyBase = Frame.headerBytes + ReplyHeader.payloadBytes

    public static func probeReply(zones K: Int) -> Int { replyBase + 1 + 2 * K }
    public static func thinkReply(n: Int) -> Int { replyBase + 4 + 1 + 4 * n }
    public static func showReply(cropBytes: [Int]) -> Int { replyBase + 1 + cropBytes.reduce(0) { $0 + 7 + $1 } }
    public static func showReply(n: Int, meanCropBytes: Double) -> Double { Double(replyBase + 1) + Double(n) * (7 + meanCropBytes) }
    public static func textReply(n: Int, meanTextBytes: Double) -> Double { Double(replyBase + 4 + 1) + Double(n) * (5 + meanTextBytes) }

    /// Expected request + reply bytes of one ask (zero for local asks).
    public static func ask(_ mode: Mode, n: Int, zones K: Int, meanCropBytes: Double, meanTextBytes: Double = 120) -> Double {
        switch mode {
        case .probe: return Double(request + probeReply(zones: K))
        case .think: return Double(request + thinkReply(n: n))
        case .show:  return Double(request) + showReply(n: n, meanCropBytes: meanCropBytes)
        case .text:  return Double(request) + textReply(n: n, meanTextBytes: meanTextBytes)
        case .synth: return 0
        }
    }
}
