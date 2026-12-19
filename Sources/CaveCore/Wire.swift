// Binary primitives and the 10-byte piggybacked device state.

import Foundation

public struct ByteWriter: Sendable {
    public private(set) var data = Data()
    public init() {}
    public mutating func u8(_ v: UInt8) { data.append(v) }
    public mutating func i8(_ v: Int8) { data.append(UInt8(bitPattern: v)) }
    public mutating func u16(_ v: UInt16) { withUnsafeBytes(of: v.bigEndian) { data.append(contentsOf: $0) } }
    public mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.bigEndian) { data.append(contentsOf: $0) } }
    /// length-prefixed (u32) blob
    public mutating func bytes(_ d: Data) { u32(UInt32(d.count)); data.append(d) }
    /// length-prefixed (u16) UTF-8 string
    public mutating func string(_ s: String) {
        let d = Data(s.utf8.prefix(Int(UInt16.max)))
        u16(UInt16(d.count)); data.append(d)
    }
    public mutating func raw(_ d: Data) { data.append(d) }
}

public struct ByteReader: Sendable {
    let data: Data
    var pos: Int
    public init(_ d: Data) { data = d; pos = d.startIndex }
    public enum Err: Error { case truncated }

    public var remaining: Int { data.endIndex - pos }

    mutating func take(_ n: Int) throws -> Data {
        guard n >= 0, pos + n <= data.endIndex else { throw Err.truncated }
        defer { pos += n }
        return data[pos ..< pos + n]
    }
    public mutating func u8() throws -> UInt8 { try take(1).first! }
    public mutating func i8() throws -> Int8 { Int8(bitPattern: try u8()) }
    public mutating func u16() throws -> UInt16 { try take(2).reduce(0) { $0 << 8 | UInt16($1) } }
    public mutating func u32() throws -> UInt32 { try take(4).reduce(0) { $0 << 8 | UInt32($1) } }
    public mutating func bytes() throws -> Data { Data(try take(Int(try u32()))) }
    public mutating func string() throws -> String {
        String(decoding: try take(Int(try u16())), as: UTF8.self)
    }
    public mutating func rest() throws -> Data { Data(try take(remaining)) }
}

/// Device state piggybacked on every reply; fixed 10 bytes.
///
/// | field          | bytes | meaning                                                    |
/// |----------------|-------|------------------------------------------------------------|
/// | queueWorkMs    | 2     | remaining queued work incl. the running job (ms, saturates)|
/// | thermal        | 1     | ProcessInfo.ThermalState raw value, 0 nominal … 3 critical |
/// | perCropMs      | 2     | per-crop service time of the most recent inference job     |
/// | senderClockMs  | 4     | sender's monotonic clock; ordering / debugging only        |
/// | modelID        | 1     | 0 = cannot run a VLM, otherwise the model tag (ModelRegistry) |
///
/// Receivers never use `senderClockMs` for timing: the observation time of a state is the
/// local receive time minus half the RTT estimate, so no clock synchronisation is needed.
public struct PiggybackState: Equatable, Sendable, Codable {
    public var queueWorkMs: UInt16
    public var thermal: UInt8
    public var perCropMs: UInt16
    public var senderClockMs: UInt32
    public var modelID: UInt8
    public static let byteCount = 10

    public init(queueWorkMs: UInt16, thermal: UInt8, perCropMs: UInt16, senderClockMs: UInt32, modelID: UInt8) {
        self.queueWorkMs = queueWorkMs; self.thermal = thermal; self.perCropMs = perCropMs
        self.senderClockMs = senderClockMs; self.modelID = modelID
    }

    /// Convenience constructor with saturation.
    public init(queueWorkMs q: Double, thermal: Int, perCropMs p: Double, clockMs: Double, modelID: UInt8) {
        self.init(queueWorkMs: UInt16(max(0, min(65535, q.rounded()))),
                  thermal: UInt8(max(0, min(3, thermal))),
                  perCropMs: UInt16(max(0, min(65535, p.rounded()))),
                  senderClockMs: UInt32(truncatingIfNeeded: Int64(clockMs.rounded())),
                  modelID: modelID)
    }

    public func encode(into w: inout ByteWriter) {
        w.u16(queueWorkMs); w.u8(thermal); w.u16(perCropMs); w.u32(senderClockMs); w.u8(modelID)
    }
    public static func decode(_ r: inout ByteReader) throws -> PiggybackState {
        PiggybackState(queueWorkMs: try r.u16(), thermal: try r.u8(), perCropMs: try r.u16(),
                       senderClockMs: try r.u32(), modelID: try r.u8())
    }
}
