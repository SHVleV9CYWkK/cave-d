// Responder side of a device. Runs on the mesh's serial queue: requests are
// handled in arrival order, inference jobs enter the local FIFO in that order, and replies are
// sent when the job finishes. Every reply carries the 10-byte piggybacked state.

import CaveCore
import CaveNet
import Foundation

public final class Responder: @unchecked Sendable {
    let me: DeviceID
    let modelTag: UInt8
    let store: PackStore
    let worker: VLMWorker?
    let mesh: Mesh

    init(me: DeviceID, modelTag: UInt8, store: PackStore, worker: VLMWorker?, mesh: Mesh) {
        self.me = me; self.modelTag = modelTag; self.store = store; self.worker = worker; self.mesh = mesh
    }

    var zones: Int { store.meta.zones }

    public func state() -> PiggybackState {
        let s = worker?.snapshot() ?? (remainingMs: 0, lastPerCropMs: 0, waiting: 0)
        return PiggybackState(queueWorkMs: s.remainingMs, thermal: ProcessInfo.processInfo.thermalState.rawValue,
                              perCropMs: s.lastPerCropMs, clockMs: Clock.ms(), modelID: worker == nil ? 0 : modelTag)
    }

    func header(_ id: UInt32, _ t0: Double) -> ReplyHeader {
        ReplyHeader(reqID: id, procUs: UInt32(max(0, min(Double(UInt32.max), (Clock.ms() - t0) * 1000))), state: state())
    }

    func topCrops(_ r: AskRequest) -> [CropInput] {
        store.ranked(frame: Int(r.frame), camera: r.camera, queryKey: r.queryKey).prefix(Int(r.n)).compactMap { c in
            guard let d = try? store.crop(c.cand) else { return nil }
            return CropInput(candidateID: c.cand.cand, zone: c.cand.zone, jpeg: d)
        }
    }

    func log(_ kind: String, _ from: DeviceID, _ r: AskRequest, _ t0: Double, _ extra: [String: Any] = [:]) {
        var f: [String: Any] = ["kind": kind, "from": Int(from), "req": Int(r.reqID), "qk": Int(r.queryKey),
                                "cam": Int(r.camera), "frame": Int(r.frame), "n": Int(r.n), "proc_ms": Clock.ms() - t0]
        for (k, v) in extra { f[k] = v }
        Telemetry.shared.event("serve", f)
    }

    /// Entry point, called on the mesh queue.
    public func handle(_ from: DeviceID, _ t: MsgType, _ d: Data) {
        let t0 = Clock.ms()
        if t == .ping, let p = try? Ping.decode(d) {
            mesh.send(to: from, .pong, Pong(nonce: p.nonce, state: state()).encode())
            return
        }
        guard let r = try? AskRequest.decode(d) else {
            Telemetry.shared.event("error", ["where": "responder", "msg": "undecodable \(t)"])
            return
        }
        switch t {
        case .probeReq:
            let p = store.probe(frame: Int(r.frame), camera: r.camera, queryKey: r.queryKey, zones: zones)
            let reply = ProbeReply(header: header(r.reqID, t0), maxScore: p.maxScore, count: p.count).encode()
            mesh.send(to: from, .probeResp, reply)
            log("P", from, r, t0, ["bytes": Frame.headerBytes + reply.count])

        case .showReq:
            let crops = topCrops(r).map { ShownCrop(candidateID: $0.candidateID, zone: $0.zone, jpeg: $0.jpeg) }
            let reply = ShowReply(header: header(r.reqID, t0), crops: crops).encode()
            mesh.send(to: from, .showResp, reply)
            log("S", from, r, t0, ["bytes": Frame.headerBytes + reply.count])

        case .thinkReq, .textReq:
            let crops = topCrops(r)
            guard let worker else {
                // a device without a model answers T / C with an empty result
                let reply = t == .thinkReq
                    ? ThinkReply(header: header(r.reqID, t0), serviceUs: 0, judgments: []).encode()
                    : TextReply(header: header(r.reqID, t0), serviceUs: 0, descriptions: []).encode()
                mesh.send(to: from, t == .thinkReq ? .thinkResp : .textResp, reply)
                log(t == .thinkReq ? "T" : "C", from, r, t0, ["no_model": true])
                return
            }
            let queueAtArrival = worker.snapshot().remainingMs
            let query = store.text(r.queryKey)
            let work: VLMWorker.Work = t == .thinkReq ? .judge(crops, query: query) : .describe(crops)
            let mesh = self.mesh
            worker.enqueue(work, tag: t == .thinkReq ? "think" : "text") { [self] result in
                // a failed inference must not look like an observation ("no zone flagged"):
                // send nothing, the asker treats the ask as timed out
                guard let res = try? result.get() else {
                    log(t == .thinkReq ? "T" : "C", from, r, t0, ["error": true, "replied": false])
                    return
                }
                let svc = UInt32(max(0, min(Double(UInt32.max), res.serviceMs * 1000)))
                let reply: Data
                if t == .thinkReq {
                    reply = ThinkReply(header: header(r.reqID, t0), serviceUs: svc, judgments: res.judgments).encode()
                    mesh.send(to: from, .thinkResp, reply)
                } else {
                    let ds = zip(crops, res.texts).map {
                        CandidateDescription(candidateID: $0.candidateID, zone: $0.zone, text: $1.text)
                    }
                    reply = TextReply(header: header(r.reqID, t0), serviceUs: svc, descriptions: ds).encode()
                    mesh.send(to: from, .textResp, reply)
                }
                log(t == .thinkReq ? "T" : "C", from, r, t0,
                    ["service_ms": res.serviceMs, "wait_ms": res.waitMs, "queue_at_arrival_ms": queueAtArrival,
                     "bytes": Frame.headerBytes + reply.count])
            }

        default:
            break
        }
    }
}
