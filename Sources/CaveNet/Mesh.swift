// Bonjour discovery + TCP mesh.
//
// Every node runs a listener advertised as "cave-<id>" of type _cave._tcp and a browser. To
// avoid duplicate connections only the node with the smaller id connects; the controller uses
// id 255 and is therefore always connected to (allow it in the macOS firewall). Devices need
// Local Network permission to browse and connect. TCP_NODELAY is set so that replies of a few
// dozen bytes are not delayed by Nagle's algorithm. All mutable state lives on one serial
// queue.

#if canImport(Network)
import CaveCore
import Foundation
import Network

public final class PeerLink: @unchecked Sendable {
    let conn: NWConnection
    private var buffer = Data()
    var onFrame: (MsgType?, Data) -> Void = { _, _ in }
    var onClose: () -> Void = {}
    var peer: Hello?
    var helloReceived = false
    let createdAt = Date()
    var label: String
    var trace: (String) -> Void = { _ in }
    public private(set) var bytesOut = 0
    public private(set) var bytesIn = 0

    init(_ c: NWConnection, label: String) { conn = c; self.label = label }

    func start(on q: DispatchQueue) {
        conn.stateUpdateHandler = { [weak self] st in
            guard let self else { return }
            self.trace("\(self.label) state \(st)")
            switch st {
            case .failed, .cancelled: self.onClose()
            // A connection to a Bonjour service that has gone away (e.g. a controller that
            // exited) does not fail: it waits indefinitely. Cancel it so that a fresh attempt
            // is made when the service reappears.
            case .waiting: self.conn.cancel()
            default: break
            }
        }
        conn.start(queue: q)
        receive()
    }

    func send(_ t: MsgType, _ payload: Data) {
        let d = Frame.encode(t, payload)
        bytesOut += d.count
        conn.send(content: d, completion: .contentProcessed { _ in })
    }

    private func receive() {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, done, err in
            guard let self else { return }
            if let data, !data.isEmpty {
                self.bytesIn += data.count
                self.buffer.append(data)
                for (t, p) in Frame.drain(&self.buffer) { self.onFrame(t, p) }
            }
            if done || err != nil { self.conn.cancel(); return }
            self.receive()
        }
    }
}

public final class Mesh: @unchecked Sendable {
    public let me: DeviceID
    public let hello: Hello
    public static let serviceType = "_cave._tcp"
    let q = DispatchQueue(label: "cave.mesh")
    private var listener: NWListener?
    private var browser: NWBrowser?
    private var links: [DeviceID: PeerLink] = [:]
    private var pendingLinks: [ObjectIdentifier: PeerLink] = [:]
    private var endpoints: [DeviceID: NWEndpoint] = [:]
    private var retry: DispatchSourceTimer?

    /// Called on the mesh queue for every non-hello message.
    public var onMessage: @Sendable (DeviceID, MsgType, Data) -> Void = { _, _, _ in }
    /// Called on the mesh queue whenever the set of connected peers changes.
    public var onPeersChanged: @Sendable ([DeviceID: Hello]) -> Void = { _ in }
    /// Connection-level trace (listener, browser, every connection's state, hellos, closes).
    public var onTrace: (@Sendable (String) -> Void)?

    /// Fixed listening port of a node: 47000 + id (controller 47255). A fixed port keeps a
    /// stale Bonjour record (e.g. of a controller that just restarted) pointing at the right port.
    public static func port(for id: DeviceID) -> UInt16 { 47000 + UInt16(id) }

    public init(hello: Hello) { self.me = hello.deviceID; self.hello = hello }

    private static var params: NWParameters {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        tcp.enableKeepalive = true
        let p = NWParameters(tls: nil, tcp: tcp)
        p.includePeerToPeer = false
        p.allowLocalEndpointReuse = true
        return p
    }

    func trace(_ s: String) { onTrace?(s) }

    public func start() throws {
        let l = try NWListener(using: Self.params, on: NWEndpoint.Port(rawValue: Self.port(for: me))!)
        l.service = NWListener.Service(name: "cave-\(me)", type: Self.serviceType)
        l.stateUpdateHandler = { [weak self] st in self?.trace("listener port \(Mesh.port(for: self?.me ?? 0)) state \(st)") }
        l.newConnectionHandler = { [weak self] c in
            self?.trace("inbound connection from \(c.endpoint)")
            self?.adopt(PeerLink(c, label: "in<\(c.endpoint)>"))
        }
        l.start(queue: q)
        listener = l

        let b = NWBrowser(for: .bonjour(type: Self.serviceType, domain: nil), using: Self.params)
        b.stateUpdateHandler = { [weak self] st in self?.trace("browser state \(st)") }
        b.browseResultsChangedHandler = { [weak self] results, _ in
            guard let self else { return }
            var seen: [DeviceID: NWEndpoint] = [:]
            for r in results {
                guard case let .service(name, _, _, _) = r.endpoint,
                      name.hasPrefix("cave-"), let id = DeviceID(name.dropFirst(5)) else { continue }
                seen[id] = r.endpoint
            }
            self.trace("browse results \(seen.keys.sorted())")
            // services that disappeared: forget them and abandon attempts still pending
            for id in Set(self.endpoints.keys).subtracting(seen.keys) {
                for l in self.pendingLinks.values where l.peer?.deviceID == id && !l.helloReceived {
                    self.trace("service cave-\(id) vanished: cancelling \(l.label)")
                    l.conn.cancel()
                }
            }
            self.endpoints = seen
            self.connectMissing()
        }
        b.start(queue: q)
        browser = b

        let t = DispatchSource.makeTimerSource(queue: q)
        t.schedule(deadline: .now() + 2, repeating: 2)
        t.setEventHandler { [weak self] in self?.connectMissing() }
        t.resume()
        retry = t
    }

    /// Stops listening (withdrawing the Bonjour service) and closes every connection. Give the
    /// process a moment afterwards so that the Bonjour goodbye actually goes out.
    public func stop() {
        q.sync {
            retry?.cancel(); retry = nil
            listener?.cancel(); browser?.cancel()
            for l in links.values { l.conn.cancel() }
            for l in pendingLinks.values { l.conn.cancel() }
            links.removeAll()
        }
    }

    /// Smaller id connects to larger id.
    private func connectMissing() {
        // safety net: an outgoing attempt without a hello after 8 s is abandoned and retried
        for l in pendingLinks.values where !l.helloReceived && Date().timeIntervalSince(l.createdAt) > 8 {
            trace("no hello after 8 s: cancelling \(l.label)")
            l.conn.cancel()
        }
        for (id, ep) in endpoints where id > me && links[id] == nil
            && !pendingLinks.values.contains(where: { $0.peer?.deviceID == id }) {
            trace("dialling cave-\(id)")
            let link = PeerLink(NWConnection(to: ep, using: Self.params), label: "out->\(id)")
            link.peer = Hello(deviceID: id, role: .device, modelID: 0, cameras: [], build: "")   // placeholder until hello
            adopt(link)
        }
    }

    private func adopt(_ link: PeerLink) {
        let key = ObjectIdentifier(link)
        pendingLinks[key] = link
        link.trace = { [weak self] s in self?.trace(s) }
        link.onFrame = { [weak self, weak link] t, d in
            guard let self, let link else { return }
            if t == .hello, let h = try? Hello.decode(d) {
                self.trace("\(link.label) hello from \(h.deviceID) (\(h.role))")
                link.label += "[\(h.deviceID)]"
                link.peer = h
                link.helloReceived = true
                self.pendingLinks[key] = nil
                self.links[h.deviceID]?.conn.cancel()
                self.links[h.deviceID] = link
                self.onPeersChanged(self.peersLocked())
                return
            }
            if let id = link.peer?.deviceID, let t, self.links[id] === link { self.onMessage(id, t, d) }
        }
        link.onClose = { [weak self, weak link] in
            guard let self, let link else { return }
            self.trace("\(link.label) closed (hello \(link.helloReceived ? "yes" : "no"), in \(link.bytesIn) B, out \(link.bytesOut) B)")
            self.pendingLinks[key] = nil
            if let id = link.peer?.deviceID, self.links[id] === link {
                self.links[id] = nil
                self.onPeersChanged(self.peersLocked())
            }
        }
        link.start(on: q)
        link.send(.hello, hello.encode())
    }

    private func peersLocked() -> [DeviceID: Hello] {
        links.compactMapValues { $0.peer }
    }

    /// Snapshot of connected peers. Must not be called from the mesh queue (use
    /// `onPeersChanged` there).
    public var peers: [DeviceID: Hello] { q.sync { peersLocked() } }

    /// Thread-safe, non-blocking send (safe to call from the mesh queue itself). Returns the
    /// frame size; messages to unconnected peers are dropped.
    @discardableResult
    public func send(to d: DeviceID, _ t: MsgType, _ payload: Data) -> Int {
        q.async { [weak self] in self?.links[d]?.send(t, payload) }
        return Frame.headerBytes + payload.count
    }

    public func isConnected(_ d: DeviceID) -> Bool { q.sync { links[d] != nil } }

    /// Ids of nodes currently advertising on Bonjour (connected or not).
    public var discovered: [DeviceID] { q.sync { endpoints.keys.sorted() } }

    public func byteCounters() -> [DeviceID: (out: Int, in: Int)] {
        q.sync { links.mapValues { ($0.bytesOut, $0.bytesIn) } }
    }
}

/// Correlates replies with requests by id; a waiter resolves with nil on timeout.
public actor PendingReplies {
    private var waiters: [UInt32: CheckedContinuation<Data?, Never>] = [:]
    private var early: [UInt32: Data] = [:]
    private var cancelled: Set<UInt32> = []
    private var next: UInt32 = 1
    public init() {}

    public func newID() -> UInt32 { defer { next &+= 1 }; return next }

    public func wait(_ id: UInt32) async -> Data? {
        if let d = early.removeValue(forKey: id) { return d }
        return await withCheckedContinuation { waiters[id] = $0 }
    }

    /// Returns false if nobody was waiting any more (late reply).
    @discardableResult
    public func resolve(_ id: UInt32, _ d: Data?) -> Bool {
        if let w = waiters.removeValue(forKey: id) { w.resume(returning: d); return true }
        if cancelled.remove(id) != nil { return false }          // late reply after a timeout
        if let d { early[id] = d }                               // reply raced ahead of wait()
        return false
    }

    /// Gives up on a request (deadline); a later reply is reported as late and dropped.
    public func cancel(_ id: UInt32) {
        if let w = waiters.removeValue(forKey: id) { w.resume(returning: nil) }
        if early.removeValue(forKey: id) == nil { cancelled.insert(id) }
    }
}
#endif
