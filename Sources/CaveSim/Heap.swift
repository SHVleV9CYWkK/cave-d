// Minimal binary min-heap (keeps CaveSim free of third-party dependencies).

struct Heap<T: Comparable> {
    private var a: [T] = []
    var isEmpty: Bool { a.isEmpty }
    var count: Int { a.count }
    var min: T? { a.first }

    mutating func insert(_ x: T) {
        a.append(x)
        var i = a.count - 1
        while i > 0 {
            let p = (i - 1) / 2
            if a[i] < a[p] { a.swapAt(i, p); i = p } else { break }
        }
    }

    mutating func popMin() -> T? {
        guard !a.isEmpty else { return nil }
        a.swapAt(0, a.count - 1)
        let x = a.removeLast()
        var i = 0
        while true {
            let l = 2 * i + 1, r = l + 1
            var m = i
            if l < a.count && a[l] < a[m] { m = l }
            if r < a.count && a[r] < a[m] { m = r }
            if m == i { break }
            a.swapAt(i, m); i = m
        }
        return x
    }
}
