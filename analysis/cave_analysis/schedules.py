"""Real-device session configs. Every session is fully described by one JSON file
(``SessionConfig`` in Swift) that is archived with its logs; nothing is decided at run time
by the controller.

Session ids follow ``YYYYMMDD-E<exp>-<condition>-<rep>``. Every session starts
with a per-pair RTT baseline (30 pings to every peer), and its main schedule starts after it.
"""

from __future__ import annotations

import pathlib

import numpy as np

from .common import write_json

PING_MS = 20_000          # RTT baseline window at the start of every session
# used only to space raw asks (FastVLM: conservative, from the Mac check of 2026-11-24)
DEFAULT_PER_CROP_MS = {8: 450.0, 4: 800.0, 2: 1500.0, 170: 2500.0, 115: 1500.0, 105: 1500.0, 0: 0.0}


def policy(name: str, kind: str, cost: str = "state", lam: float = 0.2, **caved) -> dict:
    return {"name": name, "kind": kind, "cost": cost, "caved": {"lambda": lam, **caved}}


def entry(kind: str, at_ms: float, **kw) -> dict:
    e = {"kind": kind, "at_ms": float(round(at_ms, 1))}
    e.update({k: v for k, v in kw.items() if v is not None})
    return e


def session(sid: str, experiment: str, condition: str, world: dict, schedules: dict[int, list[dict]],
            pol: dict | None = None, tmax_s: float = 5.0, seed: int = 0, info: str = "piggyback",
            notes: dict | None = None, ping: bool = True) -> dict:
    if ping:
        for d in [x["id"] for x in world["devices"]]:
            schedules.setdefault(d, []).insert(0, entry("ping_peers", 0, count=30))
    for v in schedules.values():         # the controller stops at the last item's end: let queries finish
        for e in v:
            if e["kind"] == "query":
                e.setdefault("duration_ms", float(tmax_s * 1000))
    return {"session": sid, "experiment": experiment, "condition": condition, "policy": pol, "tmax_s": tmax_s,
            "seed": seed, "info": info, "world": world, "obs_model": "pack/obs_model.json",
            "cost_init": "pack/cost_init.json", "episodes": "pack/episodes.jsonl",
            "schedules": {str(d): sorted(v, key=lambda e: e["at_ms"]) for d, v in schedules.items()},
            "notes": notes or {}}


def _owners(world: dict) -> dict[int, int]:
    return {c["camera"]: c["device"] for c in world["cameras"]}


def _models(world: dict) -> dict[int, int]:
    return {d["id"]: d["model"] for d in world["devices"]}


def describe_ms(judge_ms: float) -> float:
    """Spacing estimate of one free-text description (≤ 40 generated tokens) per crop."""
    return 3 * judge_ms + 600


def _est_ms(mode: str, n: int, asker: int, owner: int, world: dict, per_crop: dict) -> float:
    m = _models(world)
    if mode == "T":
        return 200 + n * per_crop.get(m[owner], 1500.0)
    if mode == "S":
        return 300 + n * per_crop.get(m[asker], 1500.0)
    if mode == "C":
        return 300 + n * describe_ms(per_crop.get(m[owner], 1500.0))
    return 100.0


def per_crop_from_cost_init(ci: dict) -> dict[int, float]:
    """Model tag → per-crop judge time (ms, nominal thermal level) used to space raw asks; the
    slowest device of each model, so that asks never overlap on any device."""
    out: dict[int, float] = {}
    for d in ci["devices"]:
        lv = d.get("service", {}).get("judge")
        if lv:
            out[d["model"]] = max(out.get(d["model"], 0.0), float(lv[0]["a"]) + float(lv[0]["c"]))
    return out


def fastest_device(ci: dict, excluding: int | None = None) -> int:
    """Same rule as `CostInit.fastestDevice` (Swift): lowest predicted 1-crop judge time at the
    nominal thermal level among devices with a model."""
    best = None
    for d in ci["devices"]:
        lv = d.get("service", {}).get("judge")
        if d["model"] == 0 or d["id"] == excluding or not lv:
            continue
        t = lv[0]["a"] + lv[0]["c"]
        if best is None or t < best[0]:
            best = (t, d["id"])
    if best is None:
        raise ValueError("no device can infer")
    return best[1]


# ---------------------------------------------------------------- G0

def g0(date: str, world: dict, episodes: list[dict], n_each: int = 100, seed: int = 0,
       per_crop: dict | None = None, rep: int = 1) -> list[dict]:
    """G0: `n_each` round trips of each of P / T / S in total, spread evenly over
    the asking devices and over remote cameras, plus a 200-inference memory test per device."""
    per_crop = per_crop or DEFAULT_PER_CROP_MS
    rng = np.random.default_rng(seed)
    owner, models = _owners(world), _models(world)
    eps = [e for e in episodes if e["split"] == "test"] or episodes
    sch: dict[int, list[dict]] = {}
    t = PING_MS
    for mode in ("P", "T", "S"):
        askers = [a for a in sorted(models) if mode != "S" or models[a] != 0]
        for i in range(n_each):
            a = askers[i % len(askers)]
            remote = [c for c, o in owner.items() if o != a and (mode != "T" or models[o] != 0)]
            cam = int(remote[(i // len(askers)) % len(remote)])
            e = eps[int(rng.integers(len(eps)))]
            n = 4 if mode == "T" else 2
            sch.setdefault(a, []).append(entry("ask", t, episode=e["id"], camera=cam, mode=mode, n=n))
            t += _est_ms(mode, n, a, owner[cam], world, per_crop) + 500
    for d, g in models.items():
        if g:   # duration lets the controller wait for the test (it stops sessions at the last item's end)
            sch.setdefault(d, []).append(entry("memtest", t, count=200,
                                               duration_ms=200 * per_crop.get(g, 1500.0) * 1.5))
    return [session(f"{date}-G0-roundtrip-{rep}", "G0", "roundtrip", world, sch, seed=seed)]


# ---------------------------------------------------------------- E1

def e1_p1(date: str, world: dict, episodes: list[dict], reps: int = 30, ms=(1, 2, 4, 8), ks=(1, 2, 4),
          seed: int = 0, condition: str = "base", per_crop: dict | None = None, cool_every_ms: float = 300_000,
          cool_ms: float = 120_000, parts: int = 4, modes=("T", "S"), remote_only: bool = False,
          measured: dict | None = None, slack: float = 1.5, gap_ms: float = 2000.0) -> list[dict]:
    """Placement asymmetry: every ordered asker × owner pair (incl. local), T with m ∈ ms and S
    with k ∈ ks, `reps` times each, in random interleaved order with one ask in flight at a time.
    Split into `parts` sessions (two days). The base network condition runs both
    modes on all 16 pairs; shaped conditions (S at 20 and 5 Mbit/s responder
    uplink) run `modes=("S",)` on the 12 remote pairs only (`remote_only`).

    Each ask gets `slack` × its expected time + `gap_ms` before the next one starts; the expected
    time is the per-crop estimate, or the measured median of its (asker, owner, mode, n) cell when
    `measured` has it (`measured_slots`). A `cool_ms` break follows every `cool_every_ms` of asks
    (none when `cool_ms` is 0). Only the timing depends on these: the trials, their split into
    parts and the episodes are fixed by `seed` (deviations 2026-11-25)."""
    per_crop = per_crop or DEFAULT_PER_CROP_MS
    rng = np.random.default_rng(seed)
    owner, models = _owners(world), _models(world)
    first_cam = {}
    for c, o in sorted(owner.items()):
        first_cam.setdefault(o, c)
    eps = [e for e in episodes if e["split"] == "test"] or episodes
    trials = []
    for a in sorted(models):
        for o in sorted(models):
            cam = first_cam.get(o)
            if cam is None or (remote_only and a == o):
                continue
            if models[o] and "T" in modes:
                trials += [(a, cam, "T", m) for m in ms for _ in range(reps)]
            if models[a] and "S" in modes:
                trials += [(a, cam, "S", k) for k in ks for _ in range(reps)]
    order = rng.permutation(len(trials))
    chunks = np.array_split(order, parts)
    out = []
    for p, chunk in enumerate(chunks, 1):
        sch: dict[int, list[dict]] = {}
        t, since_cool = PING_MS, 0.0
        for i in chunk:
            a, cam, mode, n = trials[i]
            e = eps[int(rng.integers(len(eps)))]
            sch.setdefault(a, []).append(entry("ask", t, episode=e["id"], camera=int(cam), mode=mode, n=int(n)))
            est = (measured or {}).get((a, owner[cam], mode, int(n)))
            if est is None:
                est = _est_ms(mode, n, a, owner[cam], world, per_crop)
            dt = est * slack + gap_ms
            t += dt
            since_cool += dt
            if cool_ms > 0 and since_cool >= cool_every_ms:
                t += cool_ms
                since_cool = 0.0
        notes = {"part": f"{p}/{parts}", "network": condition}
        if measured or cool_ms <= 0 or (slack, gap_ms) != (1.5, 2000.0):
            notes["spacing"] = (f"{'measured median' if measured else 'estimate'} x {slack:g} + {gap_ms / 1000:g} s; "
                                + (f"{cool_ms / 60000:g} min break every {cool_every_ms / 60000:g} min" if cool_ms > 0
                                   else "no cooling breaks"))
        out.append(session(f"{date}-E1-P1-{condition}-{p}", "E1-P1", condition, world, sch, seed=seed + p, notes=notes))
    return out


def measured_slots(p1) -> dict[tuple[int, int, str, int], float]:
    """(asker, owner, mode, n) → median elapsed (ms) of the clean P1 asks of that cell, from
    `reports.p1_clean`; used to space the asks of later P1 sessions."""
    g = p1[p1["clean"]].groupby(["dev", "owner", "mode", "n"])["elapsed"].median()
    return {(int(a), int(o), str(m), int(n)): float(v) for (a, o, m, n), v in g.items()}


def e1_p2(date: str, world: dict, episodes: list[dict], askers=(1, 2), utils=(0.0, 0.3, 0.6, 0.8), n: int = 40,
          seed: int = 0, per_crop: dict | None = None) -> list[dict]:
    """Local serial vs remote parallel: background load at utilisation u on the asker; T (m=4)
    rotating over a local camera, a Mac camera and the other mobile device's camera."""
    per_crop = per_crop or DEFAULT_PER_CROP_MS
    rng = np.random.default_rng(seed)
    owner, models = _owners(world), _models(world)
    cams_of = {}
    for c, o in sorted(owner.items()):
        cams_of.setdefault(o, []).append(c)
    eps = [e for e in episodes if e["split"] == "test"] or episodes
    out = []
    for a in askers:
        other = [d for d in askers if d != a]
        targets = [("local", cams_of[a][0]), ("mac", cams_of[0][0])] + ([("other", cams_of[other[0]][0])] if other else [])
        for u in utils:
            sch: dict[int, list[dict]] = {}
            t = PING_MS + 10_000
            items = []
            for i in range(n):
                label, cam = targets[i % len(targets)]
                e = eps[int(rng.integers(len(eps)))]
                items.append(entry("ask", t, episode=e["id"], camera=int(cam), mode="T", n=4))
                t += _est_ms("T", 4, a, owner[cam], world, per_crop) * (1 + 2 * u) + 2000
            sch[a] = items
            if u > 0:
                sch[a].append(entry("bg_load", PING_MS, utilization=u, duration_ms=t - PING_MS))
            out.append(session(f"{date}-E1-P2-a{a}u{int(u * 100)}-1", "E1-P2", f"asker{a}_u{u}", world, sch,
                               seed=seed, notes={"asker": str(a), "utilization": str(u)}))
    return out


def poisson_queries(askers, rate_per_s: float, duration_s: float, episodes: list[dict], seed: int,
                    start_ms: float = PING_MS + 5_000) -> dict[int, list[dict]]:
    eps = [e for e in episodes if e["split"] == "test"] or episodes
    sch = {}
    for a in askers:
        rng = np.random.default_rng([seed, a])
        t = start_ms + rng.exponential(1000 / rate_per_s)
        while t < start_ms + duration_s * 1000:
            sch.setdefault(a, []).append(entry("query", t, episode=eps[int(rng.integers(len(eps)))]["id"]))
            t += rng.exponential(1000 / rate_per_s)
    return sch


def p3_plan(world: dict, cost_init: dict, utils=(0.15, 0.3, 0.45)) -> dict:
    """Herding setup (deviations 2026-11-24): the responder is the device the ask-the-fastest
    rule picks (`fastest_device`, calibrated E1/P1 cost model), the askers are the other devices
    with a model (mobile devices first, the Mac last), and each asker's Poisson rate gives the
    responder a utilisation of `u` per asker: rate = u / (service time of one query, i.e. T with
    m crops on each of the responder's cameras)."""
    fastest = fastest_device(cost_init)
    models = _models(world)
    askers = sorted((d for d, g in models.items() if g and d != fastest), key=lambda d: (d == 0, d))
    dev = next(d for d in cost_init["devices"] if d["id"] == fastest)["service"]["judge"][0]
    n_cams = sum(1 for c in world["cameras"] if c["device"] == fastest)
    query_s = n_cams * (dev["a"] + dev["c"] * world.get("m", 4)) / 1000
    return {"responder": fastest, "askers": askers, "query_service_s": query_s,
            "rates": {u: u / query_s for u in utils}}


def e1_p3(date: str, world: dict, episodes: list[dict], cost_init: dict, ns=(1, 2, 3), utils=(0.15, 0.3, 0.45),
          minutes: float = 10, seed: int = 0, tmax_s: float = 30.0) -> list[dict]:
    """Herding: every asker uses the deterministic ask-the-fastest-device rule (`p3_plan`).
    Load levels are per-asker utilisations of the responder; n askers give n·u."""
    plan = p3_plan(world, cost_init, utils)
    out = []
    for n in ns:
        for u, r in plan["rates"].items():
            sch = poisson_queries(plan["askers"][:n], r, minutes * 60, episodes, seed)
            out.append(session(f"{date}-E1-P3-n{n}u{int(round(u * 100))}-1", "E1-P3", f"n{n}_u{u}_rate{r:.4f}",
                               world, sch, pol=policy("fastest", "fastest"), tmax_s=tmax_s, seed=seed,
                               notes={"responder": str(plan["responder"]), "askers": str(plan["askers"][:n]),
                                      "utilization_per_asker": str(u), "rate_per_s": f"{r:.4f}"}))
    return out


def e1_p4(date: str, world: dict, minutes: float = 10, rep: int = 1) -> list[dict]:
    """Thermal drift: back-to-back T (m=4) for `minutes`, on battery. All devices with a model
    burn at the same time (their jobs are local and independent); repeat 3 times, ≥ 30 min apart."""
    sch = {d: [entry("burn", PING_MS, duration_ms=minutes * 60_000, n=4)] for d, g in sorted(_models(world).items()) if g}
    return [session(f"{date}-E1-P4-all-{rep}", "E1-P4", "all", world, sch, notes={"power": "battery", "case": "removed"})]


def e1_local(date: str, world: dict, episodes: list[dict], condition: str, t_ms=(), t_reps: int = 15,
             c_ns=(1, 2, 4), c_reps: int = 10, text_per_asker: int = 5, text_gap_s: float = 70.0, seed: int = 0,
             per_crop: dict | None = None, cool_every_ms: float = 300_000, cool_ms: float = 120_000,
             rep: int = 1) -> list[dict]:
    """Local service-time session (deviations 2026-11-24): every device with a model asks its own
    first camera — T with m ∈ `t_ms` (`t_reps` each; the FastVLM family's P1-style timing) and C
    with n ∈ `c_ns` (`c_reps` each; describe jobs of the text baseline) — in random order, one at
    a time per device, all devices in parallel (local jobs only). Then `text_per_asker` queries
    of the text baseline per asker, one at a time over the testbed, for the synth jobs."""
    per_crop = per_crop or DEFAULT_PER_CROP_MS
    rng = np.random.default_rng(seed)
    owner, models = _owners(world), _models(world)
    first_cam = {}
    for c, o in sorted(owner.items()):
        first_cam.setdefault(o, c)
    eps = [e for e in episodes if e["split"] == "test"] or episodes
    sch: dict[int, list[dict]] = {}
    end = PING_MS
    for d in sorted(d for d, g in models.items() if g):
        trials = [("T", m) for m in t_ms for _ in range(t_reps)] + [("C", n) for n in c_ns for _ in range(c_reps)]
        t, since_cool = PING_MS, 0.0
        for i in rng.permutation(len(trials)):
            mode, n = trials[i]
            e = eps[int(rng.integers(len(eps)))]
            sch.setdefault(d, []).append(entry("ask", t, episode=e["id"], camera=int(first_cam[d]), mode=mode, n=int(n)))
            dt = _est_ms(mode, n, d, d, world, per_crop) * 1.5 + 2000
            t += dt
            since_cool += dt
            if since_cool >= cool_every_ms:
                t += cool_ms
                since_cool = 0.0
        end = max(end, t)
    t = end + cool_ms
    askers = sorted(d for d, g in models.items() if g)
    for i in range(text_per_asker):
        for a in askers:
            sch.setdefault(a, []).append(entry("query", t, episode=eps[int(rng.integers(len(eps)))]["id"]))
            t += text_gap_s * 1000
    return [session(f"{date}-E1-LT-{condition}-{rep}", "E1-LT", condition, world, sch, pol=policy("text", "text"),
                    tmax_s=text_gap_s - 10, seed=seed, notes={"t_ms": str(list(t_ms)), "c_ns": str(list(c_ns))})]


# ---------------------------------------------------------------- E3, E4, E6

def e6(date: str, world: dict, episodes: list[dict], rates=(0.05, 0.15, 0.3), minutes: float = 20, lam: float = 0.2,
       tmax_s: float = 5.0, day: int = 1, seed: int = 0) -> list[dict]:
    """Closed loop (prereg-v2 §8): always-think, always-show, ask-fastest, text collaboration × three
    arrival rates; order randomised within the day. Model-less devices do not ask. v1 ran CAVE-D and
    its byte-cost variant instead of always-show and ask-fastest; with real judges they do not ask,
    so their sessions would not load the queues the simulator is validated on."""
    pols = [policy("always_think", "always_think"), policy("always_show", "always_show"),
            policy("fastest", "fastest"), policy("text", "text")]
    askers = [d for d, g in _models(world).items() if g]
    rng = np.random.default_rng([seed, day])
    combos = [(p, r) for p in pols for r in rates]
    out = []
    for i in rng.permutation(len(combos)):
        p, r = combos[i]
        sch = poisson_queries(askers, r, minutes * 60, episodes, seed + day * 1000 + int(i))
        out.append(session(f"{date}-E6-{p['name']}-r{int(r * 100)}-{day}", "E6", f"{p['name']}_rate{r}", world, sch,
                           pol=p, tmax_s=tmax_s, seed=seed + day))
    return out


def write_all(sessions: list[dict], out_dir: pathlib.Path) -> list[pathlib.Path]:
    paths = []
    for s in sessions:
        p = out_dir / f"{s['session']}.json"
        write_json(p, s)
        paths.append(p)
    return paths


def replay_schedule(session_cfg: dict, queries) -> list[dict]:
    """Simulator schedule of a real session (simulator validation): the asker,
    start time (on the asker's clock, relative to its schedule start) and episode of every query."""
    return [{"asker": int(r["dev"]), "at_ms": float(r["at_ms"]), "episode": int(r["episode"])} for r in queries]
