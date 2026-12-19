"""Cost-model calibration from real-device logs.

Inputs are ingested E1 (and E4) tables. Outputs:

* ``cost_init.json`` – initial values of the online cost model (CostInit in Swift): per device,
  job kind and thermal level a linear service model s = a + c·j; per-pair RTT and bandwidth;
  thermal slow-down; least-squares scales γ of the byte and token baselines.
* ``testbed.json`` – simulator profiles (Testbed in Swift): the same plus the raw service-time
  samples per crop count, a heat model per device and RTT / bandwidth samples per link.
* ``kappa.json`` – distortion factor κ of every baseline cost model.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd

KINDS = ("judge", "describe", "synth")
DEFAULT_NAMES = {0: "macbook_pro", 1: "ipad_air", 2: "iphone_air", 3: "iphone_13_mini"}

# ---------------------------------------------------------------- wire sizes (CaveCore.WireSize)
REQUEST = 5 + 14
REPLY_BASE = 5 + 18


def wire_bytes(mode: str, n: int, K: int, crop_bytes: float, text_bytes: float = 120.0) -> float:
    return {"P": REQUEST + REPLY_BASE + 1 + 2 * K,
            "T": REQUEST + REPLY_BASE + 4 + 1 + 4 * n,
            "S": REQUEST + REPLY_BASE + 1 + n * (7 + crop_bytes),
            "C": REQUEST + REPLY_BASE + 4 + 1 + n * (5 + text_bytes)}.get(mode, 0.0)


def wire_tokens(mode: str, n: int, visual: float = 98, desc: float = 40) -> float:
    return {"P": 1, "T": n, "S": n * visual, "C": n * desc}.get(mode, 0.0)


# ---------------------------------------------------------------- fitting

def fit_linear(n: np.ndarray, s: np.ndarray) -> dict:
    n, s = np.asarray(n, float), np.asarray(s, float)
    if len(np.unique(n)) >= 2:
        A = np.c_[np.ones_like(n), n]
        (a, c), *_ = np.linalg.lstsq(A, s, rcond=None)
        if a < 0:                                   # constrain a ≥ 0
            a, c = 0.0, float((n @ s) / (n @ n))
    else:
        a, c = 0.0, float(np.mean(s / np.maximum(n, 1)))
    resid = s - (a + c * n)
    return {"a": float(a), "c": float(c), "sd": float(np.std(resid, ddof=1)) if len(s) > 2 else float(0.1 * np.mean(s))}


def service_profiles(infer: pd.DataFrame, max_samples: int = 400, seed: int = 0) -> dict[int, dict]:
    """dev → kind → [per thermal level: {a, c, sd, samples}]"""
    rng = np.random.default_rng(seed)
    df = infer.copy()
    if "error" in df:
        df = df[df["error"].isna()]
    if "attempts" in df:                 # a retried job's time includes the failed attempt (deviations 2026-11-25)
        df = df[df["attempts"].fillna(1) <= 1]
    df = df[~df["tag"].isin(["warmup", "check", "bank", "memtest"])]
    df = df.dropna(subset=["service_ms", "n"])
    out: dict[int, dict] = {}
    for (dev, kind), g in df.groupby(["dev", "kind"]):
        if kind == "synth" and (g["thermal"].fillna(0) == 0).sum() < 5 <= len(g):
            # E1-LT has 5 synth jobs per device; when some ran warm, all of them form level 0 (a constant
            # model; without it Replay falls back to a flat 1000 ms; deviations 2026-12-13)
            g = g.assign(thermal=0)
        levels = []
        for t in range(4):
            h = g[g["thermal"].fillna(0).astype(int) == t]
            if len(h) < 5:
                break                                    # levels must be contiguous from 0
            if kind == "synth":
                # one synth job per text query, logged with size 1 (the app counts jobs, not the
                # descriptions in the prompt); the asks always carry the same number of descriptions
                # in E1 (every camera has ≥ m candidates), so the time is modelled as a constant
                v = h["service_ms"].to_numpy(float)
                prof = {"a": float(v.mean()), "c": 0.0, "sd": float(v.std(ddof=1)) if len(v) > 2 else float(0.1 * v.mean())}
            else:
                prof = fit_linear(h["n"].to_numpy(), h["service_ms"].to_numpy())
            samples = {}
            for j, hj in h.groupby("n"):
                v = hj["service_ms"].to_numpy()
                if len(v) > max_samples:
                    v = rng.choice(v, max_samples, replace=False)
                samples[str(int(j))] = [round(float(x), 3) for x in v]
            prof["samples"] = samples
            levels.append(prof)
        if levels:
            out.setdefault(int(dev), {})[kind] = levels
    return out


def thermal_slowdown(profiles: dict[int, dict]) -> list[float]:
    ratios = {t: [] for t in range(4)}
    for kinds in profiles.values():
        lv = kinds.get("judge", [])
        for t, p in enumerate(lv):
            if lv[0]["c"] > 0:
                ratios[t].append(p["c"] / lv[0]["c"])
    default = [1.0, 1.1, 1.3, 1.6]
    return [float(np.median(ratios[t])) if ratios[t] else default[t] for t in range(4)]


def heat_model(infer: pd.DataFrame, samples: pd.DataFrame, cool_per_s: float = 0.002) -> dict[int, dict]:
    """Thresholds in busy-seconds at which each thermal level was first reached (burn sessions).

    With cooling k, H(t) solves dH/dt = busy − kH; thresholds are the H values at the first
    sample of each level. Devices that never left nominal get no thresholds (never throttle).
    """
    out = {}
    for (sess, dev), s in samples.groupby(["session", "dev"]):
        jobs = infer[(infer["session"] == sess) & (infer["dev"] == dev)].sort_values("t")
        if jobs.empty:
            continue
        ends = jobs["t"].to_numpy()
        starts = ends - jobs["service_ms"].fillna(0).to_numpy()
        th = []
        s = s.sort_values("t")
        for level in (1, 2, 3):
            hit = s[s["thermal"] >= level]
            if hit.empty:
                break
            t_hit = float(hit["t"].iloc[0])
            H, last = 0.0, float(starts[0])
            for a, b in zip(starts, ends):
                if a >= t_hit:
                    break
                b = min(b, t_hit)
                H *= math.exp(-cool_per_s * max(0.0, a - last) / 1000)              # idle
                dt = (b - a) / 1000
                H = 1 / cool_per_s + (H - 1 / cool_per_s) * math.exp(-cool_per_s * dt)  # busy
                last = b
            th.append(round(H, 3))
        prev = out.get(int(dev))
        if prev is None or len(th) > len(prev["thresholds"]):
            out[int(dev)] = {"cool_per_s": cool_per_s, "thresholds": th}
    return out


def parse_ask(desc: str) -> tuple[str, int, int, int] | None:
    """PlannedAsk.description 'T3@1n4' → (mode, camera, owner, n)."""
    m = re.match(r"([PTSCY])(\d+)@(\d+)n(\d+)", str(desc))
    return (m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))) if m else None


def link_profiles(pings: pd.DataFrame, asks: pd.DataFrame, max_samples: int = 400) -> list[dict]:
    rtt: dict[tuple[int, int], list[float]] = {}
    for (a, b), g in pings[pings["rtt"] > 0].groupby(["dev", "peer"]):
        rtt[(int(a), int(b))] = [round(float(x), 3) for x in g["rtt"].to_numpy()[:max_samples]]
    bw: dict[tuple[int, int], list[float]] = {}
    if not asks.empty and "ask" in asks:
        for _, r in asks[asks["kind"] == "ask_recv"].iterrows():
            p = parse_ask(r.get("ask"))
            if not p or p[0] != "S" or pd.isna(r.get("rtt")) or pd.isna(r.get("bytes_in")):
                continue
            base = np.median(rtt.get((int(r["dev"]), p[2]), rtt.get((p[2], int(r["dev"])), [8.0])))
            transfer = float(r["rtt"]) - base
            if transfer > 0.5:
                bw.setdefault((p[2], int(r["dev"])), []).append(float(r["bytes_in"]) / transfer)
    links = []
    for key in sorted(set(rtt) | set(bw)):
        links.append({"from": key[0], "to": key[1], "rtt_ms": rtt.get(key, rtt.get((key[1], key[0]), [8.0])),
                      "bytes_per_ms": [round(x, 1) for x in bw.get(key, bw.get((key[1], key[0]), [2500.0]))[:max_samples]]})
    return links


def kappa(c_hat, c_true, trim: float = 0.0) -> tuple[float, float]:
    """κ(ĉ) = min_γ max_u max(γĉ/c, c/(γĉ))² = exp(max r − min r), r = log(ĉ/c).

    Returns (κ, γ*). ``trim`` > 0 uses quantiles instead of extremes (robust variant).
    Asks with ĉ = 0 make κ infinite (the cost model calls them free).
    """
    c_hat, c_true = np.asarray(c_hat, float), np.asarray(c_true, float)
    if np.any(c_hat <= 0):
        return float("inf"), float("nan")
    r = np.log(c_hat / c_true)
    hi, lo = (np.quantile(r, 1 - trim), np.quantile(r, trim)) if trim > 0 else (r.max(), r.min())
    g = -(hi + lo) / 2
    return float(np.exp(hi - lo)), float(np.exp(g))


def lsq_scale(x, t) -> float:
    x, t = np.asarray(x, float), np.asarray(t, float)
    return float((x @ t) / (x @ x)) if (x @ x) > 0 else float("nan")


def calibrate(t: dict[str, pd.DataFrame], K: int, crop_bytes: float, names: dict[int, str] | None = None,
              models: dict[int, int] | None = None, network_sessions=None) -> tuple[dict, dict, dict]:
    """``network_sessions``: if given, links (RTT, bandwidth) and γ/κ come only from these sessions, e.g. the
    unshaped ones, so that transfers under a shaped network do not enter the testbed's links (deviations
    2026-12-13). The heat model uses the burn sessions (E1/P4) when there are any."""
    names = names or DEFAULT_NAMES
    meta = t["meta"]
    if models is None:
        models = {}
        from .models import tag_of
        for _, r in meta.iterrows():
            models[int(r["dev"])] = tag_of(r.get("model", "none"), r.get("model_tag"))
    prof = service_profiles(t["infer"])
    slow = thermal_slowdown(prof)
    infer_h, samples_h = t["infer"], t["samples"]
    if not infer_h.empty and "tag" in infer_h and (infer_h["tag"] == "burn").any():
        burn = set(infer_h.loc[infer_h["tag"] == "burn", "session"])
        infer_h, samples_h = infer_h[infer_h["session"].isin(burn)], samples_h[samples_h["session"].isin(burn)]
    heat = heat_model(infer_h, samples_h) if not samples_h.empty else {}
    probe = {}
    if not t["serve"].empty and "kind" in t["serve"]:
        for d, g in t["serve"][t["serve"]["kind"] == "P"].groupby("dev"):
            probe[int(d)] = float(g["proc_ms"].median())
    pings, asks = t["pings"], t["asks"]
    if network_sessions is not None:
        net = set(network_sessions)
        pings = pings[pings["session"].isin(net)] if not pings.empty else pings
        asks = asks[asks["session"].isin(net)] if not asks.empty else asks
    links = link_profiles(pings, asks) if not pings.empty else []

    # γ and κ from raw remote asks (E1/P1)
    raw = asks[asks["kind"] == "raw_ask"] if not asks.empty else pd.DataFrame()
    kap, gammas = {}, {}
    if not raw.empty:                    # remote only: a session of local asks (E1-LT) has no γ/κ
        raw = raw[(raw["timeout"] == False) & (raw["owner"] != raw["dev"])]  # noqa: E712
    if not raw.empty:
        b = np.array([wire_bytes(m, n, K, crop_bytes) for m, n in zip(raw["mode"], raw["n"])])
        tok = np.array([wire_tokens(m, n) for m, n in zip(raw["mode"], raw["n"])])
        y = raw["elapsed"].to_numpy(float)
        gammas = {"byte_gamma": lsq_scale(b, y), "token_gamma": lsq_scale(tok, y)}
        mac = min((d for d in prof if "judge" in prof[d]), key=lambda d: prof[d]["judge"][0]["c"], default=None)

        def svc(d, n):
            lv = prof.get(d, {}).get("judge")
            return lv[0]["a"] + lv[0]["c"] * n if lv else float("nan")

        rtt = {(l["from"], l["to"]): float(np.median(l["rtt_ms"])) for l in links}
        static, homog = [], []
        for _, r in raw.iterrows():
            a, o, n, m = int(r["dev"]), int(r["owner"]), int(r["n"]), r["mode"]
            base = rtt.get((a, o), rtt.get((o, a), 8.0))
            if m == "T":
                static.append(base + svc(o, n)); homog.append(base + svc(mac, n))
            elif m == "S":
                tr = n * crop_bytes / 2500.0
                static.append(base + tr + svc(a, n)); homog.append(base + tr + svc(mac, n))
            else:
                static.append(base + probe.get(o, 5.0)); homog.append(base + probe.get(o, 5.0))
        for name, ch in (("bytes", b), ("tokens", tok), ("static", np.array(static)), ("homog", np.array(homog))):
            k, g = kappa(ch, y)
            k90, _ = kappa(ch, y, trim=0.05) if np.all(np.asarray(ch) > 0) else (float("inf"), None)
            kap[name] = {"kappa": k, "kappa_90": k90, "gamma_star": g, "n": int(len(y))}

    devices = sorted(set(models) | set(prof))
    cost_init = {
        "devices": [{"id": d, "name": names.get(d, f"dev{d}"), "model": models.get(d, 0),
                     "service": {k: [{x: p[x] for x in ("a", "c", "sd")} for p in v] for k, v in prof.get(d, {}).items()},
                     "probe_ms": probe.get(d, 5.0)} for d in devices],
        "links": [{"from": l["from"], "to": l["to"], "rtt_ms": float(np.median(l["rtt_ms"])),
                   "bytes_per_ms": float(np.median(l["bytes_per_ms"]))} for l in links],
        "default_rtt_ms": float(np.median([np.median(l["rtt_ms"]) for l in links])) if links else 8.0,
        "default_bytes_per_ms": 2500.0,
        "thermal_slowdown": slow,
        "byte_gamma": gammas.get("byte_gamma"), "token_gamma": gammas.get("token_gamma"),
    }
    testbed = {
        "devices": [{"id": d, "name": names.get(d, f"dev{d}"), "model": models.get(d, 0),
                     "service": prof.get(d, {}), "thermal": heat.get(d, {"cool_per_s": 0.002, "thresholds": []}),
                     "probe_ms": probe.get(d, 5.0)} for d in devices],
        "links": links,
        "default_link": {"from": 0, "to": 0, "rtt_ms": [cost_init["default_rtt_ms"]], "bytes_per_ms": [2500.0]},
    }
    return cost_init, testbed, json.loads(json.dumps(kap, default=float))


def take_links(cost_init: dict, testbed: dict, src_cost_init: dict, src_testbed: dict) -> tuple[dict, dict]:
    """Replace the links (RTT, bandwidth, defaults) with those of another calibration, e.g. FastVLM's service
    times with the Qwen3-VL sessions' network: E1-LT-fastvlm-1 runs local jobs only (deviations 2026-11-24)."""
    ci, tb = dict(cost_init), dict(testbed)
    for k in ("links", "default_rtt_ms", "default_bytes_per_ms"):
        ci[k] = src_cost_init[k]
    for k in ("links", "default_link"):
        tb[k] = src_testbed[k]
    return ci, tb
