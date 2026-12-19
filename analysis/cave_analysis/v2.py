"""prereg-v2 benchmark questions B1–B3 and the evidence-quality threshold q* (docs/records/prereg.md).

Inputs are Replay results (``queries.csv``) of
- Track R (real judges), isolated queries;
- Track C at each q (controlled evidence quality), isolated queries;
- Track C at q = 1.0, concurrent queries (E3 structure), for B3.

no-ask commits the prior-optimal action without asking: net = U(a₀, y), no time cost. It is added
to every isolated result set as policy ``noask`` (one row per episode, asker, seed, λ and T_max of
the main policy), so it is paired exactly like every other policy.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from . import stats
from .common import read_jsonl, t1_utility

NOASK = "noask"
GROUP = ["cluster", "episode", "asker", "lambda", "tmax_s", "policy"]


def load_isolated(results: pathlib.Path, episodes: pathlib.Path, main: str = "caved") -> pd.DataFrame:
    q = pd.read_csv(results / "queries.csv")
    q = q[q["warmup"] == 0]
    eps = read_jsonl(episodes)
    K = len(eps[0]["prior"]) - 1
    U = t1_utility(K)
    priors = {tuple(e["prior"]) for e in eps}
    if len(priors) != 1:
        raise ValueError("no-ask assumes one prior for all episodes")
    a0 = int(np.argmax(U @ np.asarray(eps[0]["prior"])))
    base = q[q["policy"] == main].copy()
    base["policy"] = NOASK
    base["utility"] = U[a0, base["truth"].astype(int)]
    base["net"] = base["utility"]
    base[["rounds", "bytes", "elapsed_ms", "timeouts"]] = 0
    return pd.concat([q, base], ignore_index=True)


def _per(q: pd.DataFrame) -> pd.DataFrame:
    per = q.groupby(GROUP)["net"].mean().reset_index()
    per["pair"] = per["episode"].astype(str) + "|" + per["asker"].astype(str)
    return per


def compare(q: pd.DataFrame, a: str, b: str, lam: float, tmax: float, B: int) -> dict:
    per = _per(q[(q["lambda"].round(6) == round(lam, 6)) & (q["tmax_s"] == tmax)])
    r = stats.paired_cluster_bootstrap(per, a, b, B=B, pair_on=("cluster", "pair"))
    return {"comparison": f"{a} - {b}", "lambda": lam, "tmax_s": tmax, **r}


def b1(qr: pd.DataFrame, lambdas, tmax: float = 5, margin: float = 0.02, main: str = "caved",
       others=(NOASK, "caved_bytes", "caved_tokens"), B: int = 10_000) -> dict:
    """Equivalence in Track R: every 95 % CI inside [−margin, +margin]."""
    rows = []
    for lam in lambdas:
        for b in others:
            r = compare(qr, main, b, lam, tmax, B)
            r["inside_margin"] = bool(np.isfinite(r["lo"]) and r["lo"] >= -margin and r["hi"] <= margin)
            r["missing"] = r["n"] == 0          # a missing cell counts as not holding
            rows.append(r)
    return {"margin": margin, "rows": rows, "holds": bool(rows) and all(r["inside_margin"] for r in rows)}


def b2(qc1: pd.DataFrame, lambdas=(0.005, 0.05), tmax: float = 5, main: str = "caved", B: int = 10_000) -> dict:
    """Track C q = 1.0: caved − caved_bytes > 0 and caved − caved_tokens > 0, one-sided, Holm over all four."""
    rows = [compare(qc1, main, b, lam, tmax, B) for b in ("caved_bytes", "caved_tokens") for lam in lambdas]
    adj = stats.holm([r["p_greater"] for r in rows])
    for r, pa in zip(rows, adj):
        r["p_holm"] = float(pa)
        r["significant"] = bool(r["diff"] > 0 and pa < 0.05)
    return {"rows": rows,
            "B2a": all(r["significant"] for r in rows if r["comparison"].endswith("caved_bytes")),
            "B2b": all(r["significant"] for r in rows if r["comparison"].endswith("caved_tokens"))}


def qstar(tracks: dict[float, pd.DataFrame], lambdas=(0.005, 0.05), tmax: float = 5, main: str = "caved",
          B: int = 10_000) -> dict:
    """Descriptive: per λ, the smallest q where main − no-ask > 0 with its CI excluding 0; alongside,
    the reference and the best fixed rule (by mean net) against no-ask."""
    rows, out = [], {}
    for lam in lambdas:
        out[str(lam)] = None
        for qv in sorted(tracks):
            d = tracks[qv]
            sel = d[(d["lambda"].round(6) == round(lam, 6)) & (d["tmax_s"] == tmax)]
            fixed = [p for p in sel["policy"].unique() if not (p.startswith("caved") or p in ("reference", NOASK))]
            best = max(fixed, key=lambda p: sel[sel["policy"] == p]["net"].mean()) if fixed else None
            for p in [main, "reference", best]:
                if p is None or p not in set(sel["policy"]):
                    continue
                r = compare(d, p, NOASK, lam, tmax, B)
                r.update(q=qv, role="best fixed rule" if p == best else p,
                         rounds=float(sel[sel["policy"] == p]["rounds"].mean()))
                rows.append(r)
                if p == main and out[str(lam)] is None and r["lo"] > 0:
                    out[str(lam)] = qv
    return {"q_star": out, "rows": rows}


def b3(e3_results: pathlib.Path, main: str = "caved", asker_set: str = "0+1+2+3", rate: float = 0.2,
       share: float = 0.5, B: int = 2_000) -> dict:
    """Track C q = 1.0, concurrent: share of the none→oracle gap recovered by piggybacked state, with
    the same seed-level bootstrap as ``reports.e3`` (H3); not evaluable if the gap's CI includes 0."""
    q = pd.read_csv(e3_results / "queries.csv")
    q = q[(q["warmup"] == 0) & (q["policy"] == main) & (q["asker_set"].astype(str) == asker_set)
          & (q["rate_per_s"].round(6) == round(rate, 6)) & (q["staleness_ms"] == 0)]
    w = q.groupby(["seed", "info"])["net"].mean().unstack().dropna()
    if not {"none", "piggyback", "oracle"} <= set(w.columns) or w.empty:
        return {"evaluable": False, "reason": "cell missing"}
    n, pg, o = w["none"].to_numpy(), w["piggyback"].to_numpy(), w["oracle"].to_numpy()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(w), size=(B, len(w)))
    gaps = np.array([o[i].mean() - n[i].mean() for i in idx])
    glo, ghi = np.percentile(gaps, [2.5, 97.5])
    gap = o.mean() - n.mean()
    res = {"policy": main, "asker_set": asker_set, "rate": rate, "seeds": len(w), "gap": float(gap),
           "gap_lo": float(glo), "gap_hi": float(ghi)}
    if glo <= 0 <= ghi or abs(gap) < 1e-12:
        return res | {"evaluable": False, "reason": "none→oracle gap CI includes 0"}
    boots = [(pg[i].mean() - n[i].mean()) / g for i, g in zip(idx, gaps) if abs(g) > 1e-12]
    s = (pg.mean() - n.mean()) / gap
    return res | {"evaluable": True, "share": float(s), "lo": float(np.percentile(boots, 2.5)),
                  "hi": float(np.percentile(boots, 97.5)), "holds": bool(s >= share)}


def report(track_r: pathlib.Path, track_c: dict[float, pathlib.Path], episodes: pathlib.Path, out: pathlib.Path,
           e3_c: pathlib.Path | None = None, lambdas=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8),
           b2_lambdas=(0.005, 0.05), tmax: float = 5, margin: float = 0.02, B: int = 10_000) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tracks = {0.0: load_isolated(track_r, episodes)} | {qv: load_isolated(p, episodes) for qv, p in track_c.items()}
    res = {"B1": b1(tracks[0.0], lambdas, tmax, margin, B=B)}
    if 1.0 in tracks:
        res["B2"] = b2(tracks[1.0], b2_lambdas, tmax, B=B)
    res["q_star"] = qstar(tracks, b2_lambdas, tmax, B=B)
    if e3_c is not None:
        res["B3"] = b3(e3_c)
    summ = pd.concat([d.assign(q=qv) for qv, d in tracks.items()]).groupby(["q", "policy", "lambda", "tmax_s"]).agg(
        J=("net", "mean"), utility=("utility", "mean"), rounds=("rounds", "mean"), elapsed_ms=("elapsed_ms", "mean"),
        n=("net", "size")).reset_index()
    summ.to_csv(out / "v2_summary.csv", index=False)
    for k in ("B1", "B2"):
        if k in res:
            pd.DataFrame(res[k]["rows"]).to_csv(out / f"{k.lower()}.csv", index=False)
    pd.DataFrame(res["q_star"]["rows"]).to_csv(out / "q_star.csv", index=False)
    head = {"B1": res["B1"]["holds"], "B2a": res.get("B2", {}).get("B2a"), "B2b": res.get("B2", {}).get("B2b"),
            "q_star": res["q_star"]["q_star"], "B3": res.get("B3")}
    (out / "report.md").write_text("# prereg-v2: B1–B3 and q*\n\n```json\n" + json.dumps(head, indent=1, default=float)
                                   + "\n```\n\nTables: b1.csv, b2.csv, q_star.csv, v2_summary.csv\n", encoding="utf-8")
    res["head"] = head
    return res
