"""Judge leaderboard (prereg-v2 §7).

Every judge on the same crops and prompt: the top-4 candidates of every camera of every episode of
one split, with identity truth (yes ⇔ the crop is the episode's target; absent targets: all crops
negative). Per model:

- AUROC of P(yes) (the plain answer where P(yes) is missing);
- TPR / FPR of the plain answer ("unsure" counts as no);
- FPR at the smallest P(yes) threshold with TPR ≥ 0.80 (``fpr_at_tpr``), and that TPR;
- "unsure" rate, missing judgments, median time per judgment (bank ``ms``);
- 95 % CIs of AUROC and ``fpr_at_tpr`` by an episode-level bootstrap (B = 2 000).

Subsets: ``unique_or_absent`` (registered distractors = 0, or target absent; main) and ``all``.
The reference line (FPR 0.02) is a registered constant; see prereg-v2 §7.
"""

from __future__ import annotations

import collections
import json
import pathlib

import numpy as np

REFERENCE_FPR = 0.02


def _weighted_curves(y: np.ndarray, s: np.ndarray, w: np.ndarray):
    """Weighted ROC points at every distinct threshold (predict yes ⇔ s ≥ t), descending t."""
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    tp = np.cumsum(w * y)
    fp = np.cumsum(w * ~y)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]     # last index of each tie group
    P, N = tp[-1], fp[-1]
    return tp[last] / P, fp[last] / N, P, N


def auroc_w(y, s, w) -> float:
    tpr, fpr, P, N = _weighted_curves(y, s, w)
    if P <= 0 or N <= 0:
        return float("nan")
    return float(np.trapezoid(np.r_[0, tpr], np.r_[0, fpr]) if hasattr(np, "trapezoid") else np.trapz(np.r_[0, tpr], np.r_[0, fpr]))


def op_point_w(y, s, w, min_tpr: float = 0.80) -> tuple[float, float]:
    """(TPR, FPR) at the threshold with the smallest FPR among those with TPR ≥ min_tpr."""
    tpr, fpr, P, N = _weighted_curves(y, s, w)
    ok = tpr >= min_tpr - 1e-12
    if P <= 0 or N <= 0 or not ok.any():
        return float("nan"), float("nan")
    i = np.argmin(np.where(ok, fpr, np.inf))
    return float(tpr[i]), float(fpr[i])


def collect(d: pathlib.Path, tag: int, split: str, top: int = 4):
    """Per crop judged: (episode index, truth, score, yes, unsure, ms, unique_or_absent); missing count."""
    cand = {}
    for line in open(d / "candidates.jsonl", encoding="utf-8"):
        c = json.loads(line)
        cand[(c["frame"], c["camera"], c["cand"])] = c["pid"]
    eps = [e for e in map(json.loads, open(d / "episodes.jsonl", encoding="utf-8")) if e["split"] == split]
    ids = {e["id"] for e in eps}
    rel = collections.defaultdict(dict)
    for line in open(d / "relevance.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["episode"] in ids:
            rel[r["episode"]][r["camera"]] = r
    frames = {e["frame"] for e in eps}
    bank = {}
    for line in open(d / f"bank_{tag}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["frame"] in frames:
            p = r.get("pyes")
            bank[(r["crop"], int(r["qk"]))] = (int(r["answer"]), None if p is None or p < 0 else float(p), r.get("ms"))
    rows, missing = [], 0
    for i, e in enumerate(eps):
        uoa = e["target"] < 0 or e.get("distractors", 0) == 0
        for cam, r in rel[e["id"]].items():
            for c in r["ranked"][:top]:
                a = bank.get((f"{e['frame']}_{cam}_{c}", e["qk"]))
                if a is None:
                    missing += 1
                    continue
                t = e["target"] >= 0 and cand.get((e["frame"], cam, c)) == e["target"]
                score = a[1] if a[1] is not None else float(a[0] == 1)
                rows.append((i, t, score, a[0] == 1, a[0] == 2, a[2] if a[2] is not None else np.nan, uoa))
    return rows, missing, len(eps)


def evaluate(rows, n_eps: int, min_tpr: float = 0.80, B: int = 2_000, seed: int = 0) -> dict:
    if not rows:
        return {"judgments": 0}
    ep, y, s, yes, uns, ms, _ = (np.asarray(x) for x in zip(*rows))
    y, yes, uns = y.astype(bool), yes.astype(bool), uns.astype(bool)
    s = s.astype(float)
    w1 = np.ones(len(y))
    tpr80, fpr80 = op_point_w(y, s, w1, min_tpr)
    res = {"judgments": int(len(y)), "targets": int(y.sum()), "others": int((~y).sum()),
           "auroc": auroc_w(y, s, w1),
           "tpr_plain": float(yes[y].mean()) if y.any() else float("nan"),
           "fpr_plain": float(yes[~y].mean()) if (~y).any() else float("nan"),
           "tpr_at_op": tpr80, "fpr_at_tpr": fpr80, "unsure_rate": float(uns.mean()),
           "median_ms": float(np.nanmedian(ms)) if np.isfinite(ms).any() else float("nan")}
    used = np.unique(ep)
    pos = {e: k for k, e in enumerate(used)}
    ek = np.array([pos[e] for e in ep])
    rng = np.random.default_rng(seed)
    au, fp = [], []
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(used), len(used)), minlength=len(used))
        w = cnt[ek].astype(float)
        au.append(auroc_w(y, s, w))
        fp.append(op_point_w(y, s, w, min_tpr)[1])
    res["auroc_ci"] = [float(np.nanpercentile(au, 2.5)), float(np.nanpercentile(au, 97.5))]
    res["fpr_at_tpr_ci"] = [float(np.nanpercentile(fp, 2.5)), float(np.nanpercentile(fp, 97.5))]
    res["episodes"] = int(len(used))
    return res


def leaderboard(d: str | pathlib.Path, tags: list[int], split: str = "test", min_tpr: float = 0.80,
                B: int = 2_000) -> dict:
    d = pathlib.Path(d)
    out = {"split": split, "truth": "identity (yes ⇔ crop is the target)", "min_tpr": min_tpr,
           "reference_fpr": REFERENCE_FPR, "models": {}}
    for t in tags:
        rows, missing, n_eps = collect(d, t, split)
        out["models"][str(t)] = {
            "missing": missing,
            "unique_or_absent": evaluate([r for r in rows if r[6]], n_eps, min_tpr, B),
            "all": evaluate(rows, n_eps, min_tpr, B),
        }
    return out


def table(res: dict) -> str:
    lines = ["| model | subset | judgments | missing | AUROC [CI] | TPR / FPR plain | FPR at TPR ≥ 0.8 [CI] | × reference | unsure | median ms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for t, m in res["models"].items():
        for sub in ("unique_or_absent", "all"):
            r = m[sub]
            if not r.get("judgments"):
                lines.append(f"| {t} | {sub} | 0 | {m['missing']} | – | – | – | – | – | – |")
                continue
            lines.append(
                f"| {t} | {sub} | {r['judgments']} | {m['missing']} | {r['auroc']:.3f} [{r['auroc_ci'][0]:.3f}, {r['auroc_ci'][1]:.3f}] | "
                f"{r['tpr_plain']:.3f} / {r['fpr_plain']:.3f} | {r['fpr_at_tpr']:.3f} [{r['fpr_at_tpr_ci'][0]:.3f}, {r['fpr_at_tpr_ci'][1]:.3f}] | "
                f"{r['fpr_at_tpr'] / res['reference_fpr']:.1f} | {r['unsure_rate']:.4f} | {r['median_ms']:.0f} |")
    return "\n".join(lines)
