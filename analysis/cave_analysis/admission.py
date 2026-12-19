"""Admission of a second-family model on dev (docs/records/prereg.md, "Second model family").

Criteria (ii) and (i) are computed here; (iii), 200/200 in the G0 memory test on the model's
device, is checked in a device session (not part of this package).

  (i)  every judgment yields a first-token P(yes);
  (ii) AUROC of P(yes) on dev T judgments ≥ 0.70.

Every Evidence Bank judgment is a T judgment (the owner's top-M candidates of one camera). Its
truth: the crop's identity has every attribute of the query, from the merged labels
(labels/identity_attrs.csv). A judgment whose identity is ``unknown`` in a queried attribute has no
truth and is left out. This is the definition of the Qwen3-VL pilot (data_prep.md), fixed before
any second-family judgment. Only judgments on frames of dev episodes are read, so a bank that also
holds train and test judgments (Qwen3-VL) can be described without reading the others.

The breakdowns (single-attribute queries by attribute, number of queried attributes, crop height
terciles) are descriptive.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib

import numpy as np
from scipy.stats import rankdata

THRESHOLD = 0.70
ATTRS = ("upper", "lower", "bag", "hat")
UNKNOWN = ("unknown", "", None)


def auroc(y, s) -> float | None:
    """Mann–Whitney AUROC with average ranks for ties; None if one class is empty."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(x, nd)


def load_truth(d: pathlib.Path):
    """(candidate → (pid, crop height), pid → attributes, qk → queried attributes, dev frames)."""
    cand = {}
    with open(d / "candidates.jsonl", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            cand[(c["frame"], c["camera"], c["cand"])] = (c["pid"], c["bbox"][3])   # bbox is [x, y, w, h], normalised
    with open(d / "labels" / "identity_attrs.csv", encoding="utf-8") as f:
        attrs = {int(r["pid"]): {k: r[k] for k in ATTRS} for r in csv.DictReader(f)}
    combo, dev = {}, set()
    with open(d / "episodes.jsonl", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            combo.setdefault(int(e["qk"]), e["attrs"])
            if e["split"] == "dev":
                dev.add(e["frame"])
    return cand, attrs, combo, dev


def check(d: str | pathlib.Path, tags: list[int], threshold: float = THRESHOLD) -> dict:
    d = pathlib.Path(d)
    cand, attrs, combo, dev = load_truth(d)
    out = {"threshold": threshold, "truth": "identity has every queried attribute (merged labels); unknown left out",
           "models": {}}
    for t in tags:
        n = no_p = unsure = no_truth = 0
        y, s, ans, nq, grp, h, shas = [], [], [], [], [], [], set()
        with open(d / f"bank_{t}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["frame"] not in dev:
                    continue
                n += 1
                shas.add(r.get("model_sha", "")[:12])
                unsure += int(r["answer"]) == 2
                p = r.get("pyes")
                if p is None or not math.isfinite(p) or p < 0:
                    no_p += 1
                    continue
                pid, height = cand[(r["frame"], r["cam"], r["cand"])]
                a, q = attrs.get(pid, {}), combo[int(r["qk"])]
                if any(a.get(k) in UNKNOWN for k in q):
                    no_truth += 1
                    continue
                y.append(all(a.get(k) == v for k, v in q.items()))
                s.append(p)
                ans.append(int(r["answer"]))
                nq.append(len(q))
                grp.append(next(iter(q)) if len(q) == 1 else "")
                h.append(height)
        y, s, ans, nq, grp, h = map(np.asarray, (y, s, ans, nq, grp, h))
        a_all = auroc(y, s)
        cuts = np.quantile(h, [1 / 3, 2 / 3]) if len(h) else np.array([np.nan, np.nan])
        hb = np.digitize(h, cuts)
        out["models"][str(t)] = {
            "dev_judgments": n, "without_pyes": no_p, "unsure": unsure, "no_truth": no_truth,
            "positives": int(y.sum()), "negatives": int((~y).sum()) if len(y) else 0,
            "auroc": _r(a_all),
            "yes_rate_positive": _r(float((ans[y] == 1).mean())) if y.any() else None,
            "yes_rate_negative": _r(float((ans[~y] == 1).mean())) if (~y).any() else None,
            "criterion_i": n > 0 and no_p == 0,
            "criterion_ii": a_all is not None and a_all >= threshold,
            "model_sha": sorted(shas),
            "by_attribute": {k: _r(auroc(y[grp == k], s[grp == k])) for k in ATTRS},
            "by_n_attributes": {str(k): _r(auroc(y[nq == k], s[nq == k])) for k in (1, 2, 3)},
            "by_crop_height": {"cuts": [_r(float(c)) for c in cuts],
                               **{f"t{b}": _r(auroc(y[hb == b], s[hb == b])) for b in range(3)}},
        }
    return out


def summary(res: dict) -> str:
    lines = [f"admission (dev; AUROC ≥ {res['threshold']:.2f})"]
    for t, m in res["models"].items():
        ok = m["criterion_i"] and m["criterion_ii"]
        lines.append(
            f"  {t}: {m['dev_judgments']} judgments, {m['without_pyes']} without P(yes), {m['unsure']} unsure, "
            f"{m['no_truth']} without truth | AUROC {m['auroc']} | yes-rate {m['yes_rate_positive']} / "
            f"{m['yes_rate_negative']} | (i) {'pass' if m['criterion_i'] else 'FAIL'}, "
            f"(ii) {'pass' if m['criterion_ii'] else 'FAIL'} → {'admitted on (i)–(ii)' if ok else 'not admitted'}")
    return "\n".join(lines)
