"""Top-4 retrieval against a random choice of four boxes (post hoc, 2026-12-23).

For every camera view in which the target is visible: is the target among the top 4, and the chance min(4, n)/n that a random
choice of 4 of the n boxes holds it. Same per query (any camera). 95 % intervals: bootstrap over clusters, B = 10 000.
Run from the repository root:  .venv/bin/python scripts/x_retrieval.py   → data/results/x_report/retrieval.json
(or the folder given as first argument)
"""
import collections
import json
import pathlib
import sys

import numpy as np

D = pathlib.Path("data/wildtrack")
rows = lambda f: map(json.loads, open(D / f, encoding="utf-8"))
E = {e["id"]: e for e in rows("episodes.jsonl")}
boxes = collections.defaultdict(dict)
for c in rows("candidates.jsonl"):
    boxes[(c["frame"], c["camera"])][c["cand"]] = c["pid"]


def boot(diff, cl, B=10_000):
    diff = np.asarray(diff, float)
    _, i = np.unique(cl, return_inverse=True)
    s, n = np.bincount(i, diff), np.bincount(i)
    j = np.random.default_rng(0).integers(0, len(n), (B, len(n)))
    return [float(x) for x in np.percentile(s[j].sum(1) / n[j].sum(1), [2.5, 97.5])]


def summary(h, r, cl):
    return {"n": len(h), "top4": float(np.mean(h)), "random": float(np.mean(r)), "difference": float(np.mean(h) - np.mean(r)),
            "ci": boot(np.subtract(h, r), cl), "clusters": len(set(cl))}


out = {}
for split in ("dev", "test"):
    H, R, C, Q = [], [], [], collections.defaultdict(list)
    for r in rows("relevance.jsonl"):
        e = E[r["episode"]]
        b = boxes[(e["frame"], r["camera"])]
        if e["split"] != split or e["target"] < 0 or e["target"] not in b.values():
            continue
        h, p = e["target"] in [b[x] for x in r["ranked"][:4]], min(4, len(b)) / len(b)
        H.append(h); R.append(p); C.append(e["cluster"]); Q[e["id"]].append((h, p))
    out[split] = {"per_view": summary(H, R, C),
                  "per_query": summary([any(h for h, _ in v) for v in Q.values()], [1 - np.prod([1 - p for _, p in v]) for v in Q.values()],
                                       [E[i]["cluster"] for i in Q])}
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/results/x_report")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "retrieval.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
