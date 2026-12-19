"""Sensitivity summary (prereg.md v2 §6, descriptive / appendix; never used for B1–B3).

For each result folder (configs/v2_sens_*.json, or a main config for comparison), T_max 5 s, every λ:
CAVE-D − no-ask, − caved_bytes, − caved_tokens, − reference, − best fixed rule (the policy with the
highest mean net at that λ among those that are neither `caved*`, `reference` nor no-ask: fixed rules,
their deadline-aware variants and, in Track R, the text baseline). No-ask commits the prior-optimal
action under the folder's own utility matrix (config.json `utility`, default T1), so the ±50 % runs
compare against their own no-ask. Paired cluster bootstrap as in v2.compare (B = 10 000 by default).
Run from the repository root:
  PYTHONPATH=analysis .venv/bin/python scripts/v2_sensitivity.py --out data/results/v2_sensitivity data/results/v2_sens_*
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from cave_analysis import v2                                  # noqa: E402
from cave_analysis.common import read_jsonl, t1_utility       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="+")
ap.add_argument("--episodes", default="data/wildtrack/episodes.jsonl")
ap.add_argument("--tmax", type=float, default=5)
ap.add_argument("--B", type=int, default=10_000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
eps = read_jsonl(a.episodes)
prior = np.asarray(eps[0]["prior"])
K = len(prior) - 1
COLS = ["policy", "lambda", "tmax_s", "seed", "episode", "asker", "cluster", "truth", "net", "rounds", "warmup"]

rows = []
for d in map(pathlib.Path, a.results):
    cfg = json.loads((d / "config.json").read_text())
    U = t1_utility(K, cfg.get("utility"))
    a0 = int(np.argmax(U @ prior))
    q = pd.read_csv(d / "queries.csv", usecols=lambda c: c in COLS)
    q = q[(q["warmup"] == 0) & (q["tmax_s"] == a.tmax)]
    na = q[q["policy"] == "caved"].copy()
    na["policy"], na["net"], na["rounds"] = v2.NOASK, U[a0, na["truth"].astype(int)], 0
    q = pd.concat([q, na], ignore_index=True)
    for lam in sorted(q["lambda"].unique()):
        ql = q[q["lambda"].round(6) == round(lam, 6)]
        means = ql.groupby("policy")["net"].mean()
        fixed = [p for p in means.index if not p.startswith("caved") and p not in ("reference", v2.NOASK)]
        best = means[fixed].idxmax()
        for b in (v2.NOASK, "caved_bytes", "caved_tokens", "reference", best):
            r = v2.compare(ql, "caved", b, lam, a.tmax, a.B)
            rows.append({"run": d.name, "lambda": lam, "vs": b, "role": "best fixed rule" if b == best else b,
                         "diff": r["diff"], "lo": r["lo"], "hi": r["hi"], "n_clusters": r["n_clusters"],
                         "caved_net": means["caved"], "caved_rounds": ql[ql["policy"] == "caved"]["rounds"].mean(),
                         "noask_action": int(a0)})
    print(d.name, "done", flush=True)

df = pd.DataFrame(rows)
out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "sensitivity.csv", index=False)
piv = df.assign(cell=df.apply(lambda r: f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]", axis=1))
lines = ["# Sensitivity (prereg-v2 §6; descriptive, appendix)", "",
         f"T_max {a.tmax:g} s; CAVE-D minus the named policy; 95 % paired cluster-bootstrap CI (B = {a.B}).", ""]
for run, g in piv.groupby("run", sort=False):
    lines += [f"## {run}", "", "| λ | CAVE-D net | rounds | − no-ask | − bytes | − tokens | − reference | − best fixed rule |",
              "|---|---|---|---|---|---|---|---|"]
    for lam, h in g.groupby("lambda"):
        c = {r["role"]: r["cell"] for _, r in h.iterrows()}
        bf = h[h["role"] == "best fixed rule"]["vs"].iloc[0]
        lines.append(f"| {lam:g} | {h['caved_net'].iloc[0]:.3f} | {h['caved_rounds'].iloc[0]:.2f} | {c.get(v2.NOASK, '')} | "
                     f"{c.get('caved_bytes', '')} | {c.get('caved_tokens', '')} | {c.get('reference', '')} | "
                     f"{c.get('best fixed rule', '')} ({bf}) |")
    lines.append("")
(out / "report.md").write_text("\n".join(lines), encoding="utf-8")
print(f"→ {out}/report.md, sensitivity.csv")
