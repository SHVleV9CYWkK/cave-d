"""X1: where the evidence-quality threshold lies (descriptive; added 2026-12-19 after the test results,
changes no confirmatory result). Track C at q 0.5 / 0.75 / 0.9 / 0.95 / 0.99 / 1, T_max 5 s, λ 0.005 and 0.05:
caved / reference / best fixed rule − no-ask (v2.qstar, as in the registered q* report), plus caved − caved_bytes
and caved − best fixed rule (paired cluster bootstrap, v2.compare). Best fixed rule: the policy with the highest
mean net at that λ and q that is neither caved*, reference nor no-ask (as v2.qstar and v2_sensitivity.py pick it).

Each q is also expressed as the judge it amounts to on test: a fraction q of the top-4 judgments is replaced by a
perfect identity judge, the rest are the model's own plain answers, so FPR(q) = (1 − q)·FPR and
1 − TPR(q) = (1 − q)·(1 − TPR), with FPR / TPR the plain rates of the device's model on the test leaderboard
(data/results/v2_judges/judges.json); reported as the mean over the four devices (models from world.json).

Run from the repository root:
  PYTHONPATH=analysis .venv/bin/python scripts/v2_x1_threshold.py --out data/results/v2_x1 \
    0.5=data/results/v2_trackC_q0.5 0.75=... 1=data/results/v2_trackC_q1
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from cave_analysis import v2                                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("tracks", nargs="+", help="q=results_dir")
ap.add_argument("--episodes", default="data/wildtrack/episodes.jsonl")
ap.add_argument("--world", default="data/wildtrack/world.json")
ap.add_argument("--judges", default="data/results/v2_judges/judges.json")
ap.add_argument("--lambdas", type=float, nargs="+", default=[0.005, 0.05])
ap.add_argument("--tmax", type=float, default=5)
ap.add_argument("--B", type=int, default=10_000)
ap.add_argument("--out", required=True)
a = ap.parse_args()

tracks = {float(k): v2.load_isolated(pathlib.Path(v), pathlib.Path(a.episodes))
          for k, v in (x.split("=", 1) for x in a.tracks)}
qs = v2.qstar(tracks, lambdas=tuple(a.lambdas), tmax=a.tmax, B=a.B)
rows = [dict(r, vs=v2.NOASK) for r in qs["rows"]]
for qv, d in sorted(tracks.items()):
    for lam in a.lambdas:
        best = next(r["comparison"].split(" - ")[0] for r in qs["rows"]
                    if r["q"] == qv and r["lambda"] == lam and r["role"] == "best fixed rule")
        for b, role in (("caved_bytes", "caved_bytes"), (best, "best fixed rule")):
            r = v2.compare(d, "caved", b, lam, a.tmax, a.B)
            rows.append(dict(r, q=qv, role="caved", vs=role, best=best))
df = pd.DataFrame(rows)
df["best"] = df.apply(lambda r: r["comparison"].split(" - ")[0] if r["role"] == "best fixed rule" else r.get("best"), axis=1)

# equivalent judge on test
J = json.loads(pathlib.Path(a.judges).read_text())["models"]
models = [str(dv["model"]) for dv in json.loads(pathlib.Path(a.world).read_text())["devices"]]
eq = []
for qv in sorted(tracks):
    e = {"q": qv}
    for sub in ("all", "unique_or_absent"):
        e[f"fpr_{sub}"] = float(np.mean([(1 - qv) * J[m][sub]["fpr_plain"] for m in models]))
        e[f"tpr_{sub}"] = float(np.mean([1 - (1 - qv) * (1 - J[m][sub]["tpr_plain"]) for m in models]))
    eq.append(e)
eq = pd.DataFrame(eq)

out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "x1.csv", index=False)
eq.to_csv(out / "x1_equivalent_judge.csv", index=False)
(out / "q_star.json").write_text(json.dumps(qs["q_star"], indent=1) + "\n")


def cell(r):
    return f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


lines = ["# X1: evidence-quality threshold (descriptive)", "",
         f"Track C, T_max {a.tmax:g} s; 95 % paired cluster-bootstrap CI (B = {a.B}). q* (smallest q with caved − no-ask "
         f"CI above 0): {json.dumps(qs['q_star'])}", ""]
for lam in a.lambdas:
    lines += [f"## λ {lam:g}", "",
              "| q | equiv. FPR / TPR (all; u-or-a) | caved rounds | caved − no-ask | reference − no-ask | best fixed − no-ask | "
              "caved − caved_bytes | caved − best fixed |", "|---|---|---|---|---|---|---|---|"]
    for qv in sorted(tracks):
        g = df[(df["q"] == qv) & (df["lambda"] == lam)]
        c = {(r["role"], r["vs"]): r for _, r in g.iterrows()}
        e = eq[eq["q"] == qv].iloc[0]
        best = c[("best fixed rule", v2.NOASK)]["best"]
        lines.append(f"| {qv:g} | {e['fpr_all']:.3f} / {e['tpr_all']:.3f}; {e['fpr_unique_or_absent']:.3f} / "
                     f"{e['tpr_unique_or_absent']:.3f} | {c[('caved', v2.NOASK)]['rounds']:.2f} | {cell(c[('caved', v2.NOASK)])} | "
                     f"{cell(c[('reference', v2.NOASK)])} | {cell(c[('best fixed rule', v2.NOASK)])} ({best}) | "
                     f"{cell(c[('caved', 'caved_bytes')])} | {cell(c[('caved', 'best fixed rule')])} |")
    lines.append("")
(out / "report.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps(qs["q_star"]), f"→ {out}/report.md")
