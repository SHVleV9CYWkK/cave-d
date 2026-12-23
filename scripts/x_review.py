"""Follow-up numbers quoted in the paper (post hoc, 2026-12-23; docs/records/v2_runs.md section 13).

Existing runs and device logs only. Nothing here changes a confirmatory result. Run from the repository root (seconds):
  PYTHONPATH=analysis .venv/bin/python scripts/x_review.py [--runs data/results] [--out data/results/x_report]   → OUT/review.json
Parts: person   intervals with the test clusters grouped by person instead of person × time block
       price    contrasts at every price of time up to 0.05 with a perfect judge
       late     which owners' remote judgments arrive in time under the rule that asks every owner
       crops    bytes of a two-crop request on the devices
       pyes     P(yes) on the devices against the judgment record
       cover    judgments in each bank per split
"""
import argparse
import collections
import glob
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from cave_analysis import stats, v2                             # noqa: E402
from cave_analysis.common import read_jsonl, t1_utility         # noqa: E402

D, R = pathlib.Path("data/wildtrack"), pathlib.Path(os.environ.get("CAVE_X_RUNS", "data/results"))
COLS = ["policy", "lambda", "tmax_s", "seed", "episode", "asker", "cluster", "truth", "net", "warmup"]
rows = lambda p: map(json.loads, open(p, encoding="utf-8"))


def table(run, lams):
    """One mean net value per (λ, cluster, episode, asker, policy) at T_max 5 s, with the no-ask rows added."""
    q = pd.read_csv(R / run / "queries.csv", usecols=COLS, engine="pyarrow")
    q = q[(q["warmup"] == 0) & (q["tmax_s"] == 5) & q["lambda"].round(6).isin(lams)]
    prior = np.asarray(read_jsonl(D / "episodes.jsonl")[0]["prior"])
    U = t1_utility(len(prior) - 1)
    na = q[q["policy"] == "caved"].copy()
    na["policy"], na["net"] = v2.NOASK, U[int(np.argmax(U @ prior)), na["truth"].astype(int)]
    p = pd.concat([q, na]).groupby(["lambda", "cluster", "episode", "asker", "policy"])["net"].mean().reset_index()
    p["pair"] = p["episode"].astype(str) + "|" + p["asker"].astype(str)
    return p


def contrast(p, lam, a, b, person=False):
    s = p[(p["lambda"].round(6) == lam) & p["policy"].isin([a, b])]
    if person:
        s = s.assign(cluster=s["cluster"].str.split("-").str[0])
    r = stats.paired_cluster_bootstrap(s, a, b, B=10_000, pair_on=("cluster", "pair"))
    return {k: r[k] for k in ("diff", "lo", "hi", "n_clusters")}


def best_fixed(p, lam):
    m = p[p["lambda"].round(6) == lam].groupby("policy")["net"].mean()
    return m[[x for x in m.index if not x.startswith("caved") and x not in ("reference", v2.NOASK)]].idxmax()


def quality(q):
    """person part for one evidence quality; the price part comes with q = 1."""
    lams = (0.005, 0.01, 0.02, 0.05) if q == "1" else (0.005, 0.05)
    p = table(f"v2_trackC_q{q}", lams)
    out = {"person": [], "price": []}
    for lam in (0.005, 0.05):
        best = best_fixed(p, lam)
        for a, b in (("caved", v2.NOASK), ("reference", v2.NOASK), (best, v2.NOASK), ("caved", "caved_bytes"), ("caved", "always_think")):
            c, g = contrast(p, lam, a, b), contrast(p, lam, a, b, True)
            sign = lambda r: int(r["lo"] > 0) - int(r["hi"] < 0)
            out["person"].append({"q": q, "lambda": lam, "a": a, "b": b, "cluster": c, "person": g, "same_verdict": sign(c) == sign(g)})
    if q == "1":
        for lam in lams:
            for a, b in (("caved", v2.NOASK), ("caved", "caved_bytes"), ("caved", "always_think"), ("always_think", "always_think_dl"), ("caved", "always_think_dl")):
                out["price"].append({"lambda": lam, "a": a, "b": b, **contrast(p, lam, a, b)})
    return out


def late(_):
    q = pd.read_csv(R / "v2_trackC_q1/asks.csv", usecols=["policy", "lambda", "tmax_s", "owner", "timeout"], engine="pyarrow")
    q = q[(q["policy"] == "always_think") & (q["lambda"].round(6) == 0.005) & (q["tmax_s"] == 5)]
    return {"late": {str(o): {"requests": int(len(g)), "in_time": float((g["timeout"] == 0).mean())} for o, g in q.groupby("owner")}}


def devices(_):
    """crops and pyes, both from the device logs."""
    two = [r["bytes"] for f in glob.glob("data/runs/*-E1-P1-base-*/dev*.jsonl") for line in open(f, encoding="utf-8")
           if '"type":"serve"' in line for r in [json.loads(line)] if r.get("kind") == "S" and r.get("n") == 2]
    model = {d["id"]: d["model"] for d in json.load(open(D / "world.json"))["devices"]}
    rec = {m: {(r["crop"], r["qk"]): r["pyes"] for r in rows(D / f"bank_{m}.jsonl")} for m in set(model.values())}
    d = collections.defaultdict(list)
    for f in glob.glob("data/runs/2026121[89]-E6-always_think-*/dev*.jsonl") + glob.glob("data/runs/2026121[89]-E6-fastest-*/dev*.jsonl"):
        buf = []
        for line in open(f, encoding="utf-8"):
            if '"type":"judgment"' in line:
                buf.append(json.loads(line))
            elif '"type":"serve"' in line:
                r = json.loads(line)
                for j in buf[-r["n"]:] if r["kind"] == "T" and len(buf) >= r["n"] else []:
                    a = rec[model[r["dev"]]].get((f"{r['frame']}_{r['cam']}_{j['cand']}", r["qk"]))
                    if a is not None and a >= 0 and j["pyes"] >= 0:
                        d[r["dev"]].append((a, j["pyes"]))
                buf = []
            elif '"type":"ask_local"' in line:
                buf = []
    py = {}
    for k in sorted(d):
        x = np.asarray(d[k])
        e = np.abs(x[:, 0] - x[:, 1])
        py[str(k)] = {"n": len(x), "corr": float(np.corrcoef(x.T)[0, 1]), "median_abs": float(np.median(e)), "p95_abs": float(np.quantile(e, .95))}
    return {"crops": {"n": len(two), "median_bytes": float(np.median(two)), "p5": float(np.quantile(two, .05)), "p95": float(np.quantile(two, .95))}, "pyes": py}


def cover(_):
    eps = {e["id"]: e for e in rows(D / "episodes.jsonl")}
    need = collections.defaultdict(set)
    for r in rows(D / "relevance.jsonl"):
        e = eps[r["episode"]]
        need[e["split"]] |= {(f"{e['frame']}_{r['camera']}_{c}", e["qk"]) for c in r["ranked"][:4]}
    out = {}
    for t in (2, 4, 8, 216, 230, 105, 115, 170):
        have = {(r["crop"], r["qk"]) for r in rows(D / f"bank_{t}.jsonl")}
        out[str(t)] = {s: [len(n & have), len(n)] for s, n in need.items()}
    test = [e for e in eps.values() if e["split"] == "test"]
    return {"cover": out, "test_people": len({e["cluster"].split("-")[0] for e in test}), "test_clusters": len({e["cluster"] for e in test})}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--out", default="data/results/x_report")
    a = ap.parse_args()
    if a.runs:
        os.environ["CAVE_X_RUNS"] = a.runs                       # read by the worker processes at import
    out = {"person": [], "price": []}
    with ProcessPoolExecutor(6) as ex:
        qs = [ex.submit(quality, q) for q in ("1", "0.99", "0.95", "0.9", "0.75", "0.5")]
        rest = [ex.submit(f, None) for f in (late, devices, cover)]
        for f in qs:
            for k, v in f.result().items():
                out[k] += v
        for f in rest:
            out |= f.result()
    O = pathlib.Path(a.out)
    O.mkdir(parents=True, exist_ok=True)
    (O / "review.json").write_text(json.dumps(out, indent=1) + "\n")
    print("person: same verdict in", sum(r["same_verdict"] for r in out["person"]), "of", len(out["person"]))
    print(json.dumps({k: v for k, v in out.items() if k != "person"}, indent=1))
