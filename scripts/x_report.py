"""Reports of the exploratory analyses X3–X7 (docs/records/exploratory_x3_x7.md; post hoc, never used for B1–B3).

Run from the repository root:
  PYTHONPATH=analysis .venv/bin/python scripts/x_report.py x3 x4 x5 x6 x7 [--runs data/results] [--out data/results/x_report]
--runs is the folder that holds the simulator runs (one folder per config).
Writes <out>/<x>.csv and <out>/<x>.md. A missing run is listed as missing, never skipped silently.
"""
import argparse
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from cave_analysis import judges, stats, v2                     # noqa: E402
from cave_analysis.common import read_jsonl, t1_utility         # noqa: E402

R, D = pathlib.Path(os.environ.get("CAVE_X_RUNS", "data/results")), pathlib.Path("data/wildtrack")
LAM = (0.005, 0.05)
ROLES = ("caved", "reference", "best fixed rule")
COLS = ["policy", "lambda", "tmax_s", "seed", "episode", "asker", "cluster", "truth", "net", "rounds", "warmup"]
cell = lambda r: f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


def isolated(run: str) -> list[dict]:
    """caved / reference / best fixed rule − no-ask and caved − caved_bytes at both λ, T_max 5 s."""
    d = R / run
    if not (d / "run_meta.json").exists():
        return [{"run": run, "missing": True}]
    prior = np.asarray(read_jsonl(D / "episodes.jsonl")[0]["prior"])
    U = t1_utility(len(prior) - 1, json.loads((d / "config.json").read_text()).get("utility"))
    a0 = int(np.argmax(U @ prior))
    q = pd.read_csv(d / "queries.csv", usecols=lambda c: c in COLS)
    q = q[(q["warmup"] == 0) & (q["tmax_s"] == 5)]
    rows = []
    for lam in LAM:
        s = q[q["lambda"].round(6) == lam]
        na = s[s["policy"] == "caved"].copy()
        na["policy"], na["net"], na["rounds"] = v2.NOASK, U[a0, na["truth"].astype(int)], 0
        s = pd.concat([s, na], ignore_index=True)
        mean = s.groupby("policy")["net"].mean()
        best = mean[[p for p in mean.index if not p.startswith("caved") and p not in ("reference", v2.NOASK)]].idxmax()
        for role, a, b in (("caved", "caved", v2.NOASK), ("reference", "reference", v2.NOASK),
                           ("best fixed rule", best, v2.NOASK), ("caved - caved_bytes", "caved", "caved_bytes")):
            r = v2.compare(s, a, b, lam, 5, 10_000)
            rows.append({"run": run, "missing": False, "lambda": lam, "role": role, "policy": a, "net": mean[a], "noask": mean[v2.NOASK],
                         "noask_action": a0, "rounds": s[s["policy"] == a]["rounds"].mean(), "pays": bool(r["lo"] > 0),
                         **{k: r[k] for k in ("diff", "lo", "hi", "n_clusters", "n")}})
    return rows


def table(runs: dict[str, dict]) -> pd.DataFrame:
    with ProcessPoolExecutor(6) as ex:
        out = pd.DataFrame([dict(x, **runs[x["run"]]) for rows in ex.map(isolated, runs) for x in rows])
    return out


def md(df, keys, title, note):
    miss = sorted(df[df["missing"]]["run"].unique())
    L = [f"# {title}", "", "Exploratory, post hoc. " + note, "", f"Missing runs: {', '.join(miss) or 'none'}", ""]
    df = df[~df["missing"]]
    for lam in LAM:
        cols = list(ROLES) + ["caved - caved_bytes"]
        L += [f"## λ {lam:g}", "", "| " + " | ".join(keys + ["caved rounds"] + [c if "bytes" in c else f"{c} − no-ask" for c in cols]) + " |",
              "|" + "---|" * (len(keys) + 1 + len(cols))]
        for k, g in df[df["lambda"] == lam].groupby(keys, sort=False):
            c = {r["role"]: r for _, r in g.iterrows()}
            L.append("| " + " | ".join([str(x) for x in (k if isinstance(k, tuple) else (k,))] + [f"{c['caved']['rounds']:.2f}"]
                                       + [cell(c[x]) + (" **pays**" if x in ROLES and c[x]["pays"] else "")
                                          + (f" ({c[x]['policy']})" if x == "best fixed rule" else "") for x in cols]) + " |")
        L.append("")
    return L, df


def first(df, by, x, pick):
    L = ["## Where asking pays", "", "| λ | " + " | ".join(by + list(ROLES)) + " |", "|" + "---|" * (1 + len(by) + len(ROLES))]
    for lam in LAM:
        for k, g in df[df["lambda"] == lam].groupby(by or (lambda _: 0), sort=False):
            v = []
            for role in ROLES:
                p = g[(g["role"] == role) & g["pays"]][x]
                v.append("none" if p.empty else f"{pick(p):g}")
            L.append(f"| {lam:g} | " + " | ".join([str(i) for i in (k if isinstance(k, tuple) else (k,))][:len(by)] + v) + " |")
    return L + [""]


def x3():
    df = table({f"x3_attr_q{q}": {"q": float(q)} for q in ("0.5", "0.75", "0.9", "0.95", "0.99", "1")})
    L, ok = md(df, ["q"], "X3: perfect judge that only knows the description", "Compare with data/results/v2_x1/report.md.")
    return df, L + first(ok, [], "q", min) + ["Entries are the smallest q."]


def x4():
    df = table({f"x4_t{t}_f{f}": {"TPR": float(t), "FPR": float(f)} for t in ("0.8", "0.9", "0.985") for f in ("0.005", "0.01", "0.02", "0.05", "0.1")})
    L, ok = md(df, ["TPR", "FPR"], "X4: TPR and FPR varied separately", "Synthetic judge, independent errors, identity truth.")
    return df, L + first(ok, ["TPR"], "FPR", max) + ["Entries are the largest FPR."]


def x5():
    v = [p.stem.removeprefix("v2_sens_C1_u_") for p in sorted(pathlib.Path("configs").glob("v2_sens_C1_u_*.json"))]
    runs = {f"v2_trackC_q{q}": {"variant": "base", "q": float(q)} for q in ("0.9", "0.95", "0.99", "1")}
    for u in v:
        runs |= {f"x5_u_{u}_q{q}": {"variant": u, "q": float(q)} for q in ("0.9", "0.95", "0.99")} | {f"v2_sens_C1_u_{u}": {"variant": u, "q": 1.0}}
    df = table(runs)
    L, ok = md(df, ["variant", "q"], "X5: the threshold under other utilities", "No-ask is each variant's own prior-optimal action.")
    return df, L + first(ok, ["variant"], "q", min) + ["Entries are the smallest q on 0.9 / 0.95 / 0.99 / 1."]


def x6():
    d, K = R / "x6_state_trackC", ["asker_set", "rate_per_s", "seed", "query", "asker", "episode"]
    if not (d / "run_meta.json").exists():
        return pd.DataFrame(), ["# X6", "", "Missing run: x6_state_trackC"]
    q = pd.read_csv(d / "queries.csv", usecols=K + ["policy", "lambda", "info", "cluster", "warmup", "net", "rounds", "timeouts"])
    q["asker_set"] = q["asker_set"].astype(str)
    old = pd.read_csv(R / "v2_e3_trackC/queries.csv", usecols=K + ["policy", "lambda", "info", "net", "warmup"])
    old = old[old["policy"] == "caved"].assign(asker_set=lambda x: x["asker_set"].astype(str))
    m = old.merge(q[(q["policy"] == "caved") & (q["lambda"] == 0.05)], on=K + ["info", "warmup"], how="left", suffixes=("_old", ""))
    same = bool(m["net"].notna().all() and np.allclose(m["net"], m["net_old"], atol=1e-9))
    q = q[q["warmup"] == 0]
    q["arm"], q["pair"] = q["policy"] + "/" + q["info"], q[["seed", "query", "asker"]].astype(str).agg("|".join, axis=1)
    rows = []
    for (s, r, lam), g in q.groupby(["asker_set", "rate_per_s", "lambda"]):
        for a, b in (("caved/piggyback", "caved/none"), ("caved/oracle", "caved/none"), ("caved/piggyback", "caved_static/piggyback")):
            c = stats.paired_cluster_bootstrap(g[["cluster", "pair", "arm", "net"]].rename(columns={"arm": "policy"}), a, b, B=2_000, pair_on=("cluster", "pair"))
            rows.append({"askers": s, "rate": r, "lambda": lam, "contrast": f"{a} - {b}", "net_a": g[g["arm"] == a]["net"].mean(),
                         "rounds_a": g[g["arm"] == a]["rounds"].mean(), **{k: c[k] for k in ("diff", "lo", "hi", "n", "n_clusters")}})
    df = pd.DataFrame(rows)
    fmt = lambda r: f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]" + (" *" if r["lo"] > 0 or r["hi"] < 0 else "")
    L = ["# X6: live device state under load", "", "Exploratory, post hoc. Track C q = 1. * marks an interval that excludes 0.", "",
         f"caved at λ 0.05 and rates 0.1–0.5 reproduces v2_e3_trackC: {same}", ""]
    for c, g in df.groupby("contrast", sort=False):
        L += [f"## {c}", "", "| askers | rate | λ 0.005 | λ 0.05 |", "|---|---|---|---|"]
        for (s, r), h in g.groupby(["askers", "rate"]):
            L.append(f"| {s} | {r:g} | " + " | ".join(fmt(h[h["lambda"] == l].iloc[0]) for l in LAM) + " |")
        L += ["", f"Intervals above 0: {(g['lo'] > 0).sum()}, below 0: {(g['hi'] < 0).sum()}, of {len(g)}.", ""]
    return df, L


def _x7(job):
    kind, tag = job
    rows, _, n = judges.collect(D, tag, "test")
    if kind == "clip":
        rel = {(r["episode"], r["camera"]): r["rel"][:4] for r in read_jsonl(D / "relevance.jsonl")}
        eps = [e for e in read_jsonl(D / "episodes.jsonl") if e["split"] == "test"]
        order = {}
        for r in read_jsonl(D / "relevance.jsonl"):
            order.setdefault(r["episode"], []).append(r["camera"])
        s = [x for e in eps for cam in order[e["id"]] for x in rel[(e["id"], cam)]]
        assert len(s) == len(rows)
        rows = [(i, t, float(x), False, False, np.nan, u) for (i, t, *_, u), x in zip(rows, s)]
    out = []
    for sub in ("unique_or_absent", "all"):
        r = [x for x in rows if sub == "all" or x[6]]
        e = judges.evaluate(r, n)
        y, sc, w = np.array([x[1] for x in r], bool), np.array([x[2] for x in r], float), np.ones(len(r))
        tpr, fpr, _, _ = judges._weighted_curves(y, sc, w)
        out.append({"judge": "MobileCLIP-S2 similarity" if kind == "clip" else str(tag), "subset": sub, "auroc": e["auroc"], "auroc_lo": e["auroc_ci"][0],
                    "auroc_hi": e["auroc_ci"][1], "fpr80_lo": e["fpr_at_tpr_ci"][0], "fpr80_hi": e["fpr_at_tpr_ci"][1],
                    **{f"fpr@{t}": judges.op_point_w(y, sc, w, t)[1] for t in (0.8, 0.9, 0.95, 0.985)},
                    "tpr@fpr0.02": float(tpr[fpr <= 0.02].max()) if (fpr <= 0.02).any() else 0.0})
    return out


def x7():
    with ProcessPoolExecutor(6) as ex:
        df = pd.DataFrame([x for r in ex.map(_x7, [("clip", 4)] + [("vlm", t) for t in (2, 4, 8, 216, 230, 105, 115, 170)]) for x in r])
    L = ["# X7: the retrieval score as a judge, and every judge at other operating points", "",
         "Exploratory, post hoc. Test split, top-4 crops, identity truth. The MobileCLIP score also chose the top-4 crops.", "",
         "| judge | subset | AUROC [CI] | FPR at TPR ≥ 0.8 [CI] | ≥ 0.9 | ≥ 0.95 | ≥ 0.985 | TPR at FPR ≤ 0.02 |", "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r['judge']} | {r['subset']} | {r['auroc']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}] | {r['fpr@0.8']:.3f} [{r['fpr80_lo']:.3f}, "
                 f"{r['fpr80_hi']:.3f}] | {r['fpr@0.9']:.3f} | {r['fpr@0.95']:.3f} | {r['fpr@0.985']:.3f} | {r['tpr@fpr0.02']:.3f} |")
    return df, L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="+", choices=["x3", "x4", "x5", "x6", "x7"])
    ap.add_argument("--runs", default=str(R))
    ap.add_argument("--out", default="data/results/x_report")
    a = ap.parse_args()
    os.environ["CAVE_X_RUNS"] = a.runs           # read by the worker processes
    R = pathlib.Path(a.runs)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for w in a.which:
        df, lines = globals()[w]()
        df.to_csv(out / f"{w}.csv", index=False)
        (out / f"{w}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"→ {out}/{w}.md")
