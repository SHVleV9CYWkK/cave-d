"""Appendix figures A1–A9 for the paper (vector PDF, ACM sizes).

    .venv/bin/python scripts/paper_figures_appendix.py [--out ../paper/figures/appendix] [--B 10000]

A1 data statistics (episode mix, zones on the ground plane; coordinates only, no pixels)
A2 sensitivity (prereg-v2 §6), Track C q = 1, λ = 0.005
A3 T_max robustness, Track C q = 1
A4 how CAVE-D asks (mode mix per query) across judge quality
A5 MultiviewX vs WildTrack ROC, 4B judge, dev split (descriptive; MultiviewX failed feasibility)
A6 decision time against the number of cameras, Mac and iPhone 13 mini (E7 benchmark)
A7 exploratory scale-out to 5-7 devices at λ 0.005 / 0.05 (X2, data/results/x2_scale_trackC)
A8 A3 and A7 in one figure (the version used in the paper)
A9 placement on a shaped uplink (20 / 5 Mbit/s), per device pair (E1)

Style and constants come from paper_figures.py. Bootstrap CIs for A3 are cached in
<first summary root>/paper_appendix/tmax.csv. A5 needs data/multiviewx, which is not released; it
is skipped when that folder is missing. A7 and A8 need the X2 scale-out results (data release v1.1 and
later); they are skipped when those results are missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import paper_figures as pf  # noqa: E402  (sets rcParams)
from paper_figures import COL_W, GRID, INK, MUTED, RES, ROOT, TEXT_W, default_out, panel_title, res, xgrid, ygrid  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from cave_analysis import v2  # noqa: E402
from cave_analysis.judges import _weighted_curves, collect, op_point_w  # noqa: E402

DATA = ROOT / "data"
CACHE = RES / "paper_appendix"  # written, so not looked up
BLUE, ORANGE, VERMIL, SKY, GREEN = "#0072B2", "#E69F00", "#D55E00", "#56B4E9", "#009E73"
MODE_COLOR = {"P": "#BDBDBD", "T": "#1F3A5F", "S": VERMIL}
MODE_NAME = {"P": "score request", "T": "remote judgment (4 crops)", "S": "crop request (2 crops)"}


# ----------------------------------------------------------------------------------------------
# A1: data statistics
# ----------------------------------------------------------------------------------------------

def a1(out: Path) -> dict:
    d = DATA / "wildtrack"
    eps = pd.DataFrame([json.loads(l) for l in open(d / "episodes.jsonl", encoding="utf-8")])
    eps["kind"] = np.where(eps.target < 0, "absent", np.where(eps.distractors == 0, "unique", "distractors"))
    splits = ["train", "dev", "test"]
    tab = eps.groupby(["split", "kind"]).size().unstack(fill_value=0).reindex(splits)
    zones = json.loads((d / "zones.json").read_text())
    cand = pd.DataFrame([json.loads(l) for l in open(d / "candidates.jsonl", encoding="utf-8")])
    g = np.array([c for c in cand.ground if c is not None], dtype=float)

    fig = plt.figure(figsize=(TEXT_W, 2.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.1, 2.2], wspace=0.5)
    ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))

    kinds = [("absent", "target absent", "#BDBDBD"), ("unique", "target, no look-alike", BLUE),
             ("distractors", "target with look-alikes", SKY)]
    bottom = np.zeros(len(splits))
    for k, lab, col in kinds:
        v = tab[k].to_numpy()
        ax1.bar(splits, v, bottom=bottom, color=col, edgecolor="white", linewidth=0.8, width=0.62, label=lab)
        bottom += v
    for i, tot in enumerate(bottom):
        ax1.text(i, tot + 25, f"{int(tot)}", ha="center", va="bottom", fontsize=6.5)
    ax1.set_ylabel("episodes")
    ax1.set_ylim(0, bottom.max() * 1.55)
    ygrid(ax1)
    ax1.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.0)
    panel_title(ax1, "a", "Episodes by split")

    t = eps[(eps.split == "test") & (eps.target >= 0)]
    bins = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 4, "3–4"), (5, 9, "5–9"), (10, 99, "≥10")]
    cnt = pd.Series({lab: int(((t.distractors >= lo) & (t.distractors <= hi)).sum()) for lo, hi, lab in bins})
    ax2.bar(range(len(cnt)), cnt.values, color=SKY, edgecolor="white", linewidth=0.8, width=0.7)
    for i, v in enumerate(cnt.values):
        ax2.text(i, v + 3, str(v), ha="center", va="bottom", fontsize=6)
    ax2.set_xlabel("look-alikes")
    ax2.set_ylabel("test episodes with a target")
    ax2.set_xticks(range(len(cnt)))
    ax2.set_xticklabels(cnt.index, fontsize=6.3)
    ygrid(ax2)
    panel_title(ax2, "b", "Look-alikes, test split")

    # ground plane: zones are strips along y; draw y horizontally
    hb = ax3.hexbin(g[:, 1] / 100, g[:, 0] / 100, gridsize=(46, 10), cmap="Greys", mincnt=1, bins="log",
                    linewidths=0.2, edgecolors="white")
    cov = zones["coverage"]
    for z in zones["zones"]:
        x0, x1 = z["ymin"] / 100, z["ymax"] / 100
        ax3.axvline(x0, color=BLUE, linewidth=0.6)
        ax3.text((x0 + x1) / 2, z["xmax"] / 100 + 0.35, f"Z{z['id'] + 1}", ha="center", va="bottom", fontsize=6.5,
                 fontweight="bold", color=BLUE)
        cams = cov[str(z["id"])]
        ax3.text((x0 + x1) / 2, z["xmin"] / 100 - 0.35, str(len(cams)), ha="center", va="top", fontsize=6.5,
                 color=MUTED)
    ax3.axvline(zones["zones"][-1]["ymax"] / 100, color=BLUE, linewidth=0.6)
    ax3.set_xlim(zones["zones"][0]["ymin"] / 100, zones["zones"][-1]["ymax"] / 100)
    lo, hi = zones["zones"][0]["xmin"] / 100 - 1.2, zones["zones"][0]["xmax"] / 100 + 1.2
    ax3.set_ylim(lo, hi)
    ax3.text(-0.01, (zones["zones"][0]["xmin"] / 100 - 0.75 - lo) / (hi - lo), "cameras",
             transform=ax3.transAxes, ha="right", va="center", fontsize=6, color=MUTED)
    ax3.set_xlabel("ground position along the square (m)")
    ax3.set_ylabel("across (m)")
    ax3.set_yticks([-2, 0, 2, 4, 6, 8])
    cb = fig.colorbar(hb, ax=ax3, pad=0.01, fraction=0.03)
    cb.set_label("annotated boxes (log)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    panel_title(ax3, "c", "Zones on the ground plane")
    fig.savefig(out / "figA1_data.pdf")
    plt.close(fig)
    return {"episodes": tab.to_dict("index"), "test_distractors": cnt.to_dict(), "candidates": int(len(g)),
            "coverage": {k: len(v) for k, v in cov.items()}}


# ----------------------------------------------------------------------------------------------
# A2: sensitivity (tornado-style dot plot)
# ----------------------------------------------------------------------------------------------

SENS_LABEL = {
    "base": "Main setting (δ = 0.1, m = 4)",
    "delta0.05": "δ = 0.05", "delta0.2": "δ = 0.2", "m2": "m = 2 crops per remote judgment",
    "u_hit": "U(dispatch, right zone)", "u_wrongZone": "U(dispatch, wrong zone)",
    "u_falseDispatch": "U(dispatch, target absent)", "u_miss": "U(do nothing, target present)",
    "u_escalatePresent": "U(escalate, target present)", "u_escalateAbsent": "U(escalate, target absent)",
    "mini_fast_truth": "Device 3 faster: simulator only", "mini_fast_both": "Device 3 faster: simulator and policy's cost model",
}


def a2(out: Path, lam: float = 0.005) -> dict:
    s = pd.concat([pd.read_csv(res("v2_sensitivity") / "sensitivity.csv"),
                   pd.read_csv(res("v2_sens_mini") / "sensitivity.csv")], ignore_index=True)
    s = s[s["lambda"].round(6) == lam]
    r_runs = s[s.run.str.startswith("v2_sens_R_")]
    track_r_all_zero = bool((r_runs[r_runs.vs == "noask"]["diff"].abs() < 1e-12).all())
    s = s[(s.run.str.startswith("v2_sens_C1_")) | (s.run == "v2_trackC_q1")]
    s = s.drop_duplicates(["run", "role"])

    def key(run):
        if run == "v2_trackC_q1":
            return "base", ""
        k = run.replace("v2_sens_C1_", "")
        for sign in ("_plus", "_minus"):
            if k.endswith(sign):
                return k[: -len(sign)], "+50 %" if sign == "_plus" else "−50 %"
        return k, ""

    order = ["base", "delta0.05", "delta0.2", "m2", "u_hit", "u_wrongZone", "u_falseDispatch", "u_miss",
             "u_escalatePresent", "u_escalateAbsent", "mini_fast_truth", "mini_fast_both"]
    rows = []
    for run, g in s.groupby("run"):
        k, sign = key(run)
        for role in ("noask", "best fixed rule"):
            h = g[g.role == role]
            if len(h):
                r = h.iloc[0]
                rows.append(dict(k=k, sign=sign, role=role, diff=r["diff"], lo=r.lo, hi=r.hi, vs=r.vs,
                                 rounds=r.caved_rounds))
    t = pd.DataFrame(rows)
    if not (t.k == "base").any():  # main setting from X1
        x1 = pd.read_csv(res("v2_x1") / "x1.csv")
        x1 = x1[(x1.q == 1.0) & (x1["lambda"] == lam)]
        for role, vs in (("noask", "noask"), ("best fixed rule", "best")):
            r = x1[(x1.vs == vs) & (x1.role == "caved")].iloc[0]
            rows.append(dict(k="base", sign="", role=role, diff=r["diff"], lo=r.lo, hi=r.hi, vs=r.get("best"),
                             rounds=r.rounds))
        t = pd.DataFrame(rows)

    labels, ypos = [], {}
    y = 0
    for k in order:
        for sign in ("", "+50 %", "−50 %"):
            if ((t.k == k) & (t.sign == sign)).any():
                ypos[(k, sign)] = y
                labels.append(SENS_LABEL[k] + (f"  {sign}" if sign else ""))
                y += 1
        if k in ("base", "m2", "u_escalateAbsent"):
            y += 0.6
            labels.append(None)
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 3.0), sharey=True)
    for ax, role, letter, title in zip(axes, ["noask", "best fixed rule"], "ab",
                                       ["Our policy − no request", "Our policy − best fixed rule"]):
        tt = t[t.role == role]
        base = tt[tt.k == "base"].iloc[0]
        ax.axvspan(base.lo, base.hi, color="#EDEDED", zorder=0)
        ax.axvline(base["diff"], color=MUTED, linewidth=0.8, zorder=1)
        ax.axvline(0, color=INK, linewidth=0.6, zorder=1)
        for _, r in tt.iterrows():
            yy = ypos[(r.k, r.sign)]
            col = INK if r.k == "base" else BLUE
            ax.plot([r.lo, r.hi], [yy, yy], color=col, linewidth=1.0, zorder=2)
            ax.plot(r["diff"], yy, "o", color=col, markersize=3.6 if r.k != "base" else 4.5, zorder=3)
        ax.set_xlabel("difference in mean reward (95 % CI)")
        xgrid(ax)
        panel_title(ax, letter, title)
    ticks = sorted(ypos.values())
    names = [SENS_LABEL[k] + (f"  {s}" if s else "") for (k, s), _ in sorted(ypos.items(), key=lambda kv: kv[1])]
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(names, fontsize=6.3)
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    fig.text(0.99, -0.02, f"Controlled judge, always correct, λ = {lam:g}/s, deadline 5 s. Grey band: main setting's CI. "
             + ("Real judges: our policy never asks in any of the 15 settings, difference 0."
                if track_r_all_zero else ""), ha="right", va="top", fontsize=6, color=MUTED)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "figA2_sensitivity.pdf")
    plt.close(fig)
    return {"track_r_all_zero": track_r_all_zero,
            "rows": t.round(4).to_dict("records")}


# ----------------------------------------------------------------------------------------------
# A3: T_max robustness
# ----------------------------------------------------------------------------------------------

def _tmax_table(B: int) -> pd.DataFrame:
    f = CACHE / "tmax.csv"
    if f.exists():
        c = pd.read_csv(f)
        if (c.B == B).all():
            return c
    q = v2.load_isolated(res("v2_trackC_q1"), DATA / "wildtrack" / "episodes.jsonl")
    rows = []
    for tmax in sorted(q.tmax_s.unique()):
        for lam in (0.005, 0.05):
            ql = q[(q.tmax_s == tmax) & (q["lambda"].round(6) == lam)]
            means = ql.groupby("policy")["net"].mean()
            best = means[[p for p in pf.FIXED_RULES if p in means.index]].idxmax()
            for b, role in ((v2.NOASK, "noask"), (best, "best fixed rule"), ("reference", "reference")):
                for a_ in ("caved",) if role != "reference" else ("reference",):
                    bb = v2.NOASK if role == "reference" else b
                    r = v2.compare(ql, a_, bb, lam, tmax, B)
                    rows.append(dict(tmax=tmax, lam=lam, role=role, vs=bb if role != "best fixed rule" else best,
                                     diff=r["diff"], lo=r["lo"], hi=r["hi"], B=B))
            r = v2.compare(ql, best, v2.NOASK, lam, tmax, B)
            rows.append(dict(tmax=tmax, lam=lam, role="best fixed rule − no ask", vs=best, diff=r["diff"],
                             lo=r["lo"], hi=r["hi"], B=B))
    c = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    c.to_csv(f, index=False)
    return c


def a3(out: Path, B: int) -> dict:
    c = _tmax_table(B)
    series = [("noask", "Our policy", INK, "o", 0.0), ("reference", "Restricted optimum", BLUE, "s", -0.12),
              ("best fixed rule − no ask", "Best fixed rule", VERMIL, "^", 0.12)]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.2), sharey=True)
    tm = sorted(c.tmax.unique())
    xs = {t: i for i, t in enumerate(tm)}
    for ax, lam, letter in zip(axes, (0.005, 0.05), "ab"):
        ax.axhline(0, color=INK, linewidth=0.6)
        for role, lab, col, mk, off in series:
            d = c[(c.lam == lam) & (c.role == role)].sort_values("tmax")
            x = np.array([xs[t] for t in d.tmax]) + off
            ax.errorbar(x, d["diff"], yerr=[d["diff"] - d.lo, d.hi - d["diff"]], color=col, marker=mk,
                        markersize=3.8, linewidth=1.0, capsize=0, elinewidth=0.9, label=lab)
        ax.set_xticks(range(len(tm)))
        ax.set_xticklabels([f"{t:g}" for t in tm])
        ax.set_xlabel("deadline (s)")
        ygrid(ax)
        panel_title(ax, letter, f"λ = {lam:g}/s")
    axes[0].set_ylabel("reward minus no request\n(95 % CI)")
    axes[0].legend(loc="upper left", frameon=False, ncol=3, fontsize=6.5)
    fig.text(0.99, -0.03, "Controlled judge, always correct. Main results use a 5 s deadline. Real judges: our policy never "
             "asks at any deadline, difference 0.", ha="right", va="top", fontsize=6, color=MUTED)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "figA3_tmax.pdf")
    plt.close(fig)
    return c.round(4).to_dict("records")


# ----------------------------------------------------------------------------------------------
# A4: how CAVE-D asks
# ----------------------------------------------------------------------------------------------

def a4(out: Path) -> dict:
    runs = [("R", "v2_trackR"), ("0.5", "v2_trackC_q0.5"), ("0.75", "v2_trackC_q0.75"),
            ("0.9", "v2_trackC_q0.9"), ("0.95", "v2_trackC_q0.95"), ("0.99", "v2_trackC_q0.99"),
            ("1", "v2_trackC_q1")]
    cols = ["policy", "lambda", "tmax_s", "warmup", "n_P", "n_T", "n_S", "rounds", "timeouts"]
    rec = []
    for lab, run in runs:
        q = pd.read_csv(res(run) / "queries.csv", usecols=cols)
        q = q[(q.warmup == 0) & (q.tmax_s == 5) & q.policy.isin(["caved", "reference"])]
        g = q.groupby(["policy", "lambda"])[["n_P", "n_T", "n_S", "rounds"]].mean().reset_index()
        g["q"] = lab
        rec.append(g)
    m = pd.concat(rec, ignore_index=True)
    eq = pd.read_csv(res("v2_x1") / "x1_equivalent_judge.csv").set_index("q")

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.3), sharey=True)
    labs = [r[0] for r in runs]
    x = np.arange(len(labs))
    w = 0.38
    for ax, lam, letter in zip(axes, (0.005, 0.05), "ab"):
        for pol, dx, hatch in (("caved", -w / 2 - 0.01, None), ("reference", w / 2 + 0.01, "////")):
            d = m[(m.policy == pol) & (m["lambda"].round(6) == lam)].set_index("q").reindex(labs).fillna(0)
            bottom = np.zeros(len(labs))
            for mode in ("P", "T", "S"):
                v = d[f"n_{mode}"].to_numpy()
                ax.bar(x + dx, v, w, bottom=bottom, color=MODE_COLOR[mode], edgecolor="white", linewidth=0.6,
                       hatch=hatch)
                bottom += v
        ax.set_xticks(x)
        ax.set_xticklabels(["real\njudges"] + [f"{l}\n{eq.loc[float(l), 'fpr_unique_or_absent']:.3f}" for l in labs[1:]],
                           fontsize=6.3)
        ax.set_xlabel("evidence quality q (second line: equivalent FPR)")
        ygrid(ax)
        panel_title(ax, letter, f"λ = {lam:g}/s")
        if lam == 0.005:  # asking pays from q 0.95 on only at the low price of time
            i95 = labs.index("0.95")
            ax.axvspan(i95 - 0.5, i95 + 0.5, color="#F2F2F2", zorder=0)
    axes[0].set_ylabel("requests per query")
    handles = [plt.Rectangle((0, 0), 1, 1, color=MODE_COLOR[k], label=MODE_NAME[k]) for k in ("P", "T", "S")]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=MUTED, label="left bar: our policy"),
                plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=MUTED, hatch="////",
                              label="right bar: restricted optimum")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.1), fontsize=6.3)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "figA4_ask_mix.pdf")
    plt.close(fig)
    return m.round(3).to_dict("records")


# ----------------------------------------------------------------------------------------------
# A5: MultiviewX vs WildTrack ROC
# ----------------------------------------------------------------------------------------------

def a5(out: Path, tag: int = 4) -> dict:
    if not (DATA / "multiviewx" / f"bank_{tag}.jsonl").exists():
        print("a5 skipped: data/multiviewx is not part of the release (prepare MultiviewX yourself to redraw it)")
        return {"skipped": "data/multiviewx missing"}
    fig, ax = plt.subplots(figsize=(COL_W, 2.7))
    rec = {}
    for ds, name, col in (("multiviewx", "MultiviewX (synthetic)", ORANGE), ("wildtrack", "WildTrack (real)", BLUE)):
        rows, _, _ = collect(DATA / ds, tag, "dev")
        rows = [r for r in rows if r[6]]
        y = np.array([r[1] for r in rows], dtype=bool)
        s = np.array([r[2] for r in rows], dtype=float)
        w = np.ones(len(y))
        tpr, fpr, _, _ = _weighted_curves(y, s, w)
        tpr, fpr = np.r_[0, tpr], np.r_[0, fpr]
        au = float(np.trapezoid(tpr, fpr))
        t80, f80 = op_point_w(y, s, w)
        ax.plot(fpr, tpr, color=col, linewidth=1.3, label=f"{name}: AUROC {au:.3f}")
        ax.plot(f80, t80, "o", color=col, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        off, ha = ((-6, 8), "right") if ds == "multiviewx" else ((5, -9), "left")
        ax.annotate(f"FPR {f80:.3f}", (f80, t80), xytext=off, textcoords="offset points", fontsize=6.3, color=col,
                    ha=ha)
        rec[ds] = {"auroc": round(au, 3), "fpr_at_tpr": round(f80, 3), "tpr": round(t80, 3), "judgments": int(len(y)),
                   "targets": int(y.sum())}
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.axhline(0.8, color=MUTED, linewidth=0.5, linestyle=(0, (1, 1.5)))
    ax.text(0.98, 0.78, "TPR 0.8", ha="right", va="top", fontsize=6, color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("false-positive rate")
    ax.set_ylabel("true-positive rate")
    ax.legend(loc="lower right", frameon=False, fontsize=6.3)
    ax.set_title("Same 4B judge, development split", loc="left", fontweight="bold", pad=4)
    fig.tight_layout()
    fig.savefig(out / "figA5_multiviewx_roc.pdf")
    plt.close(fig)
    return rec



# ----------------------------------------------------------------------------------------------
# A6: decision time against the number of cameras (synthetic scenes), Mac and iPhone 13 mini
# ----------------------------------------------------------------------------------------------

def a6(out: Path) -> dict:
    src = {"Mac (M1 Pro)": ("mac.json", "#0072B2", "o"),
           "iPhone 13 mini": (next(res("e7_decide").glob("e7-decide-dev3-*.json")).name,
                              "#CC79A7", "s")}
    d7 = res("e7_decide")
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    rec = {}
    for label, (fn, col, mk) in src.items():
        rows = pd.DataFrame(json.loads((d7 / fn).read_text())["rows"])
        r = rows[rows.policy == "caved"].sort_values("cameras")
        ax.plot(r.cameras, r.median_ms, color=col, marker=mk, markersize=3.6, linewidth=1.1, label=label)
        ax.fill_between(r.cameras, r.median_ms, r.p95_ms, color=col, alpha=0.18, linewidth=0)
        rec[label] = {int(c): [round(m, 3), round(p, 3), round(mb, 1)]
                      for c, m, p, mb in zip(r.cameras, r.median_ms, r.p95_ms, r.peak_mb)}
    ax.set_xscale("log", base=2)
    ax.set_xticks([7, 16, 32, 64, 128])
    ax.set_xticklabels(["7", "16", "32", "64", "128"])
    ax.set_xlabel("cameras in the scene")
    ax.set_ylabel("time per decision (ms)")
    ax.set_ylim(0, 1.8)
    ygrid(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "figA6_decide_scale.pdf")
    plt.close(fig)
    return {"median_p95_peakmb": rec}


# ----------------------------------------------------------------------------------------------
# A7: exploratory scale-out to 5-7 devices at the time prices where asking can pay
# ----------------------------------------------------------------------------------------------

def _scale_table(B: int) -> pd.DataFrame:
    f = CACHE / "scale_x2.csv"
    if f.exists():
        c = pd.read_csv(f)
        if (c.B == B).all():
            return c
    base = res("x2_scale_trackC")
    rows = []
    for n in (4, 5, 6, 7):
        q = v2.load_isolated(base / "isolated" / f"n{n}", DATA / "wildtrack" / "episodes.jsonl")
        for lam in (0.005, 0.05):
            ql = q[(q.tmax_s == 5) & (q["lambda"].round(6) == lam)]
            means = ql.groupby("policy")["net"].mean()
            best = means[[p for p in pf.FIXED_RULES if p in means.index]].idxmax()
            for pol, name in (("caved", "our policy"), ("reference", "restricted optimum"), (best, "best fixed rule")):
                r = v2.compare(ql, pol, v2.NOASK, lam, 5, B)
                g = ql[ql.policy == pol]
                rows.append(dict(n=n, lam=lam, role=name, policy=pol, diff=r["diff"], lo=r["lo"], hi=r["hi"],
                                 net=float(means[pol]), asks=float((g["n_P"] + g["n_T"] + g["n_S"]).mean()),
                                 B=B))
    c = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    c.to_csv(f, index=False)
    return c


def a7(out: Path, B: int) -> dict:
    c = _scale_table(B)
    series = [("our policy", "Our policy", INK, "o", 0.0), ("restricted optimum", "Restricted optimum", "#0072B2", "s", -0.12),
              ("best fixed rule", "Best fixed rule", "#D55E00", "^", 0.12)]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.1), sharey=True)
    for ax, lam, letter in zip(axes, (0.005, 0.05), "ab"):
        ax.axhline(0, color=INK, linewidth=0.6)
        for role, lab, col, mk, off in series:
            d = c[(c.lam == lam) & (c.role == role)].sort_values("n")
            ax.errorbar(d.n + off, d["diff"], yerr=[d["diff"] - d.lo, d.hi - d["diff"]], color=col, marker=mk,
                        markersize=3.8, linewidth=1.0, capsize=0, elinewidth=0.9, label=lab)
        ax.set_xticks([4, 5, 6, 7])
        ax.set_xlabel("devices")
        ygrid(ax)
        panel_title(ax, letter, f"λ = {lam:g}/s")
    axes[0].set_ylabel("reward minus no request\n(95 % CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.08, 1, 1))
    fig.savefig(out / "figA7_scale.pdf")
    plt.close(fig)
    return c.round(4).to_dict("records")


# ----------------------------------------------------------------------------------------------
# A8: A3 (deadline) and A7 (devices) in one figure, two rows, so the sensitivity section has one float
# ----------------------------------------------------------------------------------------------

def a8(out: Path, B: int) -> dict:
    tm = _tmax_table(B)
    sc = _scale_table(B)
    tm_roles = {"noask": "our policy", "reference": "restricted optimum", "best fixed rule − no ask": "best fixed rule"}
    tm = tm[tm.role.isin(tm_roles)].assign(role=lambda d: d.role.map(tm_roles))
    series = [("our policy", "Our policy", INK, "o", 0.0),
              ("restricted optimum", "Restricted optimum", "#0072B2", "s", -0.12),
              ("best fixed rule", "Best fixed rule", "#D55E00", "^", 0.12)]
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_W, 3.9), sharey=True)
    rows = [(tm, "tmax", "deadline (s)", sorted(tm.tmax.unique()), "Deadline, 4 devices"),
            (sc, "n", "devices", [4, 5, 6, 7], "Devices, deadline 5 s")]
    letters = iter("abcd")
    for r, (d0, key, xlab, xs, rowlab) in enumerate(rows):
        pos = {v: i for i, v in enumerate(xs)}
        for c, lam in enumerate((0.005, 0.05)):
            ax = axes[r, c]
            ax.axhline(0, color=INK, linewidth=0.6)
            for role, lab, col, mk, off in series:
                d = d0[(d0.lam == lam) & (d0.role == role)].sort_values(key)
                x = np.array([pos[v] for v in d[key]]) + off
                ax.errorbar(x, d["diff"], yerr=[d["diff"] - d.lo, d.hi - d["diff"]], color=col, marker=mk,
                            markersize=3.8, linewidth=1.0, capsize=0, elinewidth=0.9, label=lab)
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([f"{v:g}" for v in xs])
            ax.set_xlabel(xlab)
            ygrid(ax)
            panel_title(ax, next(letters), f"{rowlab}, λ = {lam:g}/s")
        axes[r, 0].set_ylabel("reward minus no request\n(95 % CI)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(h_pad=1.0, w_pad=1.2, rect=(0, 0.045, 1, 1))
    fig.savefig(out / "figA3_tmax_scale.pdf")
    plt.close(fig)
    return {"tmax": tm.round(4).to_dict("records"), "scale": sc.round(4).to_dict("records")}


# ----------------------------------------------------------------------------------------------
# A9: placement on a slower network, per ordered device pair
# ----------------------------------------------------------------------------------------------

def a9(out: Path) -> dict:
    d = pd.read_csv(res("e1") / "p1_placement_by_network.csv")
    short = {0: "Mac", 1: "iPad", 2: "Air", 3: "mini"}
    p = d.pivot_table(index=["owner", "asker"], columns="condition", values="S2_ms") / 1000
    t4 = d[d.condition == "base"].set_index(["owner", "asker"]).T4_base_ms / 1000
    p = p.join(t4.rename("T4")).sort_index()
    nets = [("base", "unshaped", "#0072B2", "o", -0.22), ("ul20", "20 Mbit/s", "#009E73", "s", 0.0),
            ("ul5", "5 Mbit/s", "#D55E00", "^", 0.22)]
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    x = np.arange(len(p))
    for i, v in enumerate(p.T4):
        ax.plot([i - 0.38, i + 0.38], [v, v], color=INK, linewidth=1.3, zorder=2,
                label="remote judgment" if i == 0 else None)
    for col, lab, c, mk, off in nets:
        ax.scatter(x + off, p[col], s=12, color=c, marker=mk, linewidths=0, zorder=3,
                   label=f"crop request, {lab}")
    for b in range(1, 4):
        ax.axvline(3 * b - 0.5, color=GRID, linewidth=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([short[int(a)] for _, a in p.index], fontsize=6.2)
    for b in range(4):
        ax.text(3 * b + 1, -0.24, f"owner {short[b]}", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=6.3, color=MUTED)
    ax.set_xlim(-0.6, len(p) - 0.4)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("median completion time (s)")
    ax.text(-0.11, -0.085, "asker", transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color=MUTED)
    ygrid(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, frameon=False, fontsize=6.0,
              handletextpad=0.4, handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "figA9_network.pdf")
    plt.close(fig)
    ch = pd.DataFrame({k: (p[k] / p["base"] - 1) * 100 for k in ("ul20", "ul5")})
    return {
        "crop_faster_pairs": {c: int((p[c] < p.T4).sum()) for c in ("base", "ul20", "ul5")},
        "change_pct_median": {k: round(float(ch[k].median()), 1) for k in ch},
        "change_pct_max_abs": {k: round(float(ch[k].abs().max()), 1) for k in ch},
        "pairs": int(len(p)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=default_out("appendix"))
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    funcs = {"a1": lambda: a1(a.out), "a2": lambda: a2(a.out), "a3": lambda: a3(a.out, a.B),
             "a4": lambda: a4(a.out), "a5": lambda: a5(a.out), "a6": lambda: a6(a.out),
             "a7": lambda: a7(a.out, a.B), "a8": lambda: a8(a.out, a.B),
             "a9": lambda: a9(a.out)}
    f = a.out / "figure_numbers.json"
    record = json.loads(f.read_text()) if f.exists() else {}
    for k in a.only or funcs:
        try:
            record[k] = funcs[k]()
        except FileNotFoundError as e:
            print(k, "skipped (input missing:", e, ")", flush=True)
            continue
        print(k, "done", flush=True)
    f.write_text(json.dumps(record, indent=1, default=float))


if __name__ == "__main__":
    main()
