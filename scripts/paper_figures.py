"""Data figures 3-7 of the paper (vector PDF, ACM sizes).

Reads result tables already on disk and writes vector PDFs. Colours follow Figures 1 and 2
(Okabe-Ito; one colour per device). Figures 1 and 2 are drawn by hand and not produced here.

    .venv/bin/python scripts/paper_figures.py [--out DIR]

Inputs: data/runs (E1 sessions) and summary folders looked up in CAVE_FIG_ROOTS (colon-separated,
default data/results; scripts/reproduce_paper.sh sets data/reproduced:data/results). Output: --out,
else $CAVE_FIG_OUT, else ../paper/figures if it exists, else data/reproduced/figures. Each run also
writes figure_numbers.json with the numbers shown in the figures.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "runs"
# Summary folders are looked up in these roots, in order (colon-separated, relative to the repository).
# Development repository: data/results. Release: data/reproduced first (scripts/reproduce_paper.sh).
ROOTS = [ROOT / r for r in os.environ.get("CAVE_FIG_ROOTS", "data/results").split(":") if r]
RES = ROOTS[0]


def res(name: str) -> Path:
    """First root that holds ``name`` (a summary or Replay run folder)."""
    for r in ROOTS:
        if (r / name).exists():
            return r / name
    raise FileNotFoundError(f"{name} not found in {[str(r) for r in ROOTS]}")


def default_out(sub: str = "") -> Path:
    """paper/figures next to the development repository, else data/reproduced/figures (release)."""
    if os.environ.get("CAVE_FIG_OUT"):
        base = Path(os.environ["CAVE_FIG_OUT"])
    elif (ROOT.parent / "paper").is_dir():
        base = ROOT.parent / "paper" / "figures"
    else:
        base = ROOT / "data" / "reproduced" / "figures"
    return base / sub if sub else base

DEV_COLOR = {0: "#0072B2", 1: "#009E73", 2: "#E69F00", 3: "#CC79A7"}
DEV_NAME = {0: "Mac (8B)", 1: "iPad Air (4B)", 2: "iPhone Air (4B)", 3: "iPhone 13 mini (2B)"}
INK = "#222222"
MUTED = "#6B6B6B"
GRID = "#E5E5E5"
NET_GREY = "#9A9A9A"
QUEUE_GREY = "#C8C8C8"

COL_W = 3.33  # ACM single column, inches
TEXT_W = 7.0  # ACM text width, inches

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.4,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def panel_title(ax, letter: str, text: str) -> None:
    ax.set_title(f"({letter}) {text}", loc="left", fontweight="bold", pad=4)


def ygrid(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def xgrid(ax) -> None:
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------------------------
# Figure 3: where the time of one ask goes
# ----------------------------------------------------------------------------------------------

def _e1_asks(pattern: str) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(RUNS / pattern / "tables" / "asks.parquet"))):
        d = pd.read_parquet(f)
        r = d[d.type == "ask_recv"].copy()
        r["cond"] = Path(f).parts[-3].split("E1-")[1]
        frames.append(r)
    r = pd.concat(frames, ignore_index=True)
    r["mode"] = r.ask.str[0]
    r["n"] = r.ask.str.extract(r"n(\d+)")[0].astype(float)
    if "local_service_ms" not in r:
        r["local_service_ms"] = np.nan
    r["local"] = r.local_service_ms.fillna(0.0)
    r["queue"] = (r.proc_ms - r.service_ms).where(r["mode"] == "T", 0.0).clip(lower=0)
    r["service"] = r.service_ms.where(r["mode"] == "T", 0.0)
    r["network"] = (r.elapsed - r.proc_ms.fillna(0) - r["local"]).clip(lower=0)
    return r


def fig3(out: Path) -> dict:
    base = _e1_asks("*E1-P1-base-*")
    base = base[~base.timeout.astype(bool)]
    think = base[(base["mode"] == "T") & (base.n == 4)].groupby("owner")[["network", "queue", "service"]].median()
    show = base[(base["mode"] == "S") & (base.n == 2)].groupby("dev")[["network", "local"]].median()

    load = _e1_asks("*E1-P3-*")
    load["askers"] = load.cond.str.extract(r"n(\d)")[0].astype(int)
    load["util"] = load.cond.str.extract(r"u(\d+)")[0].astype(int)
    load["to"] = load.timeout.astype(bool)
    g = load.groupby(["util", "askers"])
    to_share = g["to"].mean()
    answered = load[~load["to"]].groupby(["util", "askers"])[["network", "queue", "service"]].median()
    counts = g.size()

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.05), gridspec_kw={"width_ratios": [1, 1, 1.35]})

    # (a) think, idle devices: the owner computes
    ax = axes[0]
    devs = [0, 1, 2, 3]
    y = np.arange(len(devs))[::-1]
    for yi, dv in zip(y, devs):
        row = think.loc[dv] / 1000
        ax.barh(yi, row.service, color=DEV_COLOR[dv], height=0.62)
        ax.barh(yi, row.network + row.queue, left=row.service, color=NET_GREY, height=0.62)
        tot = row.service + row.network + row.queue
        ax.text(tot + 0.12, yi, f"{tot:.1f} s", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, [DEV_NAME[d] for d in devs])
    ax.set_xlabel("seconds (median); the owner computes")
    ax.set_xlim(0, 7)
    xgrid(ax)
    panel_title(ax, "a", "Remote judgment, idle")

    # (b) show, idle devices: the asker computes
    ax = axes[1]
    for yi, dv in zip(y, devs):
        row = show.loc[dv] / 1000
        ax.barh(yi, row.network, color=NET_GREY, height=0.62)
        ax.barh(yi, row.local, left=row.network, color=DEV_COLOR[dv], height=0.62)
        tot = row.network + row.local
        ax.text(tot + 0.12, yi, f"{tot:.1f} s", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, [""] * len(devs))
    ax.set_xlabel("seconds (median); the asker computes")
    ax.set_xlim(0, 7)
    xgrid(ax)
    panel_title(ax, "b", "Crop request, idle")

    # (c) think asks to one loaded owner (iPhone Air)
    ax = axes[2]
    utils = sorted(load.util.unique())
    askers = sorted(load.askers.unique())
    width = 0.26
    for i, u in enumerate(utils):
        for j, a in enumerate(askers):
            x = i + (j - 1) * (width + 0.03)
            row = answered.loc[(u, a)] / 1000
            ax.bar(x, row.service, width, color=DEV_COLOR[2])
            ax.bar(x, row.queue, width, bottom=row.service, color=QUEUE_GREY)
            ax.bar(x, row.network, width, bottom=row.service + row.queue, color=NET_GREY)
            top = row.service + row.queue + row.network
            share = to_share.loc[(u, a)]
            ax.text(x, top + 0.25, f"{a}", ha="center", fontsize=6, color=INK)
            if share > 0.005:
                ax.text(x, top + 1.15, f"{share:.0%}", ha="center", fontsize=5.6, color="#B2182B")
    ax.set_xticks(range(len(utils)), [f"{u} %" for u in utils])
    ax.set_xlabel("load per asker (owner utilisation)\nbar label: number of askers; red: requests timed out (30 s)")
    ax.set_ylabel("seconds (median, answered)")
    ax.set_ylim(0, 15.5)
    ygrid(ax)
    panel_title(ax, "c", "Herding on the fastest owner")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.0),
        plt.Rectangle((0, 0), 1, 1, color=DEV_COLOR[0]),
        plt.Rectangle((0, 0), 1, 1, color=QUEUE_GREY),
        plt.Rectangle((0, 0), 1, 1, color=NET_GREY),
    ]
    fig.legend(handles[1:], ["inference (device colour)", "queue", "network and transfer"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "fig3_time_breakdown.pdf")
    plt.close(fig)

    net_share = (think.network / think.sum(axis=1)).round(3).to_dict()
    return {
        "think4_idle_ms": think.round(0).to_dict("index"),
        "show2_idle_ms": show.round(0).to_dict("index"),
        "think4_network_share": net_share,
        "load_timeout_share": {f"u{u}_n{a}": round(v, 3) for (u, a), v in to_share.items()},
        "load_answered_ms": {f"u{u}_n{a}": r.round(0).to_dict() for (u, a), r in answered.iterrows()},
        "load_asks": {f"u{u}_n{a}": int(v) for (u, a), v in counts.items()},
        "idle_sessions": int(base.session.nunique()),
    }


# ----------------------------------------------------------------------------------------------
# Figure 4: Replay against the real devices (E6)
# ----------------------------------------------------------------------------------------------

def fig4(out: Path) -> dict:
    pairs = pd.read_parquet(res("e6_queue") / "pairs.parquet")
    pairs = pairs[(pairs["mode"] == "T") & (pairs.real_total > 0) & (pairs.sim_total > 0)]
    val = pd.read_csv(res("e6") / "e6_validation.csv")

    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    for dv in [3, 2, 1, 0]:
        p = pairs[pairs.owner == dv]
        ax.scatter(p.real_total / 1000, p.sim_total / 1000, s=3, color=DEV_COLOR[dv], alpha=0.35,
                   linewidths=0, label=DEV_NAME[dv], rasterized=True)
    lo, hi = 0.3, 2000
    ax.plot([lo, hi], [lo, hi], color=INK, linewidth=0.8)
    ax.fill_between([lo, hi], [lo / 1.1, hi / 1.1], [lo * 1.1, hi * 1.1], color=GRID, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("real time on the owner per ask (s)\nqueue wait + inference")
    ax.set_ylabel("simulated time on the owner (s)")
    ax.set_aspect("equal")
    rho = pairs[["real_total", "sim_total"]].corr(method="spearman").iloc[0, 1]
    ax.text(0.04, 0.96, f"{len(pairs):,} remote judgments, 24 sessions\nSpearman {rho:.2f}; band ±10 %",
            transform=ax.transAxes, va="top", fontsize=6.3, color=MUTED)
    leg = ax.legend(loc="lower right", frameon=False, markerscale=3, handletextpad=0.2, fontsize=6.2,
                    bbox_to_anchor=(1.02, -0.02))
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.tight_layout()
    fig.savefig(out / "fig4_replay_fidelity.pdf", dpi=300)
    plt.close(fig)
    return {
        "pairs": int(len(pairs)), "spearman": round(float(rho), 4),
        "query_err_range_pct": [round(val.median_rel_err.min() * 100, 2), round(val.median_rel_err.max() * 100, 2)],
        "sessions": int(val.session.nunique()),
    }


# ----------------------------------------------------------------------------------------------
# Figure 4 (main text): the pre-registered closed-loop validation of the simulator
# ----------------------------------------------------------------------------------------------

VAL_POLICIES = [  # order, plain label, colour
    ("always_think", "Owners judge", "#0072B2"),
    ("always_show", "Request crops", "#D55E00"),
    ("fastest", "Fastest device", "#009E73"),
    ("text", "Text descriptions", "#CC79A7"),
]


def fig4_validation(out: Path) -> dict:
    """(a) per-session completion-time error against the 10 % tolerance; (b) timed-out requests per
    query on the devices against the simulator, one point per session."""
    val = pd.read_csv(res("e6") / "e6_validation.csv")
    vdir = res("validate")
    rows = []
    for s in val.session:
        real = pd.read_parquet(RUNS / s / "tables" / "queries.parquet")
        sim = pd.read_csv(vdir / f"validate_{s}" / "queries.csv")
        rows.append(dict(session=s, to_real=real.timeouts.mean(), to_sim=sim.timeouts.mean()))
    val = val.merge(pd.DataFrame(rows), on="session")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_W, 1.95), gridspec_kw=dict(width_ratios=[1, 1.05]))
    rng = np.random.default_rng(0)
    for i, (pol, label, col) in enumerate(VAL_POLICIES):
        v = val[val.policy == pol]
        jit = rng.uniform(-0.12, 0.12, len(v))
        ax1.scatter(i + jit - 0.0, v.median_rel_err * 100, s=11, color=col, linewidths=0, zorder=3)
        ax1.scatter(i + jit, v.p95_rel_err * 100, s=11, facecolors="white", edgecolors=col, linewidths=0.8,
                    zorder=3)
        ax2.scatter(v.to_real, v.to_sim, s=12, color=col, linewidths=0, zorder=3, label=label)
    ax1.axhline(10, color=INK, linewidth=0.8, linestyle=(0, (3, 2)))
    ax1.text(3.45, 10.4, "tolerance", ha="right", va="bottom", fontsize=6.2, color=INK)
    ax1.set_xlim(-0.5, 3.5)
    ax1.set_ylim(0, 12)
    ax1.set_xticks(range(4))
    ax1.set_xticklabels([lab for _, lab, _ in VAL_POLICIES], rotation=35, ha="right", fontsize=6.2)
    ax1.set_ylabel("error (%)")
    ax1.scatter([], [], s=11, color=MUTED, label="median")
    ax1.scatter([], [], s=11, facecolors="white", edgecolors=MUTED, linewidths=0.8, label="95th pct.")
    ax1.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False, fontsize=6.2, handletextpad=0.1,
               borderaxespad=0.2)
    ax1.set_title("(a) Completion-time error", fontsize=7, loc="left")

    lo, hi = 1.4, 7.3
    ax2.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.7, zorder=1)
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_aspect("equal")
    ax2.set_xticks([2, 4, 6])
    ax2.set_yticks([2, 4, 6])
    ax2.set_xlabel("per query, devices")
    ax2.set_ylabel("per query, simulator")
    ax2.set_title("(b) Timed-out requests", fontsize=7, loc="left")
    ax2.legend(loc="lower right", bbox_to_anchor=(1.06, -0.03), frameon=False, fontsize=5.8, handletextpad=0.05,
               borderaxespad=0.0, labelspacing=0.15, markerscale=0.8)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out / "fig4_sim_validation.pdf")
    plt.close(fig)
    by_pol = val.groupby("policy")[["to_real", "to_sim"]].mean().round(2)
    return {
        "sessions": int(len(val)),
        "median_err_pct": [round(val.median_rel_err.min() * 100, 2), round(val.median_rel_err.max() * 100, 2)],
        "p95_err_pct": [round(val.p95_rel_err.min() * 100, 2), round(val.p95_rel_err.max() * 100, 2)],
        "timeouts_per_query": {p: [float(by_pol.loc[p, "to_real"]), float(by_pol.loc[p, "to_sim"])]
                               for p in by_pol.index},
        "timeouts_max_abs_diff_session": round(float((val.to_real - val.to_sim).abs().max()), 3),
    }


# ----------------------------------------------------------------------------------------------
# Figure 5: how good must evidence be before asking pays
# ----------------------------------------------------------------------------------------------

FIXED_RULES = ["always_show", "always_show_dl", "always_think", "always_think_dl", "fastest", "fastest_dl",
               "local_only", "threshold", "probe_topk", "probe_topk_dl"]


def fig5(out: Path) -> dict:
    x1 = pd.read_csv(res("v2_x1") / "x1.csv")
    x1 = x1[x1.vs == "noask"]
    eq = pd.read_csv(res("v2_x1") / "x1_equivalent_judge.csv").set_index("q")
    summ = pd.read_csv(res("v2_report") / "v2_summary.csv")
    qs = [0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    xs = np.arange(len(qs)) + 1

    styles = {
        "caved": dict(color=INK, marker="o", label="Our policy", z=4),
        "reference": dict(color="#0072B2", marker="s", label="Restricted optimum", z=3),
        "best fixed rule": dict(color="#D55E00", marker="^", label="Best fixed rule", z=2),
    }
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.35), sharey=True)
    record = {}
    for ax, lam, letter in zip(axes, [0.005, 0.05], "ab"):
        d = x1[x1["lambda"] == lam]
        # Track R point (real judges), point estimates only.
        sr = summ[(summ.q == 0.0) & (summ["lambda"] == lam) & (summ.tmax_s == 5)].set_index("policy").J
        r_vals = {"caved": sr["caved"] - sr["noask"], "reference": sr["reference"] - sr["noask"],
                  "best fixed rule": sr[[p for p in FIXED_RULES if p in sr.index]].max() - sr["noask"]}
        for role, st in styles.items():
            dd = d[d.role == role].set_index("q").loc[qs]
            off = {"caved": 0.0, "reference": -0.12, "best fixed rule": 0.12}[role]
            ax.errorbar(xs + off, dd["diff"], yerr=[dd["diff"] - dd["lo"], dd["hi"] - dd["diff"]],
                        color=st["color"], marker=st["marker"], markersize=4, capsize=1.8, elinewidth=0.8,
                        linewidth=1.2, label=st["label"], zorder=st["z"])
            ax.plot(0 + off, r_vals[role], marker=st["marker"], markersize=4, markerfacecolor="white",
                    markeredgecolor=st["color"], linestyle="none", zorder=st["z"])
            record[f"lam{lam}_{role}"] = dd[["diff", "lo", "hi"]].round(3).to_dict("index")
            record[f"lam{lam}_{role}_trackR"] = round(float(r_vals[role]), 3)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.text(0.6, 0.006, "no request", fontsize=6, color=MUTED, ha="left", va="bottom")
        ax.axvline(0.5, color=GRID, linewidth=0.8)
        labels = ["real\njudges"] + [f"{q:g}\n{eq.loc[q, 'fpr_unique_or_absent']:.3f}" for q in qs]
        ax.set_xticks([0] + list(xs), labels)
        ax.set_xlim(-0.5, len(qs) + 0.5)
        ygrid(ax)
        ax.set_xlabel("evidence quality q  /  equivalent false-positive rate", labelpad=2)
        panel_title(ax, letter, f"Price of time λ = {lam:g} per second")
        # shade the band where the threshold lies (first q whose CAVE-D CI excludes zero)
        above = [i for i, q in enumerate(qs)
                 if any(d[(d.role == r) & (d.q == q)].lo.iloc[0] > 0 for r in styles)]
        if above:
            i = above[0]
            ax.axvspan(xs[i] - 0.5, xs[-1] + 0.5, color="#F2F2F2", zorder=0)
    axes[0].set_ylabel("reward gain over no request")
    axes[0].text(0.02, 0.97, "hollow: real judges, no CI", transform=axes[0].transAxes, fontsize=6,
                 color=MUTED, va="top")
    axes[1].legend(loc="upper left", frameon=False)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "fig5_quality_threshold.pdf")
    plt.close(fig)
    return record


# ----------------------------------------------------------------------------------------------
# Figure 6: judge leaderboard
# ----------------------------------------------------------------------------------------------

MODEL_NAME = {2: "Qwen3-VL-2B", 4: "Qwen3-VL-4B", 8: "Qwen3-VL-8B", 105: "FastVLM-0.5B",
              115: "FastVLM-1.5B", 170: "FastVLM-7B", 216: "LFM2.5-VL-1.6B", 230: "LFM2.5-VL-3B"}
FAMILY = {2: "Qwen3-VL", 4: "Qwen3-VL", 8: "Qwen3-VL", 105: "FastVLM", 115: "FastVLM", 170: "FastVLM",
          216: "LFM2.5-VL", 230: "LFM2.5-VL"}
FAMILY_STYLE = {"Qwen3-VL": ("o", INK), "FastVLM": ("s", "#56B4E9"), "LFM2.5-VL": ("D", "#D55E00")}


def fig6(out: Path) -> dict:
    rows = []
    ref = 0.02
    for path in [res("v2_judges") / "judges.json", res("v2_judges_170") / "judges.json"]:
        d = json.loads(path.read_text())
        ref = d["reference_fpr"]
        for tag, v in d["models"].items():
            u = v["unique_or_absent"]
            rows.append(dict(tag=int(tag), fpr=u["fpr_at_tpr"], lo=u["fpr_at_tpr_ci"][0], hi=u["fpr_at_tpr_ci"][1],
                             auroc=u["auroc"], ms=u.get("median_ms", v["all"]["median_ms"])))
    t = pd.DataFrame(rows).drop_duplicates("tag").set_index("tag").sort_values("fpr", ascending=False)
    eq = pd.read_csv(res("v2_x1") / "x1_equivalent_judge.csv").set_index("q")
    q99, q95 = eq.loc[0.99, "fpr_unique_or_absent"], eq.loc[0.95, "fpr_unique_or_absent"]

    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    y = np.arange(len(t))
    ax.axvspan(0.002, q95, color="#EDEDED", zorder=0)
    ax.axvline(ref, color="#B2182B", linestyle="--", linewidth=0.9, zorder=1)
    for yi, (tag, r) in zip(y, t.iterrows()):
        mk, col = FAMILY_STYLE[FAMILY[tag]]
        ax.plot([r.lo, r.hi], [yi, yi], color=col, linewidth=1.0, zorder=2)
        ax.plot(r.fpr, yi, marker=mk, color=col, markersize=4.2, linestyle="none", zorder=3)
        ax.text(1.9, yi, f"{r.fpr / ref:.0f}×", va="center", ha="right", fontsize=6.3, color=INK)
    ax.text(1.9, len(t) - 0.35, "× line", va="bottom", ha="right", fontsize=6, color=MUTED)
    ax.set_yticks(y, [MODEL_NAME[k] for k in t.index])
    ax.set_xscale("log")
    ax.set_xlim(0.002, 2.0)
    ax.set_ylim(-0.6, len(t) - 0.2)
    ax.set_xlabel("false-positive rate at TPR ≥ 0.8 (test, 95 % CI)")
    xgrid(ax)
    ax.text(ref * 1.08, -0.45, f"{ref:g} line", fontsize=6, color="#B2182B", va="bottom")
    ax.text(np.sqrt(0.002 * q95), -0.45, "asking pays\nq ≥ 0.95", fontsize=5.6, color=MUTED, ha="center",
            va="bottom")
    handles = [plt.Line2D([], [], marker=m, color=c, linestyle="none", markersize=4, label=f)
               for f, (m, c) in FAMILY_STYLE.items()]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=6, handletextpad=0.2,
              bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout()
    fig.savefig(out / "fig6_judge_leaderboard.pdf")
    plt.close(fig)
    return {MODEL_NAME[k]: dict(fpr=round(r.fpr, 3), ci=[round(r.lo, 3), round(r.hi, 3)], x_ref=round(r.fpr / ref, 1),
                                ms=round(r.ms)) for k, r in t.iterrows()}


# ----------------------------------------------------------------------------------------------
# Figure 7: policies, utility against time
# ----------------------------------------------------------------------------------------------

POLICY_LABEL = {
    "caved": "Our policy", "reference": "Restricted optimum", "noask": "No request", "always_think": "Owners judge",
    "always_show": "Request crops", "probe_topk": "Score, verify top two", "fastest": "Fastest device", "local_only": "Own cameras only",
    "threshold": "Confidence threshold", "caved_bytes": "Price bytes", "caved_tokens": "Price tokens",
    "caved_homog": "Identical devices", "caved_static": "Offline latency profile", "text": "Free-text descriptions",
}
LABELLED = {"caved", "reference", "noask", "always_think", "always_show", "probe_topk", "fastest",
            "local_only", "threshold", "caved_bytes", "text"}


def policy_family(p: str) -> str:
    if p == "caved":
        return "cave"
    if p == "reference":
        return "ref"
    if p == "noask":
        return "noask"
    if p in ("caved_bytes", "caved_tokens", "caved_homog", "caved_static"):
        return "costvar"
    if p.startswith("caved_"):
        return "ablation"
    return "fixed"


FAM_STYLE = {
    "cave": dict(marker="o", color=INK, s=34, fc=INK),
    "ref": dict(marker="*", color="#0072B2", s=60, fc="#0072B2"),
    "noask": dict(marker="X", color=MUTED, s=30, fc=MUTED),
    "costvar": dict(marker="o", color=INK, s=22, fc="white"),
    "ablation": dict(marker="o", color=MUTED, s=14, fc="white"),
    "fixed": dict(marker="^", color="#D55E00", s=22, fc="#D55E00"),
}


LABELS_R = {"noask": ("Our policy, restricted optimum\nand no request: never ask", (6, 10), "left"),
            "fastest": ("all fixed rules: same utility,\n4.4–5 s spent", (-4, 12), "right")}
LABELS_C = {
    "caved": ("Our policy", (-6, 6), "right"),
    "reference": ("Restricted optimum", (-5, -9), "right"),
    "noask": ("No request", (6, -3), "left"),
    "always_think": ("Owners judge", (-6, 3), "right"),
    "caved_bytes": ("Price bytes or tokens", (-6, 0), "right"),
    "fastest": ("Fastest device", (-5, -9), "right"),
    "probe_topk": ("Score, verify top two", (-6, 4), "right"),
    "local_only": ("Own cameras only, Request crops", (-6, -1), "right"),
    "threshold": ("Confidence threshold", (-6, -9), "right"),
}


def fig7(out: Path, q: float = 1.0, tmax: int = 5, lam_line: float = 0.05) -> dict:
    """Track C, q = 1: fixed rules are fixed points; CAVE-D and the reference move with λ."""
    s = pd.read_csv(res("v2_report") / "v2_summary.csv")
    s = s[(s.q == q) & (s.tmax_s == tmax) & ~s.policy.str.endswith("_dl")]
    lams = sorted(s["lambda"].unique())
    fig, ax = plt.subplots(figsize=(COL_W, 2.7))
    record = {}

    noask = s[s.policy == "noask"].iloc[0]
    tt = np.linspace(-0.3, 4.9, 10)
    ax.plot(tt, noask.utility + lam_line * tt, color="#BDBDBD", linewidth=0.8, linestyle=(0, (4, 2)), zorder=0)

    fixed = s[s.policy.map(policy_family) == "fixed"].drop_duplicates("policy").set_index("policy")
    st = FAM_STYLE["fixed"]
    ax.scatter(fixed.elapsed_ms / 1000, fixed.utility, marker=st["marker"], s=st["s"], color=st["color"],
               zorder=3)
    fixed_labels = {
        "always_think": ("Owners judge", (5, 0), "left"),
        "probe_topk": ("Score, verify\ntop two", (5, 1), "left"),
        "fastest": ("Fastest device", (0, -8), "center"),
        "always_show": ("Request crops,\nown cameras only", (6, 8), "left"),
        "threshold": ("Confidence\nthreshold", (6, -9), "left"),
    }
    for pol, (txt, off, ha) in fixed_labels.items():
        if pol in fixed.index:
            ax.annotate(txt, (fixed.loc[pol, "elapsed_ms"] / 1000, fixed.loc[pol, "utility"]), xytext=off,
                        textcoords="offset points", fontsize=6, color=INK, ha=ha, va="center")
    record["fixed"] = fixed[["utility", "elapsed_ms"]].round(3).to_dict("index")

    cv = s[s.policy.isin(["caved_bytes", "caved_tokens"])].drop_duplicates("policy").set_index("policy")
    st = FAM_STYLE["costvar"]
    ax.scatter(cv.elapsed_ms / 1000, cv.utility, marker="o", s=26, facecolors="white", edgecolors=INK,
               linewidths=1.0, zorder=4)
    b = cv.loc["caved_bytes"]
    ax.annotate("Price bytes or\ntokens (any λ)", (b.elapsed_ms / 1000, b.utility), xytext=(6, 3),
                textcoords="offset points", fontsize=6, color=INK, ha="left", va="bottom")
    record["costvar"] = cv[["utility", "elapsed_ms"]].round(3).to_dict("index")
    record["costvar_by_lambda"] = s[s.policy.isin(["caved_bytes", "caved_tokens"])].groupby(
        ["policy", "lambda"])[["utility", "elapsed_ms", "J"]].mean().round(3).reset_index().to_dict("records")

    curves = {"reference": ("#0072B2", "*", 5.5, "Restricted optimum"),
              "caved": (INK, "o", 3.2, "Our policy")}
    for pol, (color, marker, ms, _) in curves.items():
        d = s[s.policy == pol].set_index("lambda").loc[lams]
        ax.plot(d.elapsed_ms / 1000, d.utility, color=color, linewidth=1.2, marker=marker, markersize=ms,
                zorder=5 if pol == "caved" else 4)
        record[pol] = d[["utility", "elapsed_ms", "J"]].round(3).to_dict("index")
    c = s[s.policy == "caved"].set_index("lambda")
    r = s[s.policy == "reference"].set_index("lambda")
    ax.annotate("Our policy, λ ≤ 0.02", (c.loc[0.02, "elapsed_ms"] / 1000, c.loc[0.02, "utility"]), xytext=(-6, 6),
                textcoords="offset points", fontsize=6, color=INK, ha="right", va="bottom", fontweight="bold")
    ax.annotate("λ = 0.05", (c.loc[0.05, "elapsed_ms"] / 1000, c.loc[0.05, "utility"]), xytext=(-6, 4),
                textcoords="offset points", fontsize=6, color=INK, ha="right", va="bottom")
    ax.annotate("Restricted optimum,\nλ = 0.05", (r.loc[0.05, "elapsed_ms"] / 1000, r.loc[0.05, "utility"]), xytext=(5, -7),
                textcoords="offset points", fontsize=6, color="#0072B2", ha="left", va="top")

    st = FAM_STYLE["noask"]
    ax.scatter([0], [noask.utility], marker=st["marker"], s=st["s"], color=st["color"], zorder=6)
    ax.annotate("No request; our policy and\nrestricted optimum for λ ≥ 0.1", (0, noask.utility), xytext=(5, -10),
                textcoords="offset points", fontsize=6, color=INK, ha="left", va="top")

    ax.set_xlim(-0.3, 6.6)
    ax.set_ylim(0.10, 0.43)
    ax.set_xlabel("mean query time (s)")
    ax.set_ylabel("mean utility")
    ax.text(0.02, 0.99, "Controlled judge, always correct", transform=ax.transAxes, ha="left", va="top",
            fontsize=6.5, color=MUTED)
    handles = [
        plt.Line2D([], [], marker="o", color=INK, markersize=3.2, label="Our policy (λ from 0.005 to 0.8)"),
        plt.Line2D([], [], marker="*", color="#0072B2", markersize=5.5, label="Restricted optimum"),
        plt.Line2D([], [], marker="o", markerfacecolor="white", color=INK, linestyle="none", markersize=4.5,
                   label="Our rule priced by bytes or tokens"),
        plt.Line2D([], [], marker="^", color="#D55E00", linestyle="none", markersize=4.5, label="Fixed rules"),
        plt.Line2D([], [], marker="X", color=MUTED, linestyle="none", markersize=4.5, label="No request"),
        plt.Line2D([], [], color="#BDBDBD", linewidth=0.8, linestyle=(0, (4, 2)),
                   label=f"Same reward as no request, λ = {lam_line:g}/s"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False,
              fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "fig7_policies.pdf")
    plt.close(fig)
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=default_out())
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    record = {"fig3": fig3(a.out), "fig4": fig4(a.out), "fig4_validation": fig4_validation(a.out),
              "fig5": fig5(a.out), "fig6": fig6(a.out), "fig7": fig7(a.out)}
    (a.out / "figure_numbers.json").write_text(json.dumps(record, indent=1, default=float))
    print(json.dumps({k: (v if k != "fig7" else "…") for k, v in record.items()}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
