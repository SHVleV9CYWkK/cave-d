"""Experiment reports. Each report writes ``report.md``, CSV tables
and PNG figures into ``<results>/report/`` and returns a dict of hypothesis checks.

Thresholds are the pre-registered values (see docs/records/prereg.md); they are
passed explicitly so that a change shows up in the report itself.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from . import stats
from .common import read_json, read_jsonl, t1_utility
from .cost_model import parse_ask

PAIR = ["episode", "asker", "seed", "lambda", "tmax_s"]


def _out(results: pathlib.Path) -> pathlib.Path:
    d = results / "report"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:{floatfmt}}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def _tied_ranking(s: pd.Series) -> list[list[str]]:
    """Index labels ordered by value, lowest first; labels with equal values share a group."""
    groups: list[list[str]] = []
    last = None
    for k, v in s.sort_values(kind="stable").items():
        if groups and v == last:
            groups[-1].append(k)
        else:
            groups.append([k])
        last = v
    return [sorted(g) for g in groups]


# ======================================================================== E2 / E5

def deadline_aware_table(q: pd.DataFrame, suffix: str = "_dl") -> pd.DataFrame:
    """Per fixed rule with a deadline-aware twin (`<rule>_dl`) and per T_max: J, utility, timeout
    rate, asks and (if computed) regret of both variants. Fixed rules do not depend on λ, but
    their net value does, so J and regret are averaged over the λ grid like every other row."""
    names = set(q["policy"])
    rows = []
    for dl in sorted(n for n in names if n.endswith(suffix) and n[: -len(suffix)] in names):
        plain = dl[: -len(suffix)]
        for t, g in q[q["policy"].isin([plain, dl])].groupby("tmax_s"):
            row = {"rule": plain, "tmax_s": t}
            for tag, name in (("plain", plain), ("dl", dl)):
                h = g[g["policy"] == name]
                row |= {f"J_{tag}": h["net"].mean(), f"utility_{tag}": h["utility"].mean(),
                        f"timeout_rate_{tag}": h["timeout_any"].mean(), f"rounds_{tag}": h["rounds"].mean()}
                if "regret" in h:
                    row[f"regret_{tag}"] = h["regret"].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def e2(results: pathlib.Path, episodes: pathlib.Path | None = None, kappa_file: pathlib.Path | None = None,
       reference: str = "reference", main: str = "caved", restricted: str = "caved_restricted",
       cost_baselines=("caved_bytes", "caved_tokens", "caved_homog", "caved_static"), text: str = "text",
       h2c_ratio: float = 0.9, h2b_rho: float = 0.7, B: int = 10_000) -> dict:
    """Single-asker comparison against the Bayes-optimal reference (H2a, H2b, H2c, H6)."""
    q = pd.read_csv(results / "queries.csv")
    q = q[q["warmup"] == 0]
    out = _out(results)
    q["timeout_any"] = q["timeouts"] > 0

    # J0: commit on the prior without asking (anchor for "share of achievable gain")
    if episodes is not None and episodes.exists():
        eps = {e["id"]: e for e in read_jsonl(episodes)}
        K = len(next(iter(eps.values()))["prior"]) - 1
        U = t1_utility(K)
        j0 = {i: float(U[int(np.argmax(U @ np.asarray(e["prior"]))), e["zone"]]) for i, e in eps.items()}
        q["j0"] = q["episode"].map(j0)

    summ = q.groupby(["policy", "lambda", "tmax_s"]).agg(
        J=("net", "mean"), utility=("utility", "mean"), correct=("correct", "mean"),
        elapsed_ms=("elapsed_ms", "mean"), p95_ms=("elapsed_ms", lambda x: float(np.percentile(x, 95))),
        timeout_rate=("timeout_any", "mean"), bytes=("bytes", "mean"), asks=("rounds", "mean"), n=("net", "size"),
    ).reset_index()
    summ.to_csv(out / "summary.csv", index=False)

    # regret vs the reference, paired per (episode, asker, seed, λ, T_max)
    checks: dict = {}
    if reference in set(q["policy"]):
        ref = q[q["policy"] == reference].set_index(PAIR)["net"]
        q = q.join(ref.rename("ref_net"), on=PAIR)
        q["regret"] = q["ref_net"] - q["net"]
        reg = q.dropna(subset=["regret"]).groupby(["policy", "lambda", "tmax_s"]).agg(
            regret=("regret", "mean")).reset_index()
        reg.to_csv(out / "regret.csv", index=False)
        overall = []
        for p, g in q.dropna(subset=["regret"]).groupby("policy"):
            ci = stats.cluster_bootstrap_mean(g["regret"], g["cluster"], B=B)
            overall.append({"policy": p, "regret": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "clusters": ci["n_clusters"]})
        overall = pd.DataFrame(overall).sort_values("regret")
        overall.to_csv(out / "regret_overall.csv", index=False)
        checks["regret"] = overall.to_dict("records")

        # H2c: CAVE-D (restricted to the reference class) reaches ≥ 90 % of the reference's J
        for name in (restricted, main):
            if name in set(q["policy"]):
                jp, jr = q[q["policy"] == name]["net"].mean(), q[q["policy"] == reference]["net"].mean()
                c = {"J": jp, "J_ref": jr, "ratio": jp / jr if jr else float("nan")}
                if "j0" in q:
                    j0m = q[q["policy"] == reference]["j0"].mean()
                    c["gain_share"] = (jp - j0m) / (jr - j0m) if jr != j0m else float("nan")
                c["pass"] = bool(c.get("gain_share", c["ratio"]) >= h2c_ratio)
                checks[f"H2c[{name}]"] = c

    # paired comparisons (H2a: cost models, H6: text); per-episode means over seeds/askers/λ/T_max
    per = q.groupby(["cluster", "episode", "asker", "lambda", "tmax_s", "policy"])["net"].mean().reset_index()
    per["unit"] = per["episode"].astype(str) + "|" + per["asker"].astype(str) + "|" + per["lambda"].astype(str) + "|" + per["tmax_s"].astype(str)
    comps = []
    for b in list(cost_baselines) + [text]:
        if b in set(per["policy"]) and main in set(per["policy"]):
            r = stats.paired_cluster_bootstrap(per.rename(columns={"unit": "pair"}), main, b, B=B,
                                               pair_on=("cluster", "pair"))
            comps.append({"comparison": f"{main} - {b}", **r})
    if comps:
        p_adj = stats.holm([c["p"] for c in comps])
        for c, pa in zip(comps, p_adj):
            c["p_holm"] = float(pa)
            c["significant"] = bool(c["lo"] > 0 and pa < 0.05)
        pd.DataFrame(comps).to_csv(out / "paired.csv", index=False)
        checks["paired"] = comps
        checks["H2a"] = all(c["significant"] for c in comps if c["comparison"].split(" - ")[1] in ("caved_bytes", "caved_tokens"))
        h6 = [c for c in comps if c["comparison"].endswith(f"- {text}")]
        if h6:
            checks["H6"] = h6[0]["significant"]

    # deadline-aware fixed rules (prereg.md): each next to its plain variant; secondary, outside
    # the Holm family of H2a/H6
    dl = deadline_aware_table(q)
    if not dl.empty:
        dl.to_csv(out / "deadline_aware.csv", index=False)
        checks["deadline_aware"] = dl.to_dict("records")
        if f"{text}_dl" in set(per["policy"]) and main in set(per["policy"]):
            r = stats.paired_cluster_bootstrap(per.rename(columns={"unit": "pair"}), main, f"{text}_dl", B=B,
                                               pair_on=("cluster", "pair"))
            checks["secondary"] = [{"comparison": f"{main} - {text}_dl", **r}]

    # H2b: regret grows with κ
    if kappa_file is not None and kappa_file.exists() and "regret" in checks:
        kap = read_json(kappa_file)
        name_of = {"bytes": "caved_bytes", "tokens": "caved_tokens", "homog": "caved_homog", "static": "caved_static"}
        pts = [(kap[k]["kappa_90"], next(r["regret"] for r in checks["regret"] if r["policy"] == p))
               for k, p in name_of.items() if k in kap and any(r["policy"] == p for r in checks["regret"])]
        if len(pts) >= 3:
            rho = stats.spearman([p[0] for p in pts], [p[1] for p in pts])
            checks["H2b"] = {"spearman": rho, "points": pts, "pass": rho > h2b_rho}

    # Pareto front over λ: utility vs latency
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    auc = {}
    for (p, t), g in summ.groupby(["policy", "tmax_s"]):
        g = g.sort_values("elapsed_ms")
        ax.plot(g["elapsed_ms"] / 1000, g["utility"], marker="o", ms=3, label=f"{p} T={t:g}s")
        auc[f"{p}|{t:g}"] = stats.pareto_auc(g.assign(mean_elapsed_s=g["elapsed_ms"] / 1000, mean_utility=g["utility"]))
    ax.set_xlabel("mean completion time (s)")
    ax.set_ylabel("mean decision utility")
    ax.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "pareto.png")
    plt.close(fig)
    checks["pareto_auc"] = auc

    md = [f"# {results.name}: single-asker comparison", "", "## Summary (per policy, λ, T_max)", "",
          _md_table(summ.round(4)), ""]
    if "regret" in checks:
        md += ["## Regret vs the Bayes-optimal reference (cluster bootstrap 95 % CI)", "",
               _md_table(pd.DataFrame(checks["regret"]).round(4)), ""]
    if comps:
        md += ["## Paired comparisons (Holm-corrected)", "", _md_table(pd.DataFrame(comps).round(4)), ""]
    if not dl.empty:
        md += ["## Fixed rules: plain vs deadline-aware (`_dl`, prereg.md)", "", _md_table(dl.round(4)), ""]
    if "secondary" in checks:
        md += ["Secondary comparison (not in the Holm family):", "",
               _md_table(pd.DataFrame(checks["secondary"]).round(4)), ""]
    md += ["## Hypotheses", "", "```json", json.dumps({k: v for k, v in checks.items() if k.startswith("H")},
                                                       indent=1, default=float), "```"]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    return checks


# ======================================================================== E3

def e3(results: pathlib.Path, h3_share: float = 0.5, B: int = 2_000) -> dict:
    """Concurrency and state sharing (H3), herd mitigation, staleness."""
    q = pd.read_csv(results / "queries.csv")
    q = q[q["warmup"] == 0]
    out = _out(results)
    keys = ["policy", "info", "staleness_ms", "asker_set", "rate_per_s"]
    summ = q.groupby(keys).agg(J=("net", "mean"), utility=("utility", "mean"), p95_ms=("elapsed_ms", lambda x: float(np.percentile(x, 95))),
                               timeout_rate=("timeouts", lambda x: float((x > 0).mean())), n=("net", "size")).reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    checks: dict = {"H3": []}
    per_seed = q.groupby(keys + ["seed"])["net"].mean().reset_index()
    for (p, st, s, r), g in per_seed.groupby(["policy", "staleness_ms", "asker_set", "rate_per_s"]):
        w = g.pivot_table(index="seed", columns="info", values="net")
        if not {"none", "piggyback", "oracle"} <= set(w.columns):
            continue
        w = w.dropna()
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(w), size=(B, len(w)))
        n, pg, o = w["none"].to_numpy(), w["piggyback"].to_numpy(), w["oracle"].to_numpy()
        denom = o.mean() - n.mean()
        share = (pg.mean() - n.mean()) / denom if abs(denom) > 1e-12 else float("nan")
        boots = [(pg[i].mean() - n[i].mean()) / (o[i].mean() - n[i].mean()) for i in idx
                 if abs(o[i].mean() - n[i].mean()) > 1e-12]
        checks["H3"].append({"policy": p, "staleness_ms": st, "asker_set": s, "rate": r, "gap": denom, "share": share,
                             "lo": float(np.percentile(boots, 2.5)) if boots else None,
                             "hi": float(np.percentile(boots, 97.5)) if boots else None,
                             # undefined when the information condition does not matter (gap 0)
                             "pass": None if not np.isfinite(share) else bool(share >= h3_share)})
    dev_path = results / "devices.csv"
    if dev_path.exists():
        dv = pd.read_csv(dev_path)
        util = dv.groupby(keys[:2] + ["asker_set", "rate_per_s", "device"])["utilization"].mean().reset_index()
        util.to_csv(out / "utilization.csv", index=False)
        checks["utilization_file"] = "utilization.csv"
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for (p, info), g in summ[summ["staleness_ms"] == 0].groupby(["policy", "info"]):
        g = g.sort_values("rate_per_s")
        for s, h in g.groupby("asker_set"):
            if "+" in str(s):
                ax.plot(h["rate_per_s"], h["p95_ms"] / 1000, marker="o", ms=3, label=f"{p}/{info}/{s}")
    ax.set_xlabel("arrival rate per asker (1/s)")
    ax.set_ylabel("p95 completion time (s)")
    ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(out / "p95_vs_rate.png")
    plt.close(fig)
    md = [f"# {results.name}: concurrency and state sharing", "", _md_table(summ.round(4)), "", "## H3", "",
          _md_table(pd.DataFrame(checks["H3"]).round(4)) if checks["H3"] else "(needs none / piggyback / oracle)"]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    return checks


# ======================================================================== Scale-out (Replay, appendix)

def _fixed_rule(policy: str) -> bool:
    """Fixed rules (and their deadline-aware variants): every policy that is neither CAVE-D nor the reference."""
    return not (policy.startswith("caved") or policy == "reference")


def _sizes(results: pathlib.Path, part: str) -> list[tuple[int, pathlib.Path]]:
    return sorted((int(d.name[1:]), d) for d in (results / part).glob("n*") if d.name[1:].isdigit() and (d / "queries.csv").exists())


def _contacted(asks_csv: pathlib.Path) -> pd.DataFrame:
    """Remote devices contacted per simulated query, summed per policy (isolated part). A query
    has no id of its own in asks.csv (every isolated simulation is query 0); its rows are
    contiguous, and a repeated request id starts the next simulation with the same labels."""
    a = pd.read_csv(asks_csv, usecols=["policy", "lambda", "seed", "asker_set", "req", "asker", "owner"])
    lab = a[["policy", "lambda", "seed", "asker_set"]]
    block = (lab != lab.shift()).any(axis=1).cumsum()
    sim = a.assign(block=block, k=a.groupby([block, a["req"]]).cumcount())
    remote = sim[sim["owner"] != sim["asker"]]
    per = remote.groupby(["policy", "block", "k"])["owner"].nunique().reset_index()
    return per.groupby("policy")["owner"].sum().rename("devices_contacted_total").reset_index()


def scale(results: pathlib.Path, e2: pathlib.Path | None = None, e3: pathlib.Path | None = None, main: str = "caved",
          reference: str = "reference", B: int = 10_000) -> dict:
    """Scale-out (prereg.md): per N net value and regret of every policy, CAVE-D − best fixed rule
    (paired cluster bootstrap), asks and remote devices contacted per query, timeout rate, the
    share of the none → oracle gap recovered by piggybacked state (H3 measure) and the
    busiest device's utilisation. Descriptive criterion: CAVE-D − best fixed rule has the same
    sign at every N as at N = 4. Not a hypothesis test; outside the Holm family. With ``e2`` /
    ``e3`` result folders, also the check that N = 4 reproduces their cells exactly."""
    from . import scale as sc
    out = _out(results)
    checks: dict = {}
    summ, comps, h3 = [], [], []
    ask_cols = ["n_P", "n_T", "n_S", "n_C", "n_Y"]

    for n, d in _sizes(results, "isolated"):
        q = pd.read_csv(d / "queries.csv")
        q = q[q["warmup"] == 0].copy()
        q["asks"] = q[ask_cols].sum(axis=1)
        q["timeout_any"] = q["timeouts"] > 0
        if reference in set(q["policy"]):
            q = q.join(q[q["policy"] == reference].set_index(PAIR)["net"].rename("ref_net"), on=PAIR)
            q["regret"] = q["ref_net"] - q["net"]
        g = q.groupby("policy").agg(J=("net", "mean"), utility=("utility", "mean"), asks=("asks", "mean"),
                                    timeout_rate=("timeout_any", "mean"), queries=("net", "size")).reset_index()
        if "regret" in q:
            g = g.merge(q.groupby("policy")["regret"].mean().reset_index(), on="policy", how="left")
        if (d / "asks.csv").exists():
            g = g.merge(_contacted(d / "asks.csv"), on="policy", how="left")
            g["devices_contacted"] = g["devices_contacted_total"].fillna(0) / g["queries"]
            g = g.drop(columns="devices_contacted_total")
        summ.append(g.assign(part="isolated", n_devices=n, info="piggyback"))
        fixed = g[g["policy"].map(_fixed_rule)]
        if main in set(g["policy"]) and not fixed.empty:
            best = fixed.sort_values("J", ascending=False)["policy"].iloc[0]
            per = q.groupby(["cluster", "episode", "asker", "policy"])["net"].mean().reset_index()
            per["pair"] = per["episode"].astype(str) + "|" + per["asker"].astype(str)
            r = stats.paired_cluster_bootstrap(per, main, best, B=B, pair_on=("cluster", "pair"))
            comps.append({"part": "isolated", "n_devices": n, "info": "piggyback", "best_fixed": best, **r})

    for n, d in _sizes(results, "concurrent"):
        q = pd.read_csv(d / "queries.csv")
        q = q[q["warmup"] == 0].copy()
        q["asks"] = q[ask_cols].sum(axis=1)
        q["timeout_any"] = q["timeouts"] > 0
        g = q.groupby(["policy", "info"]).agg(J=("net", "mean"), utility=("utility", "mean"), asks=("asks", "mean"),
                                              timeout_rate=("timeout_any", "mean"), queries=("net", "size")).reset_index()
        if (d / "devices.csv").exists():
            dv = pd.read_csv(d / "devices.csv")
            busiest = dv.groupby(["policy", "info", "seed"])["utilization"].max().groupby(["policy", "info"]).mean()
            g = g.merge(busiest.rename("busiest_utilization").reset_index(), on=["policy", "info"], how="left")
        summ.append(g.assign(part="concurrent", n_devices=n))
        w = g.pivot_table(index="policy", columns="info", values="J")
        if {"none", "piggyback", "oracle"} <= set(w.columns):
            for pol, r in w.iterrows():
                gap = r["oracle"] - r["none"]
                h3.append({"n_devices": n, "policy": pol, "gap": gap,
                           "share": (r["piggyback"] - r["none"]) / gap if abs(gap) > 1e-12 else float("nan")})
        for info, gi in g.groupby("info"):
            fixed = gi[gi["policy"].map(_fixed_rule)]
            if main not in set(gi["policy"]) or fixed.empty:
                continue
            best = fixed.sort_values("J", ascending=False)["policy"].iloc[0]
            qi = q[q["info"] == info].copy()
            qi["pair"] = qi["seed"].astype(str) + "|" + qi["query"].astype(str)
            r = stats.paired_cluster_bootstrap(qi, main, best, B=B, pair_on=("cluster", "pair"))
            comps.append({"part": "concurrent", "n_devices": n, "info": info, "best_fixed": best, **r})

    summary = pd.concat(summ, ignore_index=True) if summ else pd.DataFrame()
    summary.to_csv(out / "scale_summary.csv", index=False)
    vs = pd.DataFrame(comps)
    vs.to_csv(out / "scale_vs_fixed.csv", index=False)
    pd.DataFrame(h3).to_csv(out / "scale_h3.csv", index=False)
    checks["vs_fixed"] = comps
    checks["h3"] = h3
    # descriptive criterion: same sign of CAVE-D − best fixed rule at every N as at N = 4
    crit = {}
    for (part, info), g in vs.groupby(["part", "info"]) if not vs.empty else []:
        g = g.set_index("n_devices")["diff"]
        if 4 in g.index:
            crit[f"{part}/{info}"] = bool((np.sign(g) == np.sign(g[4])).all())
    checks["same_sign_as_n4"] = crit
    if e2 is not None or e3 is not None:
        checks["n4_check"] = sc.check_n4(results, e2, e3)
    md = [f"# {results.name}: scale-out (Replay, appendix)", "",
          "Descriptive; not a hypothesis test, outside the Holm family (prereg.md).", "",
          "## Per N", "", _md_table(summary.round(4)) if not summary.empty else "(no results)", "",
          "## CAVE-D − best fixed rule (paired cluster bootstrap)", "", _md_table(vs.round(4)) if not vs.empty else "(none)", "",
          "Same sign at every N as at N = 4: " + json.dumps(crit), "",
          "## Share of the none → oracle gap recovered by piggybacked state", "",
          _md_table(pd.DataFrame(h3).round(4)) if h3 else "(needs none / piggyback / oracle)", ""]
    if "n4_check" in checks:
        md += ["## N = 4 reproduces e2_main / e3_concurrency", "", "```json",
               json.dumps(checks["n4_check"], indent=1, default=str), "```", ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    return checks


# ======================================================================== E1 (real devices)

def p1_clean(asks: pd.DataFrame, events: pd.DataFrame, infer: pd.DataFrame | None = None,
             window: int = 12, tol_ms: float = 100.0) -> pd.DataFrame:
    """E1/P1 raw asks with columns ``start``/``end`` (ms after the device's schedule_start),
    ``excluded`` ("" when clean) and ``clean`` (deviations 2026-11-25). P1 measures placement with
    no queueing (W = 0), so an ask is excluded when it started while an earlier ask that shares
    one of its two devices was still running ("overlap": it may have queued behind it), or when
    the inference job of its judging device (owner for remote T, asker otherwise) was retried
    after an MLX error ("retry": its time includes the failed attempt)."""
    if asks.empty:
        return asks.assign(clean=pd.Series(dtype=bool), excluded=pd.Series(dtype=str))
    raw = asks[(asks["kind"] == "raw_ask") & (asks["experiment"] == "E1-P1")].copy()
    if raw.empty:
        return raw.assign(clean=pd.Series(dtype=bool), excluded=pd.Series(dtype=str))
    st = events[events["type"] == "schedule_start"].groupby(["session", "dev"])["t"].min()
    off = np.array([st.get((s, d), np.nan) for s, d in zip(raw["session"], raw["dev"])])
    raw["end"] = raw["t"].to_numpy(float) - off
    raw["start"] = raw["end"] - raw["elapsed"].to_numpy(float)
    owner, dev = raw["owner"].astype(int), raw["dev"].astype(int)
    raw["judge_dev"] = np.where((raw["mode"] == "T") & (owner != dev), owner, dev)
    retries = pd.DataFrame()
    if infer is not None and not infer.empty and "attempts" in infer:
        retries = infer[infer["attempts"].fillna(1) > 1]
    reason = pd.Series("", index=raw.index)
    for sess, g in raw.groupby("session"):
        g = g.sort_values("start")
        S, E = g["start"].to_numpy(), g["end"].to_numpy()
        D = [{int(a), int(o)} for a, o in zip(g["dev"], g["owner"])]
        for k, idx in enumerate(g.index):
            if any(E[j] > S[k] and D[j] & D[k] for j in range(max(0, k - window), k)):
                reason[idx] = "overlap"
        r = retries[retries["session"] == sess] if not retries.empty else retries
        for _, x in r.iterrows():
            e = float(x["t"]) - st.get((sess, x["dev"]), np.nan)
            hit = g[(g["judge_dev"] == int(x["dev"])) & (g["start"] - tol_ms <= e) & (e <= g["end"] + tol_ms)]
            for idx in hit.index:
                reason[idx] = reason[idx] or "retry"
    raw["excluded"] = reason
    raw["clean"] = reason == ""
    return raw


def e1(t: dict[str, pd.DataFrame], out: pathlib.Path, h1b_util: float = 0.6, h1c_factor: float = 2.0,
       h1d_factor: float = 1.15, h1a_pairs: int = 3, h1a_condition: str = "base") -> dict:
    """Phenomena P1–P4 from ingested E1 tables (see ingest.load)."""
    out.mkdir(parents=True, exist_ok=True)
    checks: dict = {}
    asks = t["asks"]
    raw = asks[(asks["kind"] == "raw_ask") & (asks["timeout"] == False)] if not asks.empty else pd.DataFrame()  # noqa: E712

    # P1: optimal placement per ordered pair vs the byte model (which always prefers T). Asks that
    # queued behind another ask or were retried are excluded (p1_clean); the excluded are listed.
    p1 = pd.DataFrame()
    if not raw.empty and (raw["experiment"] == "E1-P1").any():
        p1 = p1_clean(raw, t["events"], t.get("infer"))
        ex = p1[~p1["clean"]]
        ex[["session", "dev", "owner", "mode", "n", "elapsed", "start", "excluded"]].to_csv(out / "p1_excluded.csv", index=False)
        checks["P1_excluded"] = {"asks": int(len(p1)), **{k: int(v) for k, v in ex["excluded"].value_counts().items()}}
        p1 = p1[p1["clean"]]
    if not p1.empty:
        med = p1.groupby(["dev", "owner", "mode", "n", "condition"])["elapsed"].median().reset_index()
        med.to_csv(out / "p1_median.csv", index=False)
        rows = []
        for (a, o, cond), g in med[med["dev"] != med["owner"]].groupby(["dev", "owner", "condition"]):
            T = g[g["mode"] == "T"].set_index("n")["elapsed"]
            S = g[g["mode"] == "S"].set_index("n")["elapsed"]
            for n in sorted(set(T.index) & set(S.index)):
                rows.append({"asker": a, "owner": o, "condition": cond, "n": n, "T_ms": T[n], "S_ms": S[n],
                             "best": "S" if S[n] < T[n] else "T"})
            if 4 in T.index and 2 in S.index:
                rows.append({"asker": a, "owner": o, "condition": cond, "n": "T4_vs_S2", "T_ms": T[4], "S_ms": S[2],
                             "best": "S" if S[2] < T[4] else "T"})
        cross = pd.DataFrame(rows)
        cross.to_csv(out / "p1_placement.csv", index=False)
        # H1a on the unshaped network (deviations 2026-11-24); shaped conditions are descriptive.
        # T and S are measured in the base condition only (shaped sessions run S only), so the
        # shaped rows compare base T with shaped S.
        base = med[med["condition"] == h1a_condition]
        T4 = base[(base["mode"] == "T") & (base["n"] == 4)].set_index(["dev", "owner"])["elapsed"]
        shaped = []
        for (a, o, cond), g in med[(med["dev"] != med["owner"]) & (med["mode"] == "S") & (med["n"] == 2)].groupby(
                ["dev", "owner", "condition"]):
            if (a, o) in T4.index:
                shaped.append({"asker": a, "owner": o, "condition": cond, "T4_base_ms": float(T4[(a, o)]),
                               "S2_ms": float(g["elapsed"].iloc[0]), "best": "S" if g["elapsed"].iloc[0] < T4[(a, o)] else "T"})
        if shaped:
            pd.DataFrame(shaped).to_csv(out / "p1_placement_by_network.csv", index=False)
        main_rows = cross[(cross["n"] == "T4_vs_S2") & (cross["condition"] == h1a_condition)] if not cross.empty else cross
        if not main_rows.empty:
            n_rev = int((main_rows["best"] == "S").sum())
            checks["H1a"] = {"condition": h1a_condition, "pairs_where_S_beats_T": n_rev, "pairs": int(len(main_rows)),
                             "reversed": [f"{int(r.asker)}->{int(r.owner)}" for r in main_rows.itertuples() if r.best == "S"],
                             "pass": n_rev >= h1a_pairs}

    # P2: local serial vs remote parallel under background load
    p2 = raw[raw["experiment"] == "E1-P2"] if not raw.empty else raw
    if not p2.empty:
        p2 = p2.copy()
        p2["u"] = p2["condition"].str.extract(r"_u([0-9.]+)").astype(float)
        p2["target"] = np.where(p2["owner"] == p2["dev"], "local", np.where(p2["owner"] == 0, "mac", "other"))
        m2 = p2.groupby(["dev", "u", "target"])["elapsed"].median().unstack("target")
        m2.to_csv(out / "p2_median.csv")
        at = m2.xs(h1b_util, level="u") if h1b_util in m2.index.get_level_values("u") else pd.DataFrame()
        if not at.empty and "local" in at:
            remote = at.drop(columns="local").min(axis=1)
            checks["H1b"] = {"per_asker": {int(k): {"local": float(at.loc[k, "local"]), "best_remote": float(remote[k])}
                                           for k in at.index}, "pass": bool((remote < at["local"]).all())}

    # P3: herding
    qs = t["queries"]
    p3 = qs[qs["experiment"] == "E1-P3"] if not qs.empty else qs
    if not p3.empty:
        p3 = p3.copy()
        p3["n_askers"] = p3["condition"].str.extract(r"n(\d+)_").astype(int)
        # load level: per-asker utilisation of the responder (`_u…`, deviations 2026-11-24), else the rate
        u = p3["condition"].str.extract(r"_u([0-9.]+)")[0]
        p3["load"] = u.astype(float) if u.notna().all() else p3["condition"].str.extract(r"rate([0-9.]+)")[0].astype(float)
        m3 = p3.groupby(["load", "n_askers"])["elapsed"].quantile(0.95).unstack("n_askers")
        m3.to_csv(out / "p3_p95.csv")
        if 1 in m3 and 3 in m3:
            checks["H1c"] = {"ratio_p95_n3_over_n1": {float(r): float(m3.loc[r, 3] / m3.loc[r, 1]) for r in m3.index},
                             "pass": bool((m3[3] / m3[1] >= h1c_factor).any())}

    # P4: thermal drift
    inf = t["infer"]
    p4 = inf[(inf["experiment"] == "E1-P4") & (inf["tag"] == "burn")] if not inf.empty else inf
    if not p4.empty:
        res = {}
        plt = _plt()
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for (sess, d), g in p4.groupby(["session", "dev"]):
            g = g.sort_values("t")
            tt = (g["t"] - g["t"].iloc[0]) / 60000
            per_crop = g["service_ms"] / g["n"]
            first, last = per_crop[tt <= 2].mean(), per_crop[tt >= tt.max() - 2].mean()
            res.setdefault(int(d), []).append(float(last / first))
            ax.plot(tt, per_crop, lw=0.8, label=f"dev{d} {sess[-1]}")
        ax.set_xlabel("minutes of continuous inference")
        ax.set_ylabel("ms per crop")
        ax.legend(fontsize=5)
        fig.tight_layout()
        fig.savefig(out / "p4_drift.png")
        plt.close(fig)
        checks["H1d"] = {"ratio_last2_over_first2": {d: float(np.mean(v)) for d, v in res.items()},
                         "pass": any(np.mean(v) >= h1d_factor for v in res.values())}
    md = ["# E1 phenomena", "", "```json", json.dumps(checks, indent=1, default=float), "```"]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    return checks


# ======================================================================== E6, E7 (real devices)

def query_schedule(t: dict[str, pd.DataFrame], session: str) -> list[dict]:
    """(asker, start offset on its own clock, episode) of every query of a real session."""
    ev = t["events"]
    q = t["queries"]
    q = q[q["session"] == session]
    starts = ev[(ev["session"] == session) & (ev["type"] == "schedule_start")].groupby("dev")["t"].min()
    return [{"asker": int(r["dev"]), "at_ms": float(r["t_start"] - starts.get(r["dev"], r["t_start"])), "episode": int(r["episode"])}
            for _, r in q.iterrows()]


def validation_config(t: dict[str, pd.DataFrame], session_cfg: dict, base_cfg: dict) -> dict:
    """cave-replay config (mode "schedule") replaying one real session."""
    cfg = json.loads(json.dumps(base_cfg))
    cfg["name"] = f"validate_{session_cfg['session']}"
    cfg["mode"] = "schedule"
    cfg["split"] = "all"
    cfg["schedule"] = query_schedule(t, session_cfg["session"])
    cfg["tmax_s"] = [session_cfg["tmax_s"]]
    cfg["info"] = [session_cfg.get("info", "piggyback")]
    cfg["seeds"] = [int(session_cfg.get("seed", 0))]
    pol = dict(session_cfg["policy"])
    cfg["lambdas"] = [pol.get("caved", {}).get("lambda", 0.2)]
    cfg["policies"] = [pol]
    return cfg


def e6(t: dict[str, pd.DataFrame], sim_dirs: dict[str, pathlib.Path], out: pathlib.Path, lam: float = 0.2,
       tol: float = 0.10) -> dict:
    """Simulator validation: per session, median and p95 of real vs simulated completion time;
    policy ranking real vs simulated."""
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sess, d in sim_dirs.items():
        real = t["queries"][t["queries"]["session"] == sess]
        sim = pd.read_csv(d / "queries.csv")
        if real.empty or sim.empty:
            continue
        rm, sm = real["elapsed"].median(), sim["elapsed_ms"].median()
        r95, s95 = real["elapsed"].quantile(0.95), sim["elapsed_ms"].quantile(0.95)
        rows.append({"session": sess, "policy": real["policy"].iloc[0], "real_median": rm, "sim_median": sm,
                     "median_rel_err": abs(sm - rm) / rm, "real_p95": r95, "sim_p95": s95, "p95_rel_err": abs(s95 - r95) / r95,
                     "real_mean": float(real["elapsed"].mean()), "sim_mean": float(sim["elapsed_ms"].mean()),
                     "real_timeout_rate": float((real["timeouts"] > 0).mean()),
                     "sim_timeout_rate": float((sim["timeouts"] > 0).mean()),
                     "n_queries": int(len(real)),
                     "real_J": float((real["utility"] - lam * real["elapsed"] / 1000).mean()),
                     "sim_J": float(sim["net"].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "e6_validation.csv", index=False)
    checks = {}
    if not df.empty:
        checks["median_within_tol"] = float((df["median_rel_err"] <= tol).mean())
        checks["pass"] = bool((df["median_rel_err"] <= tol).all())
        # Registered rankings (prereg.md v2 §8): mean completion time and timeout rate, per policy over
        # all its queries, lowest first; policies with equal values share a rank. Net value J is
        # reported alongside (highest first), it is not a registered ranking.
        w = df["n_queries"]
        by = df.assign(**{c: df[c] * w for c in ("real_mean", "sim_mean", "real_timeout_rate", "sim_timeout_rate")}) \
               .groupby("policy")[["real_mean", "sim_mean", "real_timeout_rate", "sim_timeout_rate", "n_queries"]].sum()
        by = by[["real_mean", "sim_mean", "real_timeout_rate", "sim_timeout_rate"]].div(by["n_queries"], axis=0)
        for metric, col in (("completion_time", "mean"), ("timeout_rate", "timeout_rate")):
            for side in ("real", "sim"):
                checks[f"ranking_{metric}_{side}"] = _tied_ranking(by[f"{side}_{col}"])
                checks[f"{metric}_by_policy_{side}"] = {p: float(v) for p, v in by[f"{side}_{col}"].items()}
            checks[f"ranking_{metric}_agree"] = checks[f"ranking_{metric}_real"] == checks[f"ranking_{metric}_sim"]
        byj = df.groupby("policy")[["real_J", "sim_J"]].mean()
        checks["ranking_J_real"] = list(byj["real_J"].sort_values(ascending=False).index)
        checks["ranking_J_sim"] = list(byj["sim_J"].sort_values(ascending=False).index)
        checks["ranking_J_agree"] = checks["ranking_J_real"] == checks["ranking_J_sim"]
    (out / "report.md").write_text("# E6 simulator validation\n\n" + (_md_table(df.round(3)) if not df.empty else "")
                                   + "\n\n```json\n" + json.dumps(checks, indent=1, default=float) + "\n```\n", encoding="utf-8")
    return checks


def e7(t: dict[str, pd.DataFrame], out: pathlib.Path) -> dict:
    """Overheads: decision time per device, share of piggybacked state in reply bytes."""
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    dec = t["decide"]
    if not dec.empty:
        checks["decide_ms"] = {int(d): {"median": float(g["dur"].median()), "p95": float(g["dur"].quantile(0.95)), "n": int(len(g))}
                               for d, g in dec.groupby("dev")}
    asks = t["asks"]
    if not asks.empty and "bytes_in" in asks:
        r = asks[(asks["kind"] == "ask_recv") & asks["bytes_in"].notna()]
        modes = r["ask"].map(lambda s: (parse_ask(s) or ("?",))[0])
        checks["piggyback_share_of_reply_bytes"] = {m: float((10 / g["bytes_in"]).mean()) for m, g in r.groupby(modes)}
        checks["piggyback_share_total"] = float(10 * len(r) / r["bytes_in"].sum()) if len(r) else None
    (out / "report.md").write_text("# E7 overheads\n\n```json\n" + json.dumps(checks, indent=1, default=float) + "\n```\n",
                                   encoding="utf-8")
    return checks
