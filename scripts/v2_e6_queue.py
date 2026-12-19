"""E6, exploratory (not pre-registered): per-ask queue wait and service time on the owner device,
real vs simulated. Added 2026-12-19 after the E6 report (v2_runs.md §10): nearly every E6 query
runs to T_max, so the registered median criterion does not test timing below T_max; the queue and
service times of the individual remote asks do.

Matching: a real remote ask is (asker, q, owner, camera, mode) from its ask_sent record, joined to
the owner's serve record on (asker, req) for wait_ms / service_ms. A simulated ask is the same key
from cave-replay's asks.csv, with q the rank of its query among the asker's queries in the session
schedule. Only asks the real owner finished before the session stop are compared (serve record).

    .venv/bin/python scripts/v2_e6_queue.py [--runs data/runs] [--sim data/results/validate] [--out data/results/e6_queue]
"""
import argparse
import glob
import json
import os
import re

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
from cave_analysis.reports import _md_table  # noqa: E402

ASK = re.compile(r"^([A-Z])(\d+)@(\d+)n(\d+)$")


def real_asks(d: str) -> pd.DataFrame:
    sent, serve = [], []
    for dev in range(4):
        f = f"{d}/dev{dev}.jsonl"
        if not os.path.exists(f):
            continue
        for line in open(f, errors="replace"):
            if '"ask_sent"' not in line and '"serve"' not in line:
                continue
            r = json.loads(line)
            if r["type"] == "ask_sent":
                m = ASK.match(r.get("ask", ""))
                if m:
                    sent.append({"asker": dev, "req": r["req"], "q": r["q"], "mode": m.group(1),
                                 "camera": int(m.group(2)), "owner": int(m.group(3)), "n": int(m.group(4))})
            elif r["type"] == "serve" and "wait_ms" in r:
                serve.append({"asker": r["from"], "req": r["req"], "owner_dev": dev, "real_wait": r["wait_ms"],
                              "real_service": r["service_ms"], "real_queue_at_arrival": r.get("queue_at_arrival_ms", np.nan)})
    s, v = pd.DataFrame(sent), pd.DataFrame(serve)
    cols = ["asker", "req", "q", "mode", "camera", "owner", "n", "real_wait", "real_service", "real_queue_at_arrival"]
    if s.empty or v.empty:
        return pd.DataFrame(columns=cols)
    j = s.merge(v, on=["asker", "req"], how="inner")
    return j[j["owner"] == j["owner_dev"]].drop(columns="owner_dev")


def sim_asks(cfg_path: str, sim_dir: str) -> pd.DataFrame:
    sched = json.load(open(cfg_path))["schedule"]
    sch = pd.DataFrame(sched).reset_index().rename(columns={"index": "query"})
    sch["q"] = sch.groupby("asker")["at_ms"].rank(method="first").astype(int)
    a = pd.read_csv(f"{sim_dir}/asks.csv")
    a = a.drop(columns="mode").rename(columns={"mode.1": "mode"})  # first "mode" is the run mode, second the ask mode
    a = a[a["owner"] != a["asker"]]
    a = a.merge(sch[["query", "asker", "q"]], on=["query", "asker"], how="left")
    return a.rename(columns={"wait_ms": "sim_wait", "service_ms": "sim_service", "timeout": "sim_timeout"})[
        ["asker", "q", "owner", "camera", "mode", "n", "sim_wait", "sim_service", "sim_timeout"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/runs")
    ap.add_argument("--sim", default="data/results/validate")
    ap.add_argument("--configs", default="data/results/validate_configs")
    ap.add_argument("--out", default="data/results/e6_queue")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts, cover = [], []
    for d in sorted(glob.glob(f"{a.runs}/*-E6-*")):
        s = os.path.basename(d)
        r = real_asks(d)
        m = sim_asks(f"{a.configs}/{s}.json", f"{a.sim}/validate_{s}")
        key = ["asker", "q", "owner", "camera", "mode"]
        dup_r, dup_s = int(r.duplicated(key).sum()), int(m.duplicated(key).sum())
        j = r.merge(m, on=key, how="inner", suffixes=("", "_sim"))
        j["session"] = s
        j["policy"] = re.sub(r"^\d{8}-E6-(\w+)-r\d+-\d$", r"\1", s)
        parts.append(j)
        cover.append({"session": s, "real_served": len(r), "sim_asks": len(m), "matched": len(j),
                      "dup_keys_real": dup_r, "dup_keys_sim": dup_s})
    p = pd.concat(parts, ignore_index=True)
    p["real_total"] = p["real_wait"] + p["real_service"]
    p["sim_total"] = p["sim_wait"] + p["sim_service"]
    p["real_service_per_crop"] = p["real_service"] / p["n"]
    p["sim_service_per_crop"] = p["sim_service"] / p["n"]
    p.to_parquet(f"{a.out}/pairs.parquet", index=False)
    cov = pd.DataFrame(cover)
    cov.to_csv(f"{a.out}/coverage.csv", index=False)

    def summ(g: pd.DataFrame) -> pd.Series:
        rel = (g["sim_total"] - g["real_total"]) / g["real_total"]
        return pd.Series({
            "n": len(g),
            "real_wait_med_s": g["real_wait"].median() / 1000, "sim_wait_med_s": g["sim_wait"].median() / 1000,
            "real_service_med_s": g["real_service"].median() / 1000, "sim_service_med_s": g["sim_service"].median() / 1000,
            "real_total_med_s": g["real_total"].median() / 1000, "sim_total_med_s": g["sim_total"].median() / 1000,
            "total_median_rel_err": abs(g["sim_total"].median() - g["real_total"].median()) / g["real_total"].median(),
            "per_ask_rel_err_median": rel.median(), "per_ask_abs_rel_err_median": rel.abs().median(),
            "spearman_total": g["real_total"].corr(g["sim_total"], method="spearman") if len(g) > 2 else np.nan,
        })

    by_owner = p[p["mode"] == "T"].groupby(["session", "owner"]).apply(summ, include_groups=False).reset_index()
    by_owner.to_csv(f"{a.out}/by_session_owner.csv", index=False)
    bins = [0, 1000, 5000, 20000, 60000, 300000, np.inf]
    labels = ["<1 s", "1-5 s", "5-20 s", "20-60 s", "1-5 min", ">5 min"]
    t = p[p["mode"] == "T"].copy()
    t["real_wait_bin"] = pd.cut(t["real_wait"], bins, labels=labels, right=False)
    by_bin = t.groupby("real_wait_bin", observed=True).apply(summ, include_groups=False).reset_index()
    by_bin.to_csv(f"{a.out}/by_wait_bin.csv", index=False)
    by_dev = t.groupby("owner").apply(summ, include_groups=False).reset_index()
    by_mode = p.groupby("mode").apply(summ, include_groups=False).reset_index()
    overall = summ(t)

    fmt = lambda df: _md_table(df.round(3))
    (open(f"{a.out}/report.md", "w")).write(
        "# E6 per-ask queue and service time, real vs simulated (exploratory, not pre-registered)\n\n"
        "Remote asks the real owner finished before the session stop, matched to the same ask in the "
        "simulation. Times on the owner: wait = queue wait, service = inference time, total = wait + service.\n\n"
        f"## Coverage\n\n{fmt(cov)}\n\n"
        f"## Think asks (T), all sessions\n\n{_md_table(overall.round(3).to_frame('value').reset_index().rename(columns={'index': 'metric'}))}\n\n"
        f"## By owner device (T)\n\n{fmt(by_dev)}\n\n"
        f"## By real queue wait (T)\n\n{fmt(by_bin)}\n\n"
        f"## By ask mode\n\n{fmt(by_mode)}\n\n"
        f"## By session and owner (T)\n\n{fmt(by_owner)}\n")
    print(overall.round(3).to_string())
    print(cov[["real_served", "sim_asks", "matched"]].sum().to_string())


if __name__ == "__main__":
    main()
