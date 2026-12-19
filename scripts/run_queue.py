#!/usr/bin/env python3
"""Run session configs one after another without an operator (docs/EXPERIMENTS.md, session protocol).

Before each session the queue polls `cave-controller status` and starts only when
  * all devices are connected and report thermal level 0,
  * every device has been at level 0 for at least --nominal-min minutes (protocol step 3), and
  * at least --min-gap-min minutes have passed since the previous session ended.
The nominal time carried over from a finished session is the stretch at its end during which no
device left level 0 (from its logged samples). After each session it runs `ingest` and `sanity`
and stops on any failure, so a bad session never leads into the next one.

    .venv/bin/python scripts/run_queue.py data/sessions/A.json data/sessions/B.json --min-gap-min 30
    .venv/bin/python scripts/run_queue.py --after data/runs/<running session> data/sessions/B.json

--after waits until that (already running) session has finished and treats it as the previous
one. Room temperature and the run-log row are still recorded by hand afterwards. Network Link
Conditioner profiles are not checked: queue only sessions of one network condition.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

STATUS_RE = re.compile(r"^device (\d+)\s.*\bthermal (\S+)")


def parse_status(text: str) -> dict[int, int | None]:
    """`cave-controller status` output → {device: thermal level, None if unknown}."""
    out: dict[int, int | None] = {}
    for line in text.splitlines():
        m = STATUS_RE.match(line.strip())
        if m:
            out[int(m.group(1))] = int(m.group(2)) if m.group(2).isdigit() else None
    return out


def trailing_nominal_min(samples) -> float:
    """Minutes at the end of a session during which every device stayed at thermal level 0."""
    if samples.empty:
        return 0.0
    mins = []
    for _, g in samples.groupby("dev"):
        hot = g[g["thermal"] > 0]
        start = hot["t"].max() if not hot.empty else g["t"].min()
        mins.append((g["t"].max() - start) / 60000.0)
    return float(min(mins))


def now() -> str:
    return dt.datetime.now().strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[queue {now()}] {msg}", flush=True)


def status(controller: str) -> tuple[dict[int, int | None], str]:
    # 15 s, not the controller's default 5 s: an idle iPad sometimes needs longer to answer, and a missed device
    # restarts the 10-min nominal count (P3 waited 6 h after n3u15 on 2026-12-13 because of this)
    r = subprocess.run([controller, "status", "--wait", "15"], capture_output=True, text=True)
    return parse_status(r.stdout), (r.stdout + r.stderr).strip()


def analyse(run_dir: Path) -> tuple[bool, float, str]:
    """ingest + sanity; returns (sanity ok, trailing nominal minutes, summary line)."""
    env = dict(os.environ, PYTHONPATH="analysis")
    py = [sys.executable, "-m", "cave_analysis"]
    r = subprocess.run(py + ["ingest", str(run_dir)], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        return False, 0.0, "ingest failed: " + (r.stderr.strip().splitlines() or ["?"])[-1]
    r = subprocess.run(py + ["sanity", str(run_dir)], capture_output=True, text=True, env=env)
    try:
        san = json.loads(r.stdout)
    except json.JSONDecodeError:
        return False, 0.0, "sanity output unreadable: " + (r.stderr.strip().splitlines() or ["?"])[-1]
    import pandas as pd
    s = pd.read_parquet(run_dir / "tables" / "samples.parquet")
    share = (s.groupby("dev")["thermal"].apply(lambda x: f"L1 {100 * (x == 1).mean():.0f}% L2+ {100 * (x >= 2).mean():.0f}%")
             if not s.empty else {})
    info = san.get("info", {})
    summary = (f"sanity ok={san.get('ok')} issues={san.get('issues')} "
               f"retries={info.get('inference_failed_attempts', {})} timeouts={info.get('ask_timeout_rate')}; "
               "thermal " + "; ".join(f"dev{d} {v}" for d, v in dict(share).items()))
    return bool(san.get("ok")), trailing_nominal_min(s), summary


def wait_finished(run_dir: Path, poll_s: float) -> None:
    log(f"waiting for {run_dir.name} to finish (controller.json)")
    while not (run_dir / "controller.json").exists():
        time.sleep(poll_s)
    time.sleep(5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="session configs, run in this order")
    ap.add_argument("--after", help="run folder of a session that is running now; wait for it first")
    ap.add_argument("--out", default="data/runs")
    ap.add_argument("--controller", default=".build/release/cave-controller")
    ap.add_argument("--devices", type=int, default=4)
    ap.add_argument("--nominal-min", type=float, default=10.0, help="protocol: all devices nominal this long")
    ap.add_argument("--min-gap-min", type=float, default=10.0, help="minimum pause after the previous session")
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--dry-run", action="store_true", help="check the configs and poll status once")
    a = ap.parse_args()

    out = Path(a.out)
    cfgs = []
    for c in a.configs:
        sid = json.loads(Path(c).read_text())["session"]
        if (out / sid).exists():
            sys.exit(f"{out / sid} exists; session ids must be unique")
        cfgs.append((c, sid))
    if len({s for _, s in cfgs}) != len(cfgs):
        sys.exit("a session appears twice in the queue")
    log("queue: " + ", ".join(s for _, s in cfgs))

    last_end, nominal_since = None, None
    if a.after:
        prev = Path(a.after)
        wait_finished(prev, a.poll_s)
        last_end = (prev / "controller.json").stat().st_mtime
        ok, trail, summary = analyse(prev)
        log(f"{prev.name}: {summary}; nominal for the last {trail:.1f} min")
        if not ok:
            log("previous session failed sanity: queue not started")
            return 1
        nominal_since = last_end - trail * 60 if trail > 0 else None

    if a.dry_run:
        st, raw = status(a.controller)
        print(raw)
        log(f"thermal {st}; dry run, nothing started")
        return 0

    for cfg, sid in cfgs:
        while True:
            st, raw = status(a.controller)
            t = time.time()
            ready = len(st) >= a.devices and all(v == 0 for v in st.values())
            if not ready:
                nominal_since = None
            elif nominal_since is None:
                nominal_since = t
            nominal = (t - nominal_since) / 60 if nominal_since is not None else 0.0
            gap = (t - last_end) / 60 if last_end is not None else float("inf")
            if ready and nominal >= a.nominal_min and gap >= a.min_gap_min:
                break
            why = [f"devices {len(st)}/{a.devices}" if len(st) < a.devices else "",
                   f"thermal {st}" if not ready and len(st) >= a.devices else "",
                   f"nominal {nominal:.0f}/{a.nominal_min:g} min" if ready and nominal < a.nominal_min else "",
                   f"pause {gap:.0f}/{a.min_gap_min:g} min" if gap < a.min_gap_min else ""]
            log(f"{sid}: waiting ({', '.join(w for w in why if w)})")
            time.sleep(a.poll_s)

        log(f"{sid}: starting (all devices nominal for {nominal:.0f} min)")
        r = subprocess.run([a.controller, "run", "--session-config", cfg, "--out", str(out)])
        last_end = time.time()
        if r.returncode != 0:
            log(f"{sid}: controller exited with {r.returncode}; queue stopped")
            return 1
        ok, trail, summary = analyse(out / sid)
        log(f"{sid}: {summary}; nominal for the last {trail:.1f} min")
        if not ok:
            log(f"{sid}: sanity failed; queue stopped")
            return 1
        nominal_since = last_end - trail * 60 if trail > 0 else None
    log("queue finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
