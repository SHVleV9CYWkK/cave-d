"""Post-session checks and pre-registered exclusion rules.

A session is excluded only by these rules: a device crashed or was terminated (missing or
truncated log), more than 5 % of asks timed out for reasons unrelated to the policy, or a
device was not thermally nominal at the start. Excluded sessions are re-run under the same
condition and listed in the appendix.
"""

from __future__ import annotations

import pathlib

from .common import read_json
from .ingest import load_events


def check(session_dir: pathlib.Path, max_timeout_rate: float = 0.05) -> dict:
    ev = load_events(session_dir)
    cfg = read_json(session_dir / "session.json") if (session_dir / "session.json").exists() else {}
    expected = sorted(int(d) for d, s in cfg.get("schedules", {}).items() if s)
    issues, info = [], {}
    devs = sorted(ev["dev"].unique().tolist()) if not ev.empty else []
    for d in expected:
        if d not in devs:
            issues.append(f"no log from device {d}")
    if ev.empty:
        return {"session": session_dir.name, "ok": False, "issues": issues or ["empty"], "info": info}
    for d in devs:
        e = ev[ev["dev"] == d]
        types = set(e["type"])
        if "session_start" not in types:
            issues.append(f"device {d}: no session_start")
        if "sample" not in types:
            issues.append(f"device {d}: no thermal samples")
        else:
            first = e[e["type"] == "sample"].sort_values("t").iloc[0]
            if int(first.get("thermal", 0)) > 0:
                issues.append(f"device {d}: not nominal at start (thermal {int(first['thermal'])})")
        if "schedule_done" not in types and d in expected:
            issues.append(f"device {d}: schedule did not finish (crash, termination or early stop)")
        nq = int((e["type"] == "query_start").sum())
        nc = int((e["type"] == "commit").sum())
        info[f"dev{d}"] = {"queries": nq, "commits": nc}
        if nq != nc:
            issues.append(f"device {d}: {nq} queries started but {nc} committed")
    errs = ev[ev["type"] == "error"]
    if not errs.empty:
        issues.append(f"{len(errs)} error events")
    # failed inference attempts (MLX/Metal errors): retried once; a job that fails twice leaves its
    # ask unanswered, so it reaches the exclusion rule through the asker's timeouts
    ie = ev[ev["type"] == "infer_error"]
    if not ie.empty:
        info["inference_failed_attempts"] = {f"dev{int(d)}": int(n) for d, n in ie.groupby("dev").size().items()}
    inf = ev[ev["type"] == "infer"]
    if not inf.empty and "error" in inf:
        failed = inf[inf["error"].notna()]
        if not failed.empty:
            info["inference_failed_jobs"] = {f"dev{int(d)}": int(n) for d, n in failed.groupby("dev").size().items()}
    recv = ev[ev["type"] == "ask_recv"]
    if not recv.empty and "timeout" in recv:
        timed_out = recv["timeout"].fillna(False).astype(bool)
        # Raw asks (schedule "ask" entries, logged with q < 0) have no policy and a 120 s deadline,
        # so in E1 a timeout there is never expected. Asks made by queries end at the policy's
        # deadline (T_max): their timeouts are policy-related (E1/P3 measures them) and only reported.
        raw = recv["q"].fillna(0) < 0 if "q" in recv else timed_out & False
        rate = float(timed_out.mean())
        raw_rate = float(timed_out[raw].mean()) if raw.any() else 0.0
        info["ask_timeout_rate"] = rate
        if cfg.get("experiment", "").startswith("E1") and raw_rate > 0:
            issues.append(f"E1 raw asks timed out ({raw_rate:.1%})")
        elif rate > max_timeout_rate:
            info["timeout_warning"] = f"{rate:.1%} of asks timed out; check whether policy-related (deadline) or not"
    pings = ev[(ev["type"] == "ping") & (ev.get("rtt", -1) >= 0)] if "rtt" in ev else ev.iloc[0:0]
    if not pings.empty:
        med = pings.groupby(["dev", "peer"])["rtt"].median()
        info["rtt_median_ms"] = {f"{int(a)}->{int(b)}": round(float(v), 2) for (a, b), v in med.items()}
        # a wired (USB) path to the Mac shows ~1 ms; Wi-Fi is several ms (the testbed uses Wi-Fi only)
        usb = [k for k, v in info["rtt_median_ms"].items() if v < 2.0 and "0" in k.split("->")]
        if usb:
            info["usb_link_warning"] = (f"links {usb} have median RTT < 2 ms: devices are probably cabled to the Mac; "
                                        "unplug USB for timing experiments (E1–E7)")
    late = int((ev["type"] == "late_reply").sum())
    info["late_replies"] = late
    return {"session": session_dir.name, "ok": not issues, "issues": issues, "info": info}
