"""Device logs → tables.

``data/runs/<session>/dev<d>.jsonl`` (collected by cave-controller) are merged into parquet
tables under ``data/runs/<session>/tables/``:

    meta      one row per device (session_start)
    queries   query_start ⋈ commit
    asks      ask_recv (remote), ask_local, raw_ask
    infer     inference jobs (service time model)
    judgments per-crop model answers (consistency with the Evidence Bank)
    serve     responder-side handling of requests
    samples   1 Hz thermal / memory
    pings     RTT baseline
    decide    decision-time spans (E7)
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd

from .common import iter_jsonl, read_json

TABLES = ("meta", "queries", "asks", "infer", "judgments", "serve", "samples", "pings", "decide", "events")


def load_events(session_dir: pathlib.Path) -> pd.DataFrame:
    rows = []
    for p in sorted(session_dir.glob("dev*.jsonl")):
        for r in iter_jsonl(p):
            rows.append(r)
    return pd.DataFrame(rows)


def _sel(ev: pd.DataFrame, t: str) -> pd.DataFrame:
    if "type" not in ev:
        return pd.DataFrame()
    return ev[ev["type"] == t].dropna(axis=1, how="all").reset_index(drop=True)


def tables(session_dir: pathlib.Path) -> dict[str, pd.DataFrame]:
    ev = load_events(session_dir)
    cfg = read_json(session_dir / "session.json") if (session_dir / "session.json").exists() else {}
    out: dict[str, pd.DataFrame] = {}
    out["meta"] = _sel(ev, "session_start")
    qs, cm = _sel(ev, "query_start"), _sel(ev, "commit")
    if not qs.empty:
        q = qs[["dev", "q", "episode", "t", "policy"]].rename(columns={"t": "t_start"})
        if not cm.empty:
            c = cm.drop(columns=[x for x in ("type", "sess", "episode") if x in cm]).rename(columns={"t": "t_commit"})
            q = q.merge(c, on=["dev", "q"], how="left")
        out["queries"] = q
    else:
        out["queries"] = pd.DataFrame()
    asks = []
    for t in ("ask_recv", "ask_local", "raw_ask"):
        a = _sel(ev, t)
        if not a.empty:
            a["kind"] = t
            asks.append(a)
    out["asks"] = pd.concat(asks, ignore_index=True) if asks else pd.DataFrame()
    out["infer"] = _sel(ev, "infer")
    out["judgments"] = _sel(ev, "judgment")
    out["serve"] = _sel(ev, "serve")
    out["samples"] = _sel(ev, "sample")
    out["pings"] = _sel(ev, "ping")
    out["decide"] = _sel(ev, "decide")
    out["events"] = ev[["dev", "t", "type"]] if not ev.empty else pd.DataFrame()
    for name, df in out.items():
        df["session"] = cfg.get("session", session_dir.name)
        df["experiment"] = cfg.get("experiment", "")
        df["condition"] = cfg.get("condition", "")
    return out


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Parquet needs homogeneous columns: nested values become JSON strings."""
    df = df.copy()
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return df


def write(session_dir: pathlib.Path) -> dict[str, int]:
    tdir = session_dir / "tables"
    tdir.mkdir(exist_ok=True)
    sizes = {}
    for name, df in tables(session_dir).items():
        _clean(df).to_parquet(tdir / f"{name}.parquet", index=False)
        sizes[name] = len(df)
    return sizes


def load(sessions: list[pathlib.Path], name: str) -> pd.DataFrame:
    """Concatenates one table across sessions (ingesting on the fly if needed)."""
    dfs = []
    for s in sessions:
        p = s / "tables" / f"{name}.parquet"
        if not p.exists():
            write(s)
        if p.exists():
            dfs.append(pd.read_parquet(p))
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
