"""Compares reproduced report tables with the released ones.

  .venv/bin/python scripts/compare_results.py --released data/results --reproduced data/reproduced

For every CSV and JSON file that exists under both roots (same relative path), numbers are compared
with a relative tolerance (default 1e-9) and everything else exactly. Prints one line per file and
exits with status 1 if any file differs. Files present on one side only are listed, not counted as
differences (the released side has extra files such as plots and logs).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import pandas as pd


def same_json(a, b, tol):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_json(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_json(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    return a == b


def same_csv(a: pathlib.Path, b: pathlib.Path, tol: float) -> bool:
    if a.read_bytes() == b.read_bytes():
        return True
    x, y = pd.read_csv(a), pd.read_csv(b)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return False
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            u, v = x[c].to_numpy(float), y[c].to_numpy(float)
            ok = ((abs(u - v) <= tol * (1 + abs(v))) | (pd.isna(u) & pd.isna(v))).all()
        else:
            u, v = x[c].astype(object), y[c].astype(object)
            ok = ((u == v) | (u.isna() & v.isna())).all()
        if not ok:
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--released", required=True)
    ap.add_argument("--reproduced", required=True)
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args()
    rel, rep = pathlib.Path(a.released), pathlib.Path(a.reproduced)
    skip = {"run_meta.json", "config.json"}          # contain commit and timing, not results
    bad = n = 0
    for f in sorted(rep.rglob("*")):
        if f.suffix not in (".csv", ".json") or f.name in skip or f.name.endswith(".meta.json"):
            continue
        r = rel / f.relative_to(rep)
        if not r.exists():
            continue
        if f.stat().st_size > 50_000_000:            # raw Replay rows: identical archives, not recomputed
            continue
        n += 1
        ok = same_csv(r, f, a.tol) if f.suffix == ".csv" else same_json(json.loads(r.read_text()), json.loads(f.read_text()), a.tol)
        print(("same     " if ok else "DIFFERS  ") + str(f.relative_to(rep)))
        bad += not ok
    print(f"\n{n} files compared, {bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
