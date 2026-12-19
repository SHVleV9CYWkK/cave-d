"""Scale-out worlds (docs/records/prereg.md, "Scale-out"; Replay, appendix).

N = 4 is the E2 world. Every further device is a copy of a measured device and is written to
world.json as ``{"id": …, "model": …, "copy_of": <original id>}``; the simulator gives it the
original's service, thermal and link profiles (Sources/CaveSim/Testbed.swift,
Sources/CaveCore/DeviceCopies.swift). A new device takes the highest-numbered camera of the device
that holds the most cameras; ties go first to a device of the new device's type (the original or
another copy of it), then to the lowest id. On WildTrack's E2 world this moves camera 5 (iPhone Air
→ its copy) at N = 5, camera 3 (iPad Air → its copy) at N = 6 and camera 1 (Mac → the mini's copy)
at N = 7, where every device holds one camera.

Only cameras carry evidence, so N never exceeds the number of cameras: a donor must keep a camera.
"""

from __future__ import annotations

import copy
import pathlib

# originals copied in turn on the 4-device testbed: N = 5 iPhone Air, N = 6 iPad Air, N = 7 iPhone 13 mini
TESTBED_COPIES: tuple[int, ...] = (2, 1, 3)


def origin(dev: dict) -> int:
    """Measured device a world device stands for (itself unless it is a copy)."""
    return int(dev.get("copy_of", dev["id"]))


def add_copy(world: dict, original: int) -> tuple[dict, dict]:
    """The world with one more device, a copy of ``original``, and the move that made room for it."""
    w = copy.deepcopy(world)
    devs = {int(d["id"]): d for d in w["devices"]}
    if original not in devs or "copy_of" in devs[original]:
        raise ValueError(f"device {original} is not a measured device of this world")
    new_id = max(devs) + 1
    held: dict[int, list[int]] = {d: [] for d in devs}
    for c in w["cameras"]:
        held[int(c["device"])].append(int(c["camera"]))
    most = max(len(v) for v in held.values())
    if most < 2:
        raise ValueError(f"cannot add device {new_id}: every device holds one camera (N may not exceed the cameras)")
    tied = [d for d, v in held.items() if len(v) == most]
    same_type = [d for d in tied if origin(devs[d]) == original]
    donor = min(same_type or tied)
    cam = max(held[donor])
    for c in w["cameras"]:
        if int(c["camera"]) == cam:
            c["device"] = new_id
    w["devices"].append({"id": new_id, "model": int(devs[original]["model"]), "copy_of": original})
    w["devices"].sort(key=lambda d: int(d["id"]))
    return w, {"n": len(w["devices"]), "device": new_id, "copy_of": original, "camera": cam, "from": donor}


def scale_worlds(world: dict, copies: tuple[int, ...] = TESTBED_COPIES) -> tuple[dict[int, dict], list[dict]]:
    """Worlds for N = n0 … n0 + len(copies) (n0 = devices of ``world``, which is returned unchanged
    as N = n0) and the camera moves, one per added device."""
    if any("copy_of" in d for d in world["devices"]):
        raise ValueError("the base world already contains copies")
    out = {len(world["devices"]): copy.deepcopy(world)}
    moves = []
    w = world
    for o in copies:
        w, mv = add_copy(w, o)
        out[mv["n"]] = w
        moves.append(mv)
    return out, moves


# ---------------------------------------------------------------- N = 4 check on result files

LABELS = ["mode", "policy", "lambda", "mu", "tmax_s", "seed", "info", "staleness_ms", "asker_set", "rate_per_s", "warmup"]


def same_cells(scale_csv, ref_csv, chunksize: int = 500_000) -> dict:
    """Compares a scale-out result file (N = 4) with the rows of the reference result file that
    belong to the same cells (equal label columns). Fields are compared as written (strings).

    asks.csv: the simulator labels the asks of a λ-independent policy, simulated once for the
    whole λ grid, with the grid's first λ (0.05 in e2_main, 0.2 in the scale part). For a policy
    whose reference asks carry a single λ that the scale part does not use, λ is left out of the
    comparison; every other column must still match."""
    import numpy as np
    import pandas as pd

    a = pd.read_csv(scale_csv, dtype=str, keep_default_na=False)
    name = pathlib.Path(scale_csv).name
    res = {"file": name, "rows": len(a), "ref_rows": 0, "identical": False, "first_difference": None}
    lam_a = a.groupby("policy")["lambda"].agg(set).to_dict()
    relabel: dict[str, str] = {}               # policy → the scale part's λ (asks.csv only)
    if name == "asks.csv":
        lam_b: dict[str, set] = {}
        for c in pd.read_csv(ref_csv, dtype=str, keep_default_na=False, usecols=["policy", "lambda"], chunksize=chunksize):
            for pol, g in c.groupby("policy"):
                lam_b.setdefault(pol, set()).update(g["lambda"].unique())
        for pol, la in lam_a.items():
            lb = lam_b.get(pol, set())
            if not la <= lb and len(lb) == 1 and len(la) == 1:
                relabel[pol] = next(iter(la))
    keys = [c for c in LABELS if c != "lambda"]
    cells = a[keys].drop_duplicates()
    parts = []
    for c in pd.read_csv(ref_csv, dtype=str, keep_default_na=False, chunksize=chunksize):
        c = c.merge(cells, on=keys, how="inner")
        pol, lam = c["policy"].to_numpy(), c["lambda"].to_numpy()
        own = np.array([x in relabel for x in pol], dtype=bool)
        ok = own | np.array([y in lam_a.get(x, ()) for x, y in zip(pol, lam)], dtype=bool)
        c, own = c[ok].copy(), own[ok]
        if own.any():
            c.loc[own, "lambda"] = c.loc[own, "policy"].map(relabel)
        parts.append(c)
    b = pd.concat(parts, ignore_index=True) if parts else a.iloc[0:0]
    if list(b.columns) != list(a.columns):
        res["first_difference"] = "columns differ"
        return res
    res["ref_rows"] = len(b)
    if relabel:
        res["lambda_ignored_for"] = sorted(relabel)
    cols = list(a.columns)
    a = a.sort_values(cols, kind="stable").reset_index(drop=True)
    b = b.sort_values(cols, kind="stable").reset_index(drop=True)
    if len(a) != len(b):
        res["first_difference"] = f"{len(a)} rows vs {len(b)} reference rows in the same cells"
        return res
    diff = (a != b).any(axis=1)
    if diff.any():
        i = int(diff.idxmax())
        res["first_difference"] = {"scale": a.iloc[i].to_dict(), "reference": b.iloc[i].to_dict()}
        return res
    res["identical"] = True
    return res


def check_n4(scale_dir, e2_dir=None, e3_dir=None) -> dict:
    """prereg.md: at N = 4 the isolated part reproduces the matching e2_main cells and the
    concurrent part the matching e3_concurrency cells exactly (queries, asks, devices)."""
    scale_dir = pathlib.Path(scale_dir)
    out: dict = {}
    for part, ref in (("isolated", e2_dir), ("concurrent", e3_dir)):
        if ref is None:
            continue
        d, r = scale_dir / part / "n4", pathlib.Path(ref)
        files = [f for f in ("queries.csv", "asks.csv", "devices.csv") if (d / f).exists() and (r / f).exists()]
        if "queries.csv" not in files:
            raise FileNotFoundError(f"queries.csv missing in {d} or {r}")
        out[part] = [same_cells(d / f, r / f) for f in files]
    out["pass"] = bool(out) and all(x["identical"] for k, v in out.items() for x in v)
    return out
