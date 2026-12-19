"""Shared helpers: I/O, provenance sidecars, and conventions that must match the Swift code.

Conventions mirrored from ``Sources/CaveCore`` (see docs/DATA_FORMATS.md):

* hypotheses ``y in {0..K-1}`` are zones, ``y == K`` means the target is absent;
* outcomes ``o in {0..K+1}``: 0 = no zone flagged, ``z+1`` = only zone z flagged,
  ``K+1`` = several zones flagged (:func:`outcome`);
* relevance is quantised to 0..255 by :func:`quantize` (``ScoreQuantizer``);
* candidates are ranked by :func:`rank_key` (``PackStore.ranked``).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import pathlib
import subprocess
from typing import Any, Iterable, Iterator

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- I/O

def read_jsonl(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> int:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, separators=(",", ":"), default=_json_default) + "\n")
            n += 1
    return n


def read_json(path: str | os.PathLike) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | os.PathLike, obj: Any) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=_json_default)
        f.write("\n")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pathlib.Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


# ---------------------------------------------------------------- provenance

def sha256_file(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty", "--abbrev=40"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def rel(path: str | os.PathLike) -> str:
    """Path relative to the repository (never absolute: absolute paths leak user names)."""
    p = pathlib.Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return p.name


def write_meta(output: str | os.PathLike, script: str, inputs: Iterable[str | os.PathLike] = (),
               params: dict | None = None) -> None:
    """Writes ``<output>.meta.json``: script, commit, input hashes, parameters."""
    ins = {}
    for p in inputs:
        p = pathlib.Path(p)
        if p.is_file():
            ins[rel(p)] = sha256_file(p)
        elif p.is_dir():
            ins[rel(p)] = "directory"
        else:
            ins[rel(p)] = "missing"
    meta = {
        "script": script,
        "git": git_commit(),
        "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": ins,
        "params": params or {},
    }
    out = pathlib.Path(output)
    write_json(out.with_name(out.name + ".meta.json"), meta)


# ---------------------------------------------------------------- conventions shared with Swift

def outcome(flagged: Iterable[int], K: int) -> int:
    zs = {int(z) for z in flagged if 0 <= int(z) < K}
    if not zs:
        return 0
    if len(zs) == 1:
        return next(iter(zs)) + 1
    return K + 1


def quantize(cos: float) -> int:
    """ScoreQuantizer.quantize: the Swift side converts to Float32 first."""
    x = (float(np.float32(cos)) + 1.0) / 2.0 * 255.0
    return int(max(0, min(255, math.floor(x + 0.5))))


def rank_key(rel_value: float) -> int:
    return int(math.floor(rel_value * 1e6 + 0.5))


def relevance(img_f16: np.ndarray, txt_f16: np.ndarray) -> np.ndarray:
    """Canonical relevance: float16 embeddings, products and sums in float64.

    ``img_f16``: (n, d) float16, ``txt_f16``: (d,) float16. Returns (n,) float64.
    """
    return img_f16.astype(np.float64) @ txt_f16.astype(np.float64)


def rank_order(rel_values: np.ndarray, cand_ids: np.ndarray) -> np.ndarray:
    """Indices sorted by rank_key descending, then candidate id ascending."""
    keys = np.array([rank_key(v) for v in rel_values], dtype=np.int64)
    return np.lexsort((np.asarray(cand_ids), -keys))


def t1_utility(K: int, v: dict | None = None) -> np.ndarray:
    """U[a, y] of the T1 task; actions: dispatch 0..K-1, escalate, none."""
    d = dict(hit=1.0, wrongZone=-0.3, falseDispatch=-0.3, escalatePresent=0.3,
             escalateAbsent=-0.2, miss=-1.0, correctReject=0.0)
    d.update(v or {})
    U = np.zeros((K + 2, K + 1))
    for a in range(K + 2):
        for y in range(K + 1):
            absent = y == K
            if a < K:
                U[a, y] = d["falseDispatch"] if absent else (d["hit"] if a == y else d["wrongZone"])
            elif a == K:
                U[a, y] = d["escalateAbsent"] if absent else d["escalatePresent"]
            else:
                U[a, y] = d["correctReject"] if absent else d["miss"]
    return U


def jsonable_world(zones: int, owner: dict[int, int], models: dict[int, int], m: int = 4, k: int = 2,
                   crop_bytes: float = 30000.0, text_bytes: float = 120.0) -> dict:
    """world.json in the format World (Swift) decodes."""
    return {
        "zones": zones,
        "cameras": [{"camera": int(c), "device": int(d)} for c, d in sorted(owner.items())],
        "devices": [{"id": int(d), "model": int(g)} for d, g in sorted(models.items())],
        "m": m, "k": k, "crop_bytes": float(crop_bytes), "text_bytes": float(text_bytes),
    }
