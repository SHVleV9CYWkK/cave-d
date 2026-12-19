"""``replay_bank.jsonl`` for the simulator: what the models really answered.

One line per episode::

    {"episode": 12,
     "cams": [{"camera": 0, "probe": [K], "counts": [K],
               "judge": {"8": [[zone, answer, pyes], …top-4 in rank order], "4": …},
               "crop_bytes": [jpeg bytes of the top candidates]}, …],
     "synth": {"4": zone | K (none) | K+1 (unparseable), "8": …},
     "desc_bytes": mean UTF-8 bytes of a description}
"""

from __future__ import annotations

import pathlib

import numpy as np

from .bank import Bank, MixedBank
from .common import iter_jsonl


def build(episodes: list[dict], rel_rows: list[dict], bank: Bank | MixedBank, synth_files: dict[int, pathlib.Path] | None = None,
          desc_files: dict[int, pathlib.Path] | None = None, top: int = 4, splits: set[str] | None = None) -> list[dict]:
    rel: dict[int, list[dict]] = {}
    for r in rel_rows:
        rel.setdefault(r["episode"], []).append(r)
    synth: dict[int, dict[str, int]] = {}
    for g, p in (synth_files or {}).items():
        if pathlib.Path(p).exists():
            for r in iter_jsonl(p):
                synth.setdefault(int(r["episode"]), {})[str(g)] = int(r["answer"])
    desc_bytes = None
    lens = []
    for p in (desc_files or {}).values():
        if pathlib.Path(p).exists():
            lens += [len(str(r.get("text", "")).encode()) for r in iter_jsonl(p)]
    if lens:
        desc_bytes = float(np.mean(lens))
    out = []
    for e in episodes:
        if splits and e["split"] not in splits:
            continue
        cams = []
        for r in sorted(rel.get(e["id"], []), key=lambda r: r["camera"]):
            judge = {}
            for g in bank.models:
                js = bank.episode_judgments(g, e, r["camera"], r, n=top)
                judge[str(g)] = [[z, a] if p is None else [z, a, round(p, 6)] for z, a, p in js]
            cams.append({"camera": r["camera"], "probe": r["probe"], "counts": r["counts"], "judge": judge,
                         "crop_bytes": r["bytes"][:top]})
        row = {"episode": e["id"], "cams": cams}
        if e["id"] in synth:
            row["synth"] = synth[e["id"]]
        if desc_bytes is not None:
            row["desc_bytes"] = desc_bytes
        out.append(row)
    return out
