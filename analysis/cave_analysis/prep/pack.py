"""Device data packs.

Each device receives only the cameras it hosts ("raw frames never leave the device"); the
Mac's ``pack_all`` holds every camera and is what cave-bank reads, so the Evidence Bank and
the devices use identical candidate ids, crops, embeddings and ranking.

    pack/
      pack_meta.json  candidates.jsonl  img_emb.f16  queries.json  zones.json  world.json
      episodes.jsonl  obs_model.json  cost_init.json  crops/  frames/ (optional, E7)
      decide_beliefs.json (optional, E7 decide() benchmark)

Identity labels (pid) are stripped: devices never see ground truth.
"""

from __future__ import annotations

import os
import pathlib
import shutil

import numpy as np

from ..common import read_json, write_json, write_jsonl


def _link_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build(out: pathlib.Path, root: pathlib.Path, dataset: str, cameras: list[int], candidates: list[dict],
          img_emb: np.ndarray, queries: list[dict], txt_emb: np.ndarray, zones: dict, world: dict,
          episodes: list[dict], extra_files: dict[str, pathlib.Path] | None = None,
          frames: list[pathlib.Path] | None = None, embedding_model: str = "MobileCLIP-S2") -> dict:
    """``root`` contains ``crops/``; ``txt_emb`` rows follow ``queries`` (qk order)."""
    out.mkdir(parents=True, exist_ok=True)
    keep = [i for i, c in enumerate(candidates) if c["camera"] in set(cameras)]
    rows = []
    for j, i in enumerate(keep):
        c = candidates[i]
        rows.append({"idx": j, "frame": c["frame"], "camera": c["camera"], "cand": c["cand"], "zone": c["zone"],
                     "bbox": c["bbox"], "crop": c["crop"], "bytes": c.get("bytes")})
        _link_or_copy(root / c["crop"], out / c["crop"])
    write_jsonl(out / "candidates.jsonl", rows)
    img_emb[keep].astype("<f2").tofile(out / "img_emb.f16")
    dim = int(img_emb.shape[1])
    write_json(out / "queries.json", {"dim": dim, "queries": [
        {"qk": q["qk"], "text": q["text"], "emb": [float(x) for x in txt_emb[q["qk"]].astype(np.float16)]}
        for q in queries]})
    write_json(out / "zones.json", zones)
    write_json(out / "world.json", world)
    write_jsonl(out / "episodes.jsonl", [{k: v for k, v in e.items() if k != "attrs"} for e in episodes])
    for name, src in (extra_files or {}).items():
        if src is not None and pathlib.Path(src).exists():
            shutil.copy2(src, out / name)
    for f in frames or []:
        _link_or_copy(f, out / "frames" / f.name)
    sizes = [r["bytes"] for r in rows if r.get("bytes")]
    meta = {"dataset": dataset, "dim": dim, "count": len(rows), "cameras": sorted(cameras),
            "zones": int(zones["K"]), "crop_w": 224, "crop_h": 448, "embedding_model": embedding_model,
            "mean_crop_bytes": float(np.mean(sizes)) if sizes else None}
    write_json(out / "pack_meta.json", meta)
    return meta


def default_assignment(n_cams: int, family: str = "qwen3-vl") -> dict:
    """Camera → device and device → model of the 4-device testbed.

    0 MacBook Pro (largest model), 1 iPad Air and 2 iPhone Air (middle), 3 iPhone 13 mini
    (smallest, or 0 if it cannot run one); tags per family in `models.FAMILIES`. The last camera
    goes to the mini; the rest alternate in pairs.
    """
    from ..models import FAMILIES
    owner = {}
    for c in range(n_cams):
        owner[c] = 3 if c == n_cams - 1 else min(2, c // 2)
    return {"owner": owner, "models": dict(FAMILIES[family])}


def world_from_pack(pack: pathlib.Path) -> dict:
    return read_json(pack / "world.json")
