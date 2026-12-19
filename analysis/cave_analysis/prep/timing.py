"""Timing-only data for E1 (docs/records/deviations.md, 2026-11-24).

E1 measures how long asks take, not what the models answer, so it does not need the identity
labels that episodes are normally built from (gate G2). A timing pack holds:

* real crops of the dataset (ground-truth-box candidates, which exist for every view) for
  ``n_frames`` frames, spread over the sequence, in which every camera has ≥ ``min_all``
  candidates and the cameras E1 asks with ``m`` up to 8 have ≥ ``min_big`` (so an ask with
  ``n`` crops really judges ``n`` crops);
* query texts built with the annotation vocabulary and the episode template
  (``episodes.describe``) from random attribute combinations, tied to no identity; episodes
  have ``split = "timing"``, ``target = −1`` and a uniform prior and are never evaluated;
* zero embeddings (ranking falls back to candidate order: which crops are judged does not
  change the work) and an uninformative observation model (no table: every likelihood is flat).

Prompt length depends on the query text by a few tokens only, the image size is fixed
(224 × 448), and crop bytes are those of real crops, so service and transfer times are those
of the real experiments.
"""

from __future__ import annotations

import pathlib
from collections import Counter

import numpy as np

from ..common import write_json, write_jsonl
from .episodes import describe
from .labels import ATTRIBUTES

EMB_DIM = 8


def big_cameras(world: dict) -> list[int]:
    """First camera of every device: the cameras E1 asks with up to 8 crops (P1, P2) and the
    ones local load is generated from (``AgentNode.localCrops``)."""
    first: dict[int, int] = {}
    for c in sorted(world["cameras"], key=lambda c: c["camera"]):
        first.setdefault(c["device"], c["camera"])
    return sorted(first.values())


def select_frames(candidates: list[dict], cameras: list[int], big: list[int], n_frames: int,
                  min_all: int = 4, min_big: int = 8) -> list[int]:
    count = Counter((c["frame"], c["camera"]) for c in candidates)
    ok = [f for f in sorted({c["frame"] for c in candidates})
          if all(count[(f, c)] >= min_all for c in cameras) and all(count[(f, c)] >= min_big for c in big)]
    if len(ok) < n_frames:
        raise ValueError(f"only {len(ok)} frames have enough candidates (need {n_frames})")
    return [ok[int(i)] for i in np.linspace(0, len(ok) - 1, n_frames).round()]


def random_queries(n: int, rng: np.random.Generator) -> list[str]:
    """Distinct query texts in the episode template, from random attribute combinations."""
    keys = ["upper", "lower", "bag", "hat"]
    texts: list[str] = []
    while len(texts) < n:
        r = int(rng.integers(1, 4))
        combo = {}
        for k in sorted(rng.choice(keys, size=r, replace=False), key=keys.index):
            if k == "hat":
                combo[k] = "yes"
            elif k == "bag":
                combo[k] = str(rng.choice([v for v in ATTRIBUTES["bag"] if v != "none"]))
            else:
                combo[k] = str(rng.choice(ATTRIBUTES[k]))
        t = describe(combo)
        if t not in texts:
            texts.append(t)
    return texts


def build(candidates: list[dict], zones: dict, world: dict, out: pathlib.Path, dataset: str,
          n_frames: int = 40, per_frame: int = 2, n_queries: int = 40, seed: int = 0) -> dict:
    """Writes candidates.jsonl, emb/, queries.json, episodes.jsonl, zones.json, world.json and
    obs_model.json into ``out`` (crop paths stay relative to the candidates' folder: pack with
    ``pack --crops-root``). Returns a summary."""
    rng = np.random.default_rng(seed)
    cams = sorted(c["camera"] for c in world["cameras"])
    frames = select_frames(candidates, cams, big_cameras(world), n_frames)
    keep = set(frames)
    cands = [c for c in candidates if c["frame"] in keep]
    texts = random_queries(n_queries, rng)
    K = int(zones["K"])
    prior = [1.0 / (K + 1)] * (K + 1)
    eps = []
    for f in frames:
        for _ in range(per_frame):
            qk = int(rng.integers(len(texts)))
            eps.append({"id": len(eps), "dataset": dataset, "frame": int(f), "target": -1, "zone": K, "qk": qk,
                        "text": texts[qk], "attrs": {}, "distractors": 0, "split": "timing",
                        "cluster": f"timing-{f}", "prior": prior})
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "candidates.jsonl", cands)
    (out / "emb").mkdir(exist_ok=True)
    np.zeros((len(cands), EMB_DIM), "<f2").tofile(out / "emb" / "img_emb.f16")
    np.zeros((len(texts), EMB_DIM), "<f2").tofile(out / "emb" / "txt_emb.f16")
    write_json(out / "emb" / "emb_meta.json", {"model": "none (timing pack: zero embeddings)", "dim": EMB_DIM,
                                               "images": len(cands), "texts": len(texts)})
    write_json(out / "queries.json", {"queries": [{"qk": i, "text": t} for i, t in enumerate(texts)]})
    write_jsonl(out / "episodes.jsonl", eps)
    write_json(out / "zones.json", zones)
    write_json(out / "world.json", world)
    write_json(out / "obs_model.json", {"zones": K, "alpha": 1.0, "table": {},
                                        "meta": {"m": world.get("m", 4), "k": world.get("k", 2),
                                                 "source": "timing pack: uninformative"}})
    per_view = Counter((c["frame"], c["camera"]) for c in cands)
    return {"frames": len(frames), "episodes": len(eps), "queries": len(texts), "candidates": len(cands),
            "min_per_view": {int(c): int(min(per_view[(f, c)] for f in frames)) for c in cams},
            "mean_crop_bytes": float(np.mean([c["bytes"] for c in cands if c.get("bytes")]))}
