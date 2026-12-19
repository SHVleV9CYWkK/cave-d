"""Per (episode, camera): candidate ranking and probe scores.

Produces ``relevance.jsonl``, the single source used by the observation-model builder, the
replay bank and the bank-consistency check:

    {"episode": 12, "camera": 3, "ranked": [cand…], "zones": [zone…], "bytes": [jpeg bytes…],
     "rel": [relevance…], "probe": [K quantised maxima], "counts": [K candidate counts]}

Ranking and quantisation follow the canonical rules in ``common`` and ``PackStore`` exactly,
so the devices and cave-bank rank the same candidates in the same order.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..common import quantize, rank_order, relevance


def build(episodes: list[dict], candidates: list[dict], img_emb: np.ndarray, txt_emb: dict[int, np.ndarray],
          K: int, cameras: list[int], keep: int = 8) -> list[dict]:
    """``img_emb`` rows follow ``candidates`` order; ``txt_emb`` maps qk → float16 vector."""
    by_fc: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, c in enumerate(candidates):
        by_fc[(c["frame"], c["camera"])].append(i)
    rows = []
    for e in episodes:
        t = txt_emb[e["qk"]]
        for cam in cameras:
            idx = by_fc.get((e["frame"], cam), [])
            if not idx:
                rows.append({"episode": e["id"], "camera": cam, "ranked": [], "zones": [], "bytes": [], "rel": [],
                             "probe": [0] * K, "counts": [0] * K})
                continue
            rel = relevance(img_emb[idx], t)
            ids = np.array([candidates[i]["cand"] for i in idx])
            order = rank_order(rel, ids)
            probe, counts = [0] * K, [0] * K
            for j, i in enumerate(idx):
                z = candidates[i]["zone"]
                if 0 <= z < K:
                    probe[z] = max(probe[z], quantize(rel[j]))
                    counts[z] += 1
            top = order[:keep]
            rows.append({"episode": e["id"], "camera": cam,
                         "ranked": [int(ids[j]) for j in top],
                         "zones": [int(candidates[idx[j]]["zone"]) for j in top],
                         "bytes": [int(candidates[idx[j]].get("bytes") or 0) for j in top],
                         "rel": [float(rel[j]) for j in top],
                         "probe": probe, "counts": counts})
    return rows


def tau_probe(rel_rows: list[dict], episodes: dict[int, dict], K: int) -> tuple[int, float]:
    """τ_P on train: maximise F1 of 'zone flagged' vs 'target in that zone'."""
    best = (128, -1.0)
    for tau in range(2, 256, 2):          # empty zones report 0, so τ ≥ 1 never flags them
        tp = fp = fn = 0
        for r in rel_rows:
            e = episodes.get(r["episode"])
            if e is None or e["split"] != "train":
                continue
            for z in range(K):
                flagged = r["probe"][z] >= tau            # same rule as OutcomeSpace.summarizeProbe
                truth = e["zone"] == z
                tp += flagged and truth
                fp += flagged and not truth
                fn += (not flagged) and truth
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[1]:
            best = (tau, f1)
    return best
