"""Query (episode) generation.

* A positive episode names 1–3 human-labelled attributes of an identity present in the frame;
  its truth is the zone of that identity's annotated ground position.
* A negative episode (truth y = K, target absent) uses an attribute combination of an identity
  absent from the frame such that nobody in the frame matches it; ≈25 % of episodes.
* Difficulty = number of other people in the frame matching the description (distractors);
  sampling is stratified over {0, 1, ≥2} distractors and negatives.
* Splits are disjoint in identity *and* in time block (40 frames): identities and blocks are
  each assigned to train/dev/test, and an episode is kept only if both agree. The statistical
  unit is the cluster identity × time block.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

from .labels import UNKNOWN

SPLITS = ("train", "dev", "test")


def describe(attrs: dict) -> str:
    parts = []
    if "upper" in attrs:
        parts.append(f"{attrs['upper']} upper clothing")
    if "lower" in attrs:
        parts.append(f"{attrs['lower']} lower clothing")
    if "bag" in attrs:
        parts.append(f"carrying a {attrs['bag']}")
    if "hat" in attrs:
        parts.append("wearing a hat")
    return ", ".join(parts)


def usable(attrs: dict) -> dict:
    """Attributes that can appear in a description."""
    out = {}
    for k in ("upper", "lower"):
        if attrs.get(k, UNKNOWN) not in (UNKNOWN, "", None):
            out[k] = attrs[k]
    if attrs.get("bag") not in (UNKNOWN, "none", "", None):
        out["bag"] = attrs["bag"]
    if attrs.get("hat") == "yes":
        out["hat"] = "yes"
    return out


def _matches(attrs_of: dict, pid: int, combo: dict) -> bool:
    a = attrs_of.get(pid, {})
    return all(a.get(k) == v for k, v in combo.items())


def assign_groups(items: list, fractions: tuple[float, float, float], rng) -> dict:
    items = list(items)
    rng.shuffle(items)
    n = len(items)
    c1 = int(round(fractions[0] * n))
    c2 = c1 + int(round(fractions[1] * n))
    return {x: ("train" if i < c1 else "dev" if i < c2 else "test") for i, x in enumerate(items)}


def generate(frames: list[int], people: dict[int, dict[int, int]], attrs_of: dict[int, dict], K: int,
             dataset: str, n_target: dict[str, int], neg_ratio: float = 0.25, block_frames: int = 40,
             fractions=(0.6, 0.2, 0.2), max_attrs: int = 3, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """
    frames:   frame numbers in temporal order
    people:   frame → {pid: zone (−1 outside every zone)}
    attrs_of: pid → raw labels (identity_attrs.csv row)
    n_target: split → number of episodes to sample
    Returns (episodes, queries).
    """
    rng = np.random.default_rng(seed)
    attrs_of = {p: usable(a) for p, a in attrs_of.items()}
    block_of = {f: i // block_frames for i, f in enumerate(frames)}
    pid_split = assign_groups(sorted(attrs_of), fractions, rng)
    block_split = assign_groups(sorted(set(block_of.values())), fractions, rng)

    pools: dict[str, dict[str, list[dict]]] = {s: defaultdict(list) for s in SPLITS}
    for f in frames:
        present = people.get(f, {})
        bs = block_split[block_of[f]]
        # positives
        for pid, zone in present.items():
            if zone < 0 or pid not in attrs_of or pid_split[pid] != bs:
                continue
            keys = sorted(attrs_of[pid])
            for r in range(1, min(max_attrs, len(keys)) + 1):
                for combo_keys in itertools.combinations(keys, r):
                    combo = {k: attrs_of[pid][k] for k in combo_keys}
                    d = sum(_matches(attrs_of, o, combo) for o in present if o != pid)
                    stratum = "d0" if d == 0 else "d1" if d == 1 else "d2"
                    pools[bs][stratum].append(dict(frame=f, target=pid, zone=zone, attrs=combo, distractors=d,
                                                   cluster=f"{pid}-{block_of[f]}"))
        # negatives: identities of the same split absent from this frame
        for pid in sorted(attrs_of):
            if pid in present or pid_split[pid] != bs:
                continue
            keys = sorted(attrs_of[pid])
            for r in range(1, min(max_attrs, len(keys)) + 1):
                for combo_keys in itertools.combinations(keys, r):
                    combo = {k: attrs_of[pid][k] for k in combo_keys}
                    if any(_matches(attrs_of, o, combo) for o in present):
                        continue
                    pools[bs]["neg"].append(dict(frame=f, target=-1, zone=K, attrs=combo, distractors=0,
                                                 cluster=f"{pid}-{block_of[f]}"))

    def take(pool: list[dict], n: int) -> list[dict]:
        """Round-robin over clusters so that no cluster dominates a stratum."""
        by_c: dict[str, list[dict]] = defaultdict(list)
        for e in pool:
            by_c[e["cluster"]].append(e)
        for v in by_c.values():
            rng.shuffle(v)
        order = sorted(by_c)
        rng.shuffle(order)
        out = []
        while len(out) < n and any(by_c[c] for c in order):
            for c in order:
                if by_c[c] and len(out) < n:
                    out.append(by_c[c].pop())
        return out

    episodes = []
    for s in SPLITS:
        n = n_target.get(s, 0)
        n_neg = int(round(neg_ratio * n))
        n_pos = n - n_neg
        chosen = take(pools[s]["neg"], n_neg)
        per = n_pos // 3
        for i, st in enumerate(("d0", "d1", "d2")):
            chosen += take(pools[s][st], per + (n_pos - 3 * per if i == 0 else 0))
        for e in chosen:
            e["split"] = s
        episodes += chosen

    # queries
    texts = sorted({describe(e["attrs"]) for e in episodes})
    qk = {t: i for i, t in enumerate(texts)}
    # prior: empirical on train (absent = negative share; zones ∝ train occupancy, +1 smoothing)
    train = [e for e in episodes if e["split"] == "train"]
    occ = np.ones(K)
    for e in train:
        if e["zone"] < K:
            occ[e["zone"]] += 1
    p_abs = sum(e["zone"] == K for e in train) / max(1, len(train)) if train else neg_ratio
    prior = list(np.r_[(1 - p_abs) * occ / occ.sum(), p_abs])

    episodes.sort(key=lambda e: (SPLITS.index(e["split"]), e["frame"], e["cluster"], describe(e["attrs"])))
    out = []
    for i, e in enumerate(episodes):
        t = describe(e["attrs"])
        out.append(dict(id=i, dataset=dataset, frame=int(e["frame"]), target=int(e["target"]), zone=int(e["zone"]),
                        qk=qk[t], text=t, attrs=e["attrs"], distractors=int(e["distractors"]), split=e["split"],
                        cluster=e["cluster"], prior=[float(x) for x in prior]))
    queries = [{"qk": i, "text": t} for i, t in enumerate(texts)]
    return out, queries


def split_summary(episodes: list[dict]) -> dict:
    out = {}
    for s in SPLITS:
        es = [e for e in episodes if e["split"] == s]
        out[s] = {"episodes": len(es), "clusters": len({e["cluster"] for e in es}),
                  "negatives": sum(e["target"] < 0 for e in es),
                  "distractors": {k: sum((e["distractors"] if e["target"] >= 0 else -1) == k for e in es) for k in (0, 1)}
                  | {"2+": sum(e["target"] >= 0 and e["distractors"] >= 2 for e in es)}}
    return out
