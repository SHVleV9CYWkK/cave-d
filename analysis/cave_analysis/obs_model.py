"""Observation model P(o | y; θ_{g,i,r,n}) and fusion temperature α.

For every training episode and camera, the Evidence Bank answers are turned into the discrete
outcomes of P (probe threshold τ_P), T (owner model, top m) and S (asker model, top k). Counts
are smoothed towards the pooled distribution of the same (model, mode, n) over all cameras,
which is more robust than a uniform Dirichlet prior for sparse cameras. α is fitted on dev by
maximising the mean log posterior of the truth over subsets of asks.

Output ``obs_model.json`` = {zones, alpha, table: {"g-i-r-n": [[P(o|y)]]}, meta}, read by
``ObsModel.load`` in Swift.
"""

from __future__ import annotations

import numpy as np

from .bank import Bank, MixedBank, ask_outcome, probe_outcome

MODE = {"P": 0, "T": 1, "S": 2}


def episode_outcomes(e: dict, rel_by_cam: dict[int, dict], bank: Bank | MixedBank, K: int, tau: int, m: int, k: int,
                     flag_threshold: float | None) -> dict[str, int]:
    """All observable outcomes of one episode: key → outcome."""
    out = {}
    for cam, r in rel_by_cam.items():
        out[f"0-{cam}-0-0"] = probe_outcome(r["probe"], tau, K)
        for g in bank.models:
            js = bank.episode_judgments(g, e, cam, r, n=max(m, k))
            out[f"{g}-{cam}-1-{m}"] = ask_outcome(js, m, K, flag_threshold)
            out[f"{g}-{cam}-2-{k}"] = ask_outcome(js, k, K, flag_threshold)
    return out


def count_matrices(episodes: list[dict], rel: dict[int, dict[int, dict]], bank: Bank, K: int, tau: int, m: int,
                   k: int, flag_threshold: float | None, split: str = "train") -> dict[str, np.ndarray]:
    counts: dict[str, np.ndarray] = {}
    for e in episodes:
        if e["split"] != split or e["id"] not in rel:
            continue
        for key, o in episode_outcomes(e, rel[e["id"]], bank, K, tau, m, k, flag_threshold).items():
            counts.setdefault(key, np.zeros((K + 1, K + 2)))[e["zone"], o] += 1
    return counts


def smooth(counts: dict[str, np.ndarray], eta: float = 2.0) -> dict[str, list[list[float]]]:
    pooled: dict[tuple[str, str, str], np.ndarray] = {}
    for key, c in counts.items():
        g, _, r, n = key.split("-")
        pooled.setdefault((g, r, n), np.zeros_like(c))
        pooled[(g, r, n)] += c
    table = {}
    for key, c in counts.items():
        g, _, r, n = key.split("-")
        P = pooled[(g, r, n)]
        prior = (P + 1e-3) / (P + 1e-3).sum(1, keepdims=True)
        sm = c + eta * prior
        table[key] = (sm / sm.sum(1, keepdims=True)).tolist()
    return table


def fit_alpha(dev_items: list[tuple[int, list[tuple[str, int]]]], table: dict, prior: np.ndarray,
              grid=np.arange(0.2, 1.0001, 0.05)) -> tuple[float, dict]:
    """dev_items: [(y, [(key, o), …]), …]. Returns (α, {α: mean log posterior})."""
    T = {k: np.log(np.asarray(v)) for k, v in table.items()}
    scores = {}
    for a in grid:
        ll = 0.0
        for y, obs in dev_items:
            logb = np.log(prior).copy()
            for key, o in obs:
                if key in T:
                    logb += a * T[key][:, o]
            logb -= np.logaddexp.reduce(logb)
            ll += logb[y]
        scores[round(float(a), 4)] = ll / max(1, len(dev_items))
    best = max(scores, key=scores.get)
    return best, scores


def dev_items(episodes: list[dict], rel: dict[int, dict[int, dict]], bank: Bank, world: dict, K: int, tau: int,
              m: int, k: int, flag_threshold: float | None, subsets: int = 3, seed: int = 0):
    """Per dev episode: all cameras' T by their owner's model, all P, all S per model, plus
    random subsets of 2–4 asks."""
    rng = np.random.default_rng(seed)
    owner = {c["camera"]: c["device"] for c in world["cameras"]}
    model = {d["id"]: d["model"] for d in world["devices"]}
    items = []
    for e in episodes:
        if e["split"] != "dev" or e["id"] not in rel:
            continue
        outs = episode_outcomes(e, rel[e["id"]], bank, K, tau, m, k, flag_threshold)
        t_all = [(f"{model[owner[c]]}-{c}-1-{m}", outs[f"{model[owner[c]]}-{c}-1-{m}"])
                 for c in rel[e["id"]] if model.get(owner.get(c, -1), 0) in bank.models]
        if t_all:
            items.append((e["zone"], t_all))
        # all probes and all shows: the large correlated sets policies actually issue
        # (in addition to the all-T set and random subsets of 2–4 asks)
        p_all = [(f"0-{c}-0-0", outs[f"0-{c}-0-0"]) for c in rel[e["id"]]]
        items.append((e["zone"], p_all))
        for g in bank.models:
            s_all = [(f"{g}-{c}-2-{k}", outs[f"{g}-{c}-2-{k}"]) for c in rel[e["id"]]]
            items.append((e["zone"], s_all))
        keys = sorted(outs)
        for _ in range(subsets):
            n = int(rng.integers(2, 5))
            pick = rng.choice(len(keys), size=min(n, len(keys)), replace=False)
            items.append((e["zone"], [(keys[i], outs[keys[i]]) for i in pick]))
    return items


def build(episodes: list[dict], rel_rows: list[dict], bank: Bank, world: dict, K: int, tau: int, m: int = 4,
          k: int = 2, eta: float = 2.0, flag_threshold: float | None = None, alpha: float | None = None,
          source: str = "") -> tuple[dict, dict]:
    rel: dict[int, dict[int, dict]] = {}
    for r in rel_rows:
        rel.setdefault(r["episode"], {})[r["camera"]] = r
    counts = count_matrices(episodes, rel, bank, K, tau, m, k, flag_threshold)
    table = smooth(counts, eta)
    prior = np.asarray(next(e["prior"] for e in episodes))
    scores = {}
    if alpha is None:
        items = dev_items(episodes, rel, bank, world, K, tau, m, k, flag_threshold)
        alpha, scores = fit_alpha(items, table, prior) if items else (1.0, {})
    model = {"zones": K, "alpha": float(alpha), "table": table,
             "meta": {"tau_p_q": int(tau), "m": m, "k": k, "flag_threshold": flag_threshold, "source": source}}
    diag = {"train_counts": {key: int(c.sum()) for key, c in counts.items()},
            "min_train_count": int(min((c.sum() for c in counts.values()), default=0)),
            "alpha_scores": scores, "bank": bank.stats,
            "accuracy": {key: float(np.trace(c[:, 1:K + 1][:K]) / max(1, c[:K].sum())) for key, c in counts.items()}}
    return model, diag
