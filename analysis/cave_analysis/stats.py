"""Statistics.

All policies run on the same episodes and seeds, so comparisons are paired. Confidence
intervals come from a bootstrap over clusters (identity × time block), 10 000 resamples; the
p-value is twice the fraction of resampled differences on the other side of zero; the main
hypotheses are Holm-corrected. Real-device experiments additionally fit a mixed model with
day as a random effect (statsmodels, optional).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def paired_cluster_bootstrap(df: pd.DataFrame, a: str, b: str, metric: str = "net", B: int = 10_000,
                             seed: int = 0, unit: str = "cluster", pair_on=("cluster", "episode")) -> dict:
    """Mean of (a − b) per paired unit, its 95 % CI and bootstrap p-value.

    ``df`` has one row per (pair keys …, policy); rows with extra keys (seed, asker, λ, …)
    should be averaged or filtered by the caller.
    """
    w = df.pivot_table(index=list(pair_on), columns="policy", values=metric, aggfunc="mean")
    if a not in w or b not in w:
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "p_greater": np.nan, "n_clusters": 0, "n": 0}
    w = w[[a, b]].dropna()
    d = (w[a] - w[b]).groupby(level=pair_on.index(unit)).agg(["sum", "count"])
    s, n = d["sum"].to_numpy(), d["count"].to_numpy()
    if len(d) == 0:
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "p_greater": np.nan, "n_clusters": 0, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    est = s.sum() / n.sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    # p_greater: one-sided bootstrap p-value for a − b > 0 (prereg-v2 B2)
    return {"diff": float(est), "lo": float(lo), "hi": float(hi), "p": float(min(1.0, p)),
            "p_greater": float((boots <= 0).mean()), "n_clusters": int(len(d)), "n": int(n.sum())}


def cluster_bootstrap_mean(values: pd.Series, clusters: pd.Series, B: int = 10_000, seed: int = 0) -> dict:
    g = pd.DataFrame({"v": values, "c": clusters}).groupby("c")["v"].agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(B, len(g)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return {"mean": float(s.sum() / n.sum()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "n_clusters": int(len(g))}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def spearman(x, y) -> float:
    from scipy.stats import spearmanr

    r = spearmanr(x, y)
    return float(r.statistic if hasattr(r, "statistic") else r.correlation)


def mixed_effects(df: pd.DataFrame, formula: str = "net ~ policy", group: str = "day", vc: dict | None = None):
    """Optional: net ~ policy + (1 | day) + (1 | cluster) (requires statsmodels)."""
    import statsmodels.formula.api as smf

    vc = vc or {"cluster": "0 + C(cluster)"}
    return smf.mixedlm(formula, df, groups=df[group], vc_formula=vc).fit()


def pareto_auc(df: pd.DataFrame, x: str = "mean_elapsed_s", y: str = "mean_utility") -> float:
    """Area under the utility–latency frontier traced by the λ sweep (trapezoid over sorted x)."""
    d = df.sort_values(x)
    if len(d) < 2:
        return float("nan")
    xs, ys = d[x].to_numpy(), np.maximum.accumulate(d[y].to_numpy())
    return float(np.trapezoid(ys, xs) if hasattr(np, "trapezoid") else np.trapz(ys, xs))
