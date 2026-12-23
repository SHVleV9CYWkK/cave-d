"""Fusing the judges' probabilities instead of their answers (exploratory; paper table "Fusing probabilities").

Development split only; no test data is read. Every owner's four-crop judgment is obtained free of time.
Rows: the prior; yes / no answers with the registered observation model; P(yes) with the soft likelihood below;
a perfect judge that recognises the target (Track C, q = 1).

Soft likelihood of one camera: L(absent) = 1; L(zone z) = 1 − ρ + ρ · mean over its crops in z of f1(P(yes)) / f0(P(yes)),
and 1 for a zone without a crop. f1 and f0 are histograms of logit P(yes) for the target and for other crops
(train, one added count per bin), ρ the train share of views showing the target's zone in which the target is among the
four crops. The cameras are fused with one exponent α.

Gain: mean utility of the best action under the posterior, minus that of the best action under the prior, with a cluster
bootstrap interval. Log posterior: mean over dev of the truth's log posterior, α fitted on the other half of the dev
clusters (grid 0–3). Accuracy and gain use the α of the released model files, or the one fitted on all of dev for P(yes).

Run from the repository root:  PYTHONPATH=analysis .venv/bin/python scripts/x_fusion.py [OUT]
→ OUT/fusion.json (default data/results/x_report)
"""
import collections
import json
import pathlib
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from cave_analysis import stats                                  # noqa: E402
from cave_analysis.common import outcome, read_jsonl, t1_utility  # noqa: E402

D = pathlib.Path("data/wildtrack")
M = 4                                                             # crops per remote judgment
BINS = np.linspace(-12, 12, 25)
GRID = np.round(np.arange(0.0, 3.0001, 0.05), 4)

eps = [e for e in read_jsonl(D / "episodes.jsonl") if e["split"] in ("train", "dev")]
prior = np.asarray(eps[0]["prior"])
K = len(prior) - 1
U = t1_utility(K)
rel = collections.defaultdict(dict)
for r in read_jsonl(D / "relevance.jsonl"):
    rel[r["episode"]][r["camera"]] = r
world = json.loads((D / "world.json").read_text())
model_of = {d["id"]: d["model"] for d in world["devices"]}
judge = {c["camera"]: model_of[c["device"]] for c in world["cameras"]}            # camera → its owner's model
bank = {g: {(r["crop"], r["qk"]): (r["answer"], r["pyes"]) for r in read_jsonl(D / f"bank_{g}.jsonl")} for g in set(judge.values())}
person = {(c["frame"], c["camera"], c["cand"]): c["pid"] for c in read_jsonl(D / "candidates.jsonl")}
dev = [e for e in eps if e["split"] == "dev"]
truth = np.array([e["zone"] for e in dev])
half = np.array([zlib.crc32(e["cluster"].encode()) % 2 for e in dev])


def crops(e, cam, g):
    """[(zone, says yes, P(yes), is the target)] of the four crops that model g judged."""
    r = rel[e["id"]][cam]
    out = []
    for c, z in list(zip(r["ranked"], r["zones"]))[:M]:
        a, p = bank[g].get((f"{e['frame']}_{cam}_{c}", e["qk"]), (2, -1))
        out.append((z, a == 1, p if p >= 0 else float(a == 1), person[(e["frame"], cam, c)] == e["target"]))
    return out


def discrete(path, says_yes):
    """Summed log-likelihood per dev episode under a released observation model (α not applied), and its α."""
    m = json.loads(pathlib.Path(path).read_text())
    T = {k: np.log(np.asarray(v)) for k, v in m["table"].items()}
    L = [sum(T[f"{judge[c]}-{c}-1-{M}"][:, outcome([z for z, *v in crops(e, c, judge[c]) if says_yes(v) and z >= 0], K)] for c in rel[e["id"]])
         for e in dev]
    return np.array(L), m["alpha"]


def soft():
    logit = lambda p: np.log((q := min(max(p, 1e-6), 1 - 1e-6)) / (1 - q))
    ratio, share = {}, {}
    for g in bank:
        h = {True: np.ones(len(BINS) + 1), False: np.ones(len(BINS) + 1)}
        n, hit = collections.Counter(), collections.Counter()
        for e in eps:
            if e["split"] != "train":
                continue
            for c in rel[e["id"]]:
                cs = crops(e, c, g)
                for _, _, p, t in cs:
                    h[t][np.digitize(logit(p), BINS)] += 1
                if e["zone"] < K and e["zone"] in rel[e["id"]][c]["zones"]:
                    n[c] += 1
                    hit[c] += any(t for *_, t in cs)
        ratio[g] = (h[True] / h[True].sum()) / (h[False] / h[False].sum())
        share[g] = {c: hit[c] / max(1, n[c]) for c in judge}
    L = np.zeros((len(dev), K + 1))
    for i, e in enumerate(dev):
        for c in rel[e["id"]]:
            g = judge[c]
            cs = crops(e, c, g)
            for z in {x[0] for x in cs if x[0] >= 0}:
                L[i, z] += np.log(1 - share[g][c] + share[g][c] * np.mean([ratio[g][np.digitize(logit(p), BINS)] for zz, _, p, _ in cs if zz == z]))
    return L


def log_post(L, a, rows=slice(None)):
    b = np.log(prior) + a * L[rows]
    b = b - np.logaddexp.reduce(b, axis=1, keepdims=True)
    return b


def row(L, alpha=None):
    lp = lambda a, rows: log_post(L, a, rows)[np.arange(rows.sum()), truth[rows]].mean()
    fit = lambda rows: max(GRID, key=lambda a: lp(a, rows))
    cross = sum(lp(fit(half != h), half == h) * (half == h).sum() for h in (0, 1)) / len(dev)
    a = fit(half >= 0) if alpha is None else alpha
    b = np.exp(log_post(L, a))
    gain = U[np.argmax(b @ U.T, axis=1), truth] - U[int(np.argmax(U @ prior)), truth]
    g = stats.cluster_bootstrap_mean(pd.Series(gain), pd.Series([e["cluster"] for e in dev]))
    return {"alpha": float(a), "gain": g["mean"], "lo": g["lo"], "hi": g["hi"], "log_posterior": float(cross), "accuracy": float((b.argmax(1) == truth).mean())}


out = {"split": "dev", "episodes": len(dev), "clusters": len({e["cluster"] for e in dev}),
       "prior": {"log_posterior": float(np.log(prior[truth]).mean()), "accuracy": float((prior.argmax() == truth).mean())},
       "answers": row(*discrete(D / "obs_model.json", lambda v: v[0])),
       "probabilities": row(soft()),
       "perfect": row(*discrete(D / "track_c/q1/obs_model.json", lambda v: v[2]))}
O = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/results/x_report")
O.mkdir(parents=True, exist_ok=True)
(O / "fusion.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
