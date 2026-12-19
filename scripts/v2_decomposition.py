"""Decomposition of Track R on the test split (prereg.md v2 §6, descriptive; §7 reference line).

Follows the dev diagnostics of 2026-12-16 (docs/records/data_prep.md, "Dev-split checks behind
pre-registration version 2"), evaluated on test with models fitted on train / dev only:

1. Retrieval: per present-target test episode and camera, is the target visible (any candidate of
   that frame and camera has its identity), among the top 4 candidates, and is that candidate's zone
   the episode zone.
2. Judge error: TPR / FPR of the plain answer on the top-4 crops (identity truth: yes ⇔ the crop is
   the target), per model on all cameras and for the owners' models on their own cameras; all test
   episodes and unique-or-absent ones (registered distractors = 0, or target absent).
3. Utility scale (T1 matrix): realised gain per query over no ask of (a) all seven owners' T asks free
   and (b) the best single T ask (the camera with the highest model-based one-step VoI from the
   prior, as in the screening), against its time cost λ · (a + c·4) of the owner's judge profile at
   thermal level 0 (data/profiles/cost_init.json), at λ 0.005 and 0.05. Evidence: the real judges
   with the registered Track R model (data/wildtrack/obs_model.json) and a perfect identity judge with
   the Track C q = 1 model (data/wildtrack/track_c/q1/obs_model.json); both fitted on train / dev.
4. Synthetic judge on the real retrieval (§7 reference line, recomputed on test): yes with probability
   TPR on the target crop and FPR on the other top-4 crops, independent draws (seed 0); counts from
   train (η = 2), prior from train zone occupancy, α on dev (grid 0.2–1.0, all-T log posterior),
   gains realised on test. Identity truth throughout (the dev check used attribute truth, which equals
   identity truth on unique-or-absent episodes).

95 % intervals: cluster bootstrap over test clusters, B = 2 000, seed 0.
Run from the repository root:  PYTHONPATH=analysis .venv/bin/python scripts/v2_decomposition.py [--out DIR]
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "analysis")
from cave_analysis import obs_model as om                      # noqa: E402
from cave_analysis.bank import Bank, MixedBank, outcome         # noqa: E402
from cave_analysis.common import read_json, read_jsonl, t1_utility   # noqa: E402

D = pathlib.Path("data/wildtrack")
LAMBDAS = (0.005, 0.05)
B = 2000

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/results/v2_decomposition")
args = ap.parse_args()
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)

eps = read_jsonl(D / "episodes.jsonl")
world = read_json(D / "world.json")
K = world["zones"]
owner = {c["camera"]: c["device"] for c in world["cameras"]}
mdl = {d["id"]: d["model"] for d in world["devices"]}
tau = int(read_json(D / "probe_threshold.json")["tau_p_q"]) if (D / "probe_threshold.json").exists() else 150
rel = collections.defaultdict(dict)
for r in read_jsonl(D / "relevance.jsonl"):
    rel[r["episode"]][r["camera"]] = r
pid = {(c["frame"], c["camera"], c["cand"]): c["pid"] for c in read_jsonl(D / "candidates.jsonl")}
visible = {(f, c, p) for (f, c, _), p in pid.items()}
bank = Bank({g: D / f"bank_{g}.jsonl" for g in (2, 4, 8)})
perfect = MixedBank(bank, 1.0, pid)
prof = {d["id"]: d["service"]["judge"][0] for d in read_json("data/profiles/cost_init.json")["devices"]}
U = t1_utility(K)
test = [e for e in eps if e["split"] == "test" and e["id"] in rel]
uoa = lambda e: e["target"] < 0 or e.get("distractors", 0) == 0
rng0 = np.random.default_rng(0)


def boot(x, cl, seed=0):
    x, cl = np.asarray(x, float), np.asarray(cl)
    uc = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in uc}
    rng = np.random.default_rng(seed)
    bs = [x[np.concatenate([idx[c] for c in rng.choice(uc, size=len(uc))])].mean() for _ in range(B)]
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


res = {"split": "test", "episodes": len(test)}

# 1 retrieval
st = collections.Counter()
cams_with = collections.Counter()
for e in test:
    if e["zone"] == K:
        continue
    n = 0
    for c, r in rel[e["id"]].items():
        top = r["ranked"][:4]
        ids = [pid.get((e["frame"], c, x)) for x in top]
        st["views"] += 1
        if (e["frame"], c, e["target"]) not in visible:
            st["not visible"] += 1
            continue
        st["visible"] += 1
        if e["target"] in ids:
            n += 1
            st["in top 4"] += 1
            st["zone right"] += int(r["zones"][:4][ids.index(e["target"])] == e["zone"])
    cams_with[n] += 1
res["retrieval"] = {"present_episodes": sum(cams_with.values()), **{k: int(v) for k, v in st.items()},
                    "share_in_top4_where_visible": st["in top 4"] / max(1, st["visible"]),
                    "share_zone_right_when_in_top4": st["zone right"] / max(1, st["in top 4"]),
                    "cameras_with_target_in_top4": {int(k): int(v) for k, v in sorted(cams_with.items())}}

# 2 judge error (plain answer, identity truth)
judge = {}
for subset, keep in (("all", lambda e: True), ("unique_or_absent", uoa)):
    for g in (2, 4, 8):
        for scope in ("all cameras", "own cameras"):
            tp = fn = fp = tn = uns = 0
            for e in test:
                if not keep(e):
                    continue
                for c, r in rel[e["id"]].items():
                    if scope == "own cameras" and mdl[owner[c]] != g:
                        continue
                    for (z, a, p), x in zip(bank.episode_judgments(g, e, c, r, n=4), r["ranked"][:4]):
                        t = e["target"] >= 0 and pid.get((e["frame"], c, x)) == e["target"]
                        uns += a == 2
                        if t:
                            tp += a == 1; fn += a != 1
                        else:
                            fp += a == 1; tn += a != 1
            if scope == "own cameras" and tp + fn + fp + tn == 0:
                continue
            judge[f"{subset}|{g}|{scope}"] = {"tpr": tp / max(1, tp + fn), "fpr": fp / max(1, fp + tn),
                                              "targets": tp + fn, "others": fp + tn, "unsure": int(uns)}
res["judge"] = judge


# 3 utility scale with the registered models
def scale(model_path, bk, label):
    m = read_json(model_path)
    T = {k: np.log(np.asarray(v)) for k, v in m["table"].items()}
    alpha = m["alpha"]
    prior = np.asarray(test[0]["prior"])
    lp0 = np.log(prior)
    dec = lambda lb: int(np.argmax(U @ np.exp(lb - np.logaddexp.reduce(lb))))
    a0 = dec(lp0)
    base = (U @ prior).max()
    tkey = lambda c: f"{mdl[owner[c]]}-{c}-1-4"
    vois = {}
    for c in owner:
        L = np.exp(T[tkey(c)])
        v = 0.0
        for o in range(L.shape[1]):
            po = float(prior @ L[:, o])
            if po > 0:
                post = prior * L[:, o] ** alpha
                v += po * (U @ (post / post.sum())).max()
        vois[c] = v - base
    cb = max(vois, key=vois.get)
    rows = {"all": [], "unique_or_absent": []}
    for e in test:
        o = om.episode_outcomes(e, rel[e["id"]], bk, K, tau, 4, 2, None)
        y = e["zone"]
        r = (U[a0, y], U[dec(lp0 + alpha * sum(T[tkey(c)][:, o[tkey(c)]] for c in rel[e["id"]])), y],
             U[dec(lp0 + alpha * T[tkey(cb)][:, o[tkey(cb)]]), y] if cb in rel[e["id"]] else U[a0, y], e["cluster"])
        rows["all"].append(r)
        if uoa(e):
            rows["unique_or_absent"].append(r)
    p = prof[owner[cb]]
    ask_s = (p["a"] + p["c"] * 4) / 1000
    outr = {"alpha": alpha, "best_camera": cb, "best_camera_model_voi": vois[cb], "ask_s": ask_s}
    for sub, rr in rows.items():
        rp, ra, r1, cl = (np.asarray(x) for x in zip(*rr))
        outr[sub] = {"episodes": len(rr), "prior": float(rp.mean()),
                     "all_T_gain": float((ra - rp).mean()), "all_T_gain_ci": boot(ra - rp, cl),
                     "best1_gain": float((r1 - rp).mean()), "best1_gain_ci": boot(r1 - rp, cl),
                     **{f"best1_net_lambda{l:g}": float((r1 - rp).mean() - l * ask_s) for l in LAMBDAS},
                     **{f"best1_net_lambda{l:g}_ci": boot(r1 - rp - l * ask_s, cl) for l in LAMBDAS}}
    return outr


res["utility_scale"] = {"real judges (Track R model)": scale(D / "obs_model.json", bank, "real"),
                        "perfect identity judge (Track C q=1 model)": scale(D / "track_c/q1/obs_model.json", perfect, "perfect")}


# 4 synthetic judge, refitted on train / dev, realised on test
def synth(sub, tpr, fpr, seed=0):
    rng = np.random.default_rng(seed)
    keep = (lambda e: True) if sub == "all" else uoa
    tkey = lambda c: f"{mdl[owner[c]]}-{c}-1-4"

    def outs(e):
        o = {}
        for c, r in rel[e["id"]].items():
            yes = []
            for z, x in zip(r["zones"][:4], r["ranked"][:4]):
                t = e["target"] >= 0 and pid.get((e["frame"], c, x)) == e["target"]
                if z >= 0 and rng.random() < (tpr if t else fpr):
                    yes.append(z)
            o[tkey(c)] = outcome(yes, K)
        return o
    data = {s: [(e, outs(e)) for e in eps if e["split"] == s and e["id"] in rel and keep(e)] for s in ("train", "dev", "test")}
    counts = {}
    for e, o in data["train"]:
        for key, v in o.items():
            counts.setdefault(key, np.zeros((K + 1, K + 2)))[e["zone"], v] += 1
    T = {k: np.log(np.asarray(v)) for k, v in om.smooth(counts, 2.0).items()}
    occ = np.ones(K)
    for e, _ in data["train"]:
        if e["zone"] < K:
            occ[e["zone"]] += 1
    pa = np.mean([e["zone"] == K for e, _ in data["train"]])
    prior = np.r_[(1 - pa) * occ / occ.sum(), pa]
    lp0 = np.log(prior)

    def lpost(a):
        return np.mean([(lb := lp0 + a * sum(T[k][:, v] for k, v in o.items()))[e["zone"]] - np.logaddexp.reduce(lb)
                        for e, o in data["dev"]])
    alpha = max(np.round(np.arange(0.2, 1.0001, 0.05), 4), key=lpost)
    dec = lambda lb: int(np.argmax(U @ np.exp(lb - np.logaddexp.reduce(lb))))
    a0 = dec(lp0)
    base = (U @ prior).max()
    vois = {}
    for c in owner:
        L = np.exp(T[tkey(c)])
        v = sum(float(prior @ L[:, o]) * (U @ ((pp := prior * L[:, o] ** alpha) / pp.sum())).max()
                for o in range(L.shape[1]) if float(prior @ L[:, o]) > 0)
        vois[c] = v - base
    cb = max(vois, key=vois.get)
    rp, ra, r1, cl = [], [], [], []
    for e, o in data["test"]:
        y = e["zone"]
        rp.append(U[a0, y])
        ra.append(U[dec(lp0 + alpha * sum(T[k][:, v] for k, v in o.items())), y])
        r1.append(U[dec(lp0 + alpha * T[tkey(cb)][:, o[tkey(cb)]]), y] if tkey(cb) in o else U[a0, y])
        cl.append(e["cluster"])
    rp, ra, r1 = map(np.asarray, (rp, ra, r1))
    return {"subset": sub, "tpr": tpr, "fpr": fpr, "alpha": float(alpha), "test_episodes": len(rp),
            "all_T_gain": float((ra - rp).mean()), "all_T_gain_ci": boot(ra - rp, cl),
            "best1_gain": float((r1 - rp).mean()), "best1_gain_ci": boot(r1 - rp, cl), "best_camera": cb}


res["synthetic_judge"] = [synth(sub, tpr, fpr) for sub in ("unique_or_absent", "all")
                          for tpr in (0.95, 0.85) for fpr in (0.0, 0.02, 0.05, 0.10, 0.20, 0.30)]

(out / "decomposition.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")

# compact text
L = [f"# Track R decomposition, test split (descriptive)", "", f"test episodes: {len(test)}", "",
     "## Retrieval", "", "```json", json.dumps(res["retrieval"], indent=1), "```", "",
     "## Judge error (plain answer, identity truth, top-4 crops)", "",
     "| subset | model | cameras | TPR | FPR | targets | others | unsure |", "|---|---|---|---|---|---|---|---|"]
for k, v in judge.items():
    s, g, sc = k.split("|")
    L.append(f"| {s} | {g} | {sc} | {v['tpr']:.3f} | {v['fpr']:.3f} | {v['targets']} | {v['others']} | {v['unsure']} |")
L += ["", "## Utility scale (T1; gains per query over no ask)", "",
      "| evidence | subset | α | best camera | ask s | all-T free gain [CI] | best single gain [CI] | net λ 0.005 [CI] | net λ 0.05 [CI] |",
      "|---|---|---|---|---|---|---|---|---|"]
f = lambda x, ci: f"{x:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
for ev, r in res["utility_scale"].items():
    for sub in ("all", "unique_or_absent"):
        s = r[sub]
        L.append(f"| {ev} | {sub} ({s['episodes']}) | {r['alpha']} | {r['best_camera']} | {r['ask_s']:.2f} | "
                 f"{f(s['all_T_gain'], s['all_T_gain_ci'])} | {f(s['best1_gain'], s['best1_gain_ci'])} | "
                 f"{f(s['best1_net_lambda0.005'], s['best1_net_lambda0.005_ci'])} | {f(s['best1_net_lambda0.05'], s['best1_net_lambda0.05_ci'])} |")
L += ["", "## Synthetic judge on the real retrieval (refit train / α dev, realised on test)", "",
      "| subset | TPR | FPR | α | test episodes | all-T free gain [CI] | best single gain [CI] |", "|---|---|---|---|---|---|---|"]
for s in res["synthetic_judge"]:
    L.append(f"| {s['subset']} | {s['tpr']:.2f} | {s['fpr']:.2f} | {s['alpha']} | {s['test_episodes']} | "
             f"{f(s['all_T_gain'], s['all_T_gain_ci'])} | {f(s['best1_gain'], s['best1_gain_ci'])} |")
(out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
