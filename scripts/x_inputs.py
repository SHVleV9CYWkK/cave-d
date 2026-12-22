"""Inputs of the exploratory analyses X3 and X4 (docs/records/exploratory_x3_x7.md): observation model and
test replay bank per judge, built as `cave_analysis track-c` builds Track C.

Run from the repository root:  PYTHONPATH=analysis .venv/bin/python scripts/x_inputs.py [x3] [x4]
Writes data/wildtrack/x3_attr/q<q>/ and data/wildtrack/x4_rates/t<TPR>_f<FPR>/.
"""
import csv
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "analysis")
from cave_analysis import obs_model, replay_bank                         # noqa: E402
from cave_analysis.bank import Bank                                      # noqa: E402
from cave_analysis.common import read_json, read_jsonl, write_json, write_jsonl, write_meta   # noqa: E402
from cave_analysis.prep.episodes import usable                           # noqa: E402
from cave_analysis.x_banks import AttributeBank, SyntheticBank           # noqa: E402

D = pathlib.Path("data/wildtrack")
X3_Q = (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
X4_TPR, X4_FPR = (0.80, 0.90, 0.985), (0.005, 0.01, 0.02, 0.05, 0.10)


def jobs(which):
    if "x3" in which:
        yield from (("x3", q, None, D / f"x3_attr/q{q:g}") for q in X3_Q)
    if "x4" in which:
        yield from (("x4", t, f, D / f"x4_rates/t{t:g}_f{f:g}") for t in X4_TPR for f in X4_FPR)


def rates(bank, eps, rel_by):
    """Realised TPR / FPR of the derived judge on the test split, identity truth, mean over the models."""
    out = {}
    for sub in ("all", "unique_or_absent"):
        r = []
        for g in bank.models:
            hit = {True: [0, 0], False: [0, 0]}
            for e in eps:
                if e["split"] != "test" or (sub != "all" and e["target"] >= 0 and e["distractors"] != 0):
                    continue
                for cam, row in rel_by[e["id"]].items():
                    for (_, a, _), c in zip(bank.episode_judgments(g, e, cam, row), row["ranked"][:4]):
                        h = hit[bank._is_target(e, cam, c)]
                        h[0] += a == 1
                        h[1] += 1
            r.append((hit[True][0] / hit[True][1], hit[False][0] / hit[False][1]))
        out[sub] = {"tpr": float(np.mean([x[0] for x in r])), "fpr": float(np.mean([x[1] for x in r]))}
    return out


def build(job):
    kind, a, b, out = job
    eps, rel = read_jsonl(D / "episodes.jsonl"), read_jsonl(D / "relevance.jsonl")
    world, K = read_json(D / "world.json"), read_json(D / "zones.json")["K"]
    tau = read_json(D / "probe_threshold.json")["tau_p_q"]
    tags = sorted({d["model"] for d in world["devices"]})
    base = Bank({g: D / f"bank_{g}.jsonl" for g in tags})
    pid = {(c["frame"], c["camera"], c["cand"]): c["pid"] for c in read_jsonl(D / "candidates.jsonl")}
    labels = D / "labels/identity_attrs.csv"
    if kind == "x3":
        attrs = {int(r["pid"]): usable(r) for r in csv.DictReader(open(labels, encoding="utf-8"))}
        bank, params = AttributeBank(base, a, pid, attrs), {"q": a, "truth": "attributes"}
    else:
        bank, params = SyntheticBank(base, a, b, pid), {"tpr": a, "fpr": b, "truth": "identity"}
    model, diag = obs_model.build(eps, rel, bank, world, K, tau, m=4, k=2, eta=2.0, source=f"wildtrack {kind} {json.dumps(params)}")
    rel_by = {}
    for r in rel:
        rel_by.setdefault(r["episode"], {})[r["camera"]] = r
    inputs = [D / "episodes.jsonl", D / "relevance.jsonl", D / "candidates.jsonl", labels] + [D / f"bank_{g}.jsonl" for g in tags]
    write_json(out / "obs_model.json", model)
    write_json(out / "obs_model.diag.json", diag)
    write_meta(out / "obs_model.json", f"{kind}.obs_model", inputs, params)
    write_jsonl(out / "replay_bank.jsonl", replay_bank.build(eps, rel, bank, {g: D / f"synth_{g}.jsonl" for g in tags},
                                                             {g: D / f"descriptions_{g}.jsonl" for g in tags}, splits={"test"}))
    write_meta(out / "replay_bank.jsonl", f"{kind}.replay_bank", inputs, params | {"splits": ["test"]})
    info = params | {"alpha": model["alpha"], "realised_test": rates(bank, eps, rel_by)}
    write_json(out / "judge.json", info)
    return f"{out}: {json.dumps(info)}"


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        for line in ex.map(build, list(jobs(sys.argv[1:] or ["x3", "x4"]))):
            print(line, flush=True)
