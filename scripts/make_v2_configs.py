"""Writes the prereg-v2 Replay configs (docs/records/prereg.md, v2 §4–§6) from the v1 configs.

Run from the repository root:  .venv/bin/python scripts/make_v2_configs.py
Inputs it expects to exist before the runs: data/wildtrack/replay_bank.jsonl (`replay-bank`) and
data/wildtrack/track_c/q<q>/ (`track-c --out data/wildtrack/track_c`).
"""
import copy
import json
from pathlib import Path

C = Path("configs")
LAMBDAS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
QS = ["0.5", "0.75", "0.9", "1"]
TEXT = {"text", "text_dl"}


def load(name):
    return json.loads((C / f"{name}.json").read_text())


def save(cfg):
    (C / f"{cfg['name']}.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print("configs/" + cfg["name"] + ".json")


def track_c_inputs(inputs, q):
    return dict(inputs, bank=f"data/wildtrack/track_c/q{q}/replay_bank.jsonl",
                obs_model=f"data/wildtrack/track_c/q{q}/obs_model.json")


e2, e3, sc = load("e2_main"), load("e3_concurrency"), load("e2_scale")

# Track R: v1 e2_main with the λ grid extended downwards (v2 §5)
r = copy.deepcopy(e2)
r["name"], r["lambdas"] = "v2_trackR", LAMBDAS
save(r)

# Track C: 5 s; q = 1 also 3, 8, 10 s; no text policies (their answers are not replaced)
for q in QS:
    c = copy.deepcopy(e2)
    c["name"] = f"v2_trackC_q{q}"
    c["inputs"] = track_c_inputs(e2["inputs"], q)
    c["lambdas"] = LAMBDAS
    c["tmax_s"] = [3, 5, 8, 10] if q == "1" else [5]
    c["policies"] = [p for p in e2["policies"] if p["name"] not in TEXT]
    save(c)

# Concurrency: Track C q = 1 at λ 0.05 (B3); Track R at λ 0.05 and 0.2 (descriptive)
c = copy.deepcopy(e3)
c["name"], c["inputs"], c["lambdas"] = "v2_e3_trackC", track_c_inputs(e3["inputs"], "1"), [0.05]
save(c)
r = copy.deepcopy(e3)
r["name"], r["lambdas"] = "v2_e3_trackR", [0.05, 0.2]
save(r)

# Scale-out: the registered suite on Track R (unchanged: configs/e2_scale.json) and on Track C q = 1
s = copy.deepcopy(sc)
s["name"] = "v2_scale_trackC"
for part in s["parts"]:
    part["inputs"] = track_c_inputs(part["inputs"], "1")
    part["policies"] = [p for p in part["policies"] if p["name"] not in TEXT]
save(s)

# Sensitivity (v2 §6, descriptive / appendix; added 2026-12-17 after the confirmatory runs, changes no
# confirmatory config): Track R and Track C q = 1, T_max 5 s, every λ, seeds 0–4, the policies of the
# matching main config. m = 2: world with m 2 and observation model refitted with --m 2 (v1 "Sensitivity
# analyses"; inputs data/wildtrack/sens/ and data/wildtrack/track_c_m2/q1/). δ ∈ {0.05, 0.2} (0.1 is the
# main run): `caved.delta` on every policy (CAVE-D variants, reference, deadline-aware rules). Utility:
# each T1 entry ±50 % alone, the others at their T1 values (correct reject is 0, so ±50 % leaves
# it unchanged and is not run).
# Deadline-aware rules: the *_dl policies already run in every main config.
T1 = dict(hit=1.0, wrongZone=-0.3, falseDispatch=-0.3, escalatePresent=0.3, escalateAbsent=-0.2, miss=-1.0, correctReject=0.0)
SENS_BASE = {"R": load("v2_trackR"), "C1": load("v2_trackC_q1")}


def sens(track, tag):
    c = copy.deepcopy(SENS_BASE[track])
    c["name"], c["tmax_s"] = f"v2_sens_{track}_{tag}", [5]
    return c


for track, base in SENS_BASE.items():
    c = sens(track, "m2")
    c["inputs"]["world"] = "data/wildtrack/sens/world_m2.json"
    c["inputs"]["obs_model"] = ("data/wildtrack/sens/obs_model_m2.json" if track == "R"
                                else "data/wildtrack/track_c_m2/q1/obs_model.json")
    save(c)
    for d in (0.05, 0.2):
        c = sens(track, f"delta{d:g}")
        for p in c["policies"]:
            p["caved"] = dict(p.get("caved", {}), delta=d)
        save(c)
    for key, v in T1.items():
        if v == 0:
            continue
        for sign, f in (("plus", 1.5), ("minus", 0.5)):
            c = sens(track, f"u_{key}_{sign}")
            c["utility"] = dict(T1, **{key: round(v * f, 6)})
            save(c)

# iPhone 13 mini speed (descriptive / appendix; added 2026-12-19 after E6, changes no confirmatory
# config): E6 measured device 3 at 1/1.375 of the simulator's per-crop service time (v2_runs.md §10).
# Profiles from scripts/v2_mini_fast_profiles.py. "truth": the testbed (what the devices take) is faster,
# the policies' prior cost_init is unchanged; "both": the prior is scaled as well. Track C q = 1
# (B2a, q*) and the concurrent Track C run (B3).
E3C = load("v2_e3_trackC")
for tag, ci in (("truth", None), ("both", "data/profiles/sens/cost_init_mini_fast.json")):
    c = sens("C1", f"mini_fast_{tag}")
    c["inputs"]["testbed"] = "data/profiles/sens/testbed_mini_fast.json"
    if ci:
        c["inputs"]["cost_init"] = ci
    save(c)
    c = copy.deepcopy(E3C)
    c["name"] = f"v2_sens_E3C_mini_fast_{tag}"
    c["inputs"]["testbed"] = "data/profiles/sens/testbed_mini_fast.json"
    if ci:
        c["inputs"]["cost_init"] = ci
    save(c)


# X1 threshold location (descriptive; added 2026-12-19 after the test results, changes no confirmatory
# config and not the registered q* grid QS): Track C at q = 0.95 and 0.99, the grid of v2_trackC_q0.9
# (T_max 5 s, every λ, no text policies); only the inputs differ. Inputs: `track-c --q 0.95 0.99`.
for q in ("0.95", "0.99"):
    c = load("v2_trackC_q0.9")
    c["name"], c["inputs"] = f"v2_trackC_q{q}", track_c_inputs(c["inputs"], q)
    save(c)
