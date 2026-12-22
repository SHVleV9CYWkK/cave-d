"""Configs of the exploratory analyses X3–X6 (docs/records/exploratory_x3_x7.md). Kept apart from
make_v2_configs.py so that the registered generator stays as it is; reads its configs, changes none.

Run from the repository root:  .venv/bin/python scripts/make_x_configs.py
"""
import copy
import json
from pathlib import Path

C = Path("configs")
LAMBDAS = [0.005, 0.05]
DROP = {"caved_restricted", "caved_tokens", "caved_homog", "caved_static", "caved_no_lookahead", "caved_no_probe"}


def load(name):
    return json.loads((C / f"{name}.json").read_text())


def save(cfg):
    assert cfg["name"].startswith("x")
    (C / f"{cfg['name']}.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print("configs/" + cfg["name"] + ".json")


def isolated(name, folder):
    c = load("v2_trackC_q0.95")
    c["name"], c["lambdas"], c["record_asks"] = name, LAMBDAS, False
    c["policies"] = [p for p in c["policies"] if p["name"] not in DROP]
    c["inputs"]["bank"], c["inputs"]["obs_model"] = f"{folder}/replay_bank.jsonl", f"{folder}/obs_model.json"
    return c


for q in ("0.5", "0.75", "0.9", "0.95", "0.99", "1"):
    save(isolated(f"x3_attr_q{q}", f"data/wildtrack/x3_attr/q{q}"))
for t in ("0.8", "0.9", "0.985"):
    for f in ("0.005", "0.01", "0.02", "0.05", "0.1"):
        save(isolated(f"x4_t{t}_f{f}", f"data/wildtrack/x4_rates/t{t}_f{f}"))
for src in sorted(C.glob("v2_sens_C1_u_*.json")):
    u = json.loads(src.read_text())["utility"]
    for q in ("0.9", "0.95", "0.99"):
        c = isolated(f"x5_{src.stem.removeprefix('v2_sens_C1_')}_q{q}", f"data/wildtrack/track_c/q{q}")
        c["utility"] = u
        save(c)

c = load("v2_e3_trackC")
c["name"], c["lambdas"] = "x6_state_trackC", LAMBDAS
c["concurrency"] = dict(c["concurrency"], rate_per_s=[0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
c["policies"] = [copy.deepcopy(p) for p in c["policies"] if p["name"] == "caved"] + [{"name": "caved_static", "kind": "caved", "cost": "static"}]
save(c)
