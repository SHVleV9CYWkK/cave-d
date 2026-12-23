"""Does the crop size assumed by the policies matter? (post hoc, 2026-12-23; docs/records/v2_runs.md section 13)

The policies plan with `crop_bytes` = 30 000 per crop (world.json); the crops average 11 922 bytes in the pack on which the
byte price was fitted. The simulator always charges the real size of each crop. This script reruns our policy and the byte
and token prices with 11 922 bytes and compares every row with the existing runs (Track C, T_max 5 s).

Needs the simulator (.build/release/cave-replay), the inputs of Track C and the runs v2_trackC_q0.9 … q1. About 5 min.
  PYTHONPATH=analysis .venv/bin/python scripts/x_crop_size.py [--runs data/results] [--out data/results/x_report] [--threads N]
→ OUT/crop_size.json
"""
import argparse
import json
import os
import pathlib
import subprocess
import tempfile

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="data/results")
ap.add_argument("--out", default="data/results/x_report")
ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
a = ap.parse_args()
POL, LAM, CROP = ("caved", "caved_bytes", "caved_tokens"), [0.005, 0.02, 0.05], 11922.0
KEY = ["policy", "lambda", "seed", "episode", "asker"]
out = []
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    world = json.loads(pathlib.Path("data/wildtrack/world.json").read_text())
    (tmp / "world.json").write_text(json.dumps({**world, "crop_bytes": CROP}))
    for q in ("0.9", "0.95", "0.99", "1"):
        c = json.loads(pathlib.Path(f"configs/v2_trackC_q{q}.json").read_text())
        c.update(name=f"crop_size_q{q}", lambdas=LAM, tmax_s=[5], record_asks=False, policies=[p for p in c["policies"] if p["name"] in POL])
        c["inputs"]["world"] = str(tmp / "world.json")
        (tmp / f"q{q}.json").write_text(json.dumps(c))
        subprocess.run([".build/release/cave-replay", "run", "--config", str(tmp / f"q{q}.json"), "--out", str(tmp / f"q{q}"), "--threads", str(a.threads)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        new = pd.read_csv(tmp / f"q{q}" / "queries.csv", usecols=KEY + ["net"]).set_index(KEY)["net"]
        old = pd.read_csv(pathlib.Path(a.runs) / f"v2_trackC_q{q}" / "queries.csv", usecols=KEY + ["tmax_s", "net"], engine="pyarrow")
        old = old[old["policy"].isin(POL) & old["lambda"].isin(LAM) & (old["tmax_s"] == 5)].set_index(KEY)["net"].loc[new.index]
        d = pd.DataFrame({"net_30000": old, "net_11922": new, "rows_changed": (old - new).abs() > 1e-9})
        for (p, lam), g in d.groupby(level=["policy", "lambda"]):
            out.append({"q": float(q), "policy": p, "lambda": lam, "rows": len(g), "net_30000": g["net_30000"].mean(), "net_11922": g["net_11922"].mean(),
                        "rows_changed": int(g["rows_changed"].sum())})
            print(out[-1], flush=True)
O = pathlib.Path(a.out)
O.mkdir(parents=True, exist_ok=True)
(O / "crop_size.json").write_text(json.dumps(out, indent=1) + "\n")
