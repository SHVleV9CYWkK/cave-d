"""Sensitivity profiles for the iPhone 13 mini (device 3), descriptive / appendix (added 2026-12-19).

E6 (v2_runs.md §10, per-ask comparison) found the simulator's per-crop service time for device 3 to be
1.375× the time the device took in E6 (think asks, medians 2 767 / 2 012 ms; data/results/e6_queue).
This writes copies of the testbed and cost_init profiles with every service entry of device 3 (all
kinds, all thermal levels: a, c, sd and the empirical samples) multiplied by FACTOR = 1 / 1.375.
Nothing else changes. Run from the repository root:
  .venv/bin/python scripts/v2_mini_fast_profiles.py
"""
import json
import pathlib

FACTOR = round(1 / 1.375, 6)
DEV = 3
OUT = pathlib.Path("data/profiles/sens")


def scale(path: str, out: str) -> None:
    p = json.loads(pathlib.Path(path).read_text())
    d = next(x for x in p["devices"] if x["id"] == DEV)
    for entries in d["service"].values():
        for e in entries:
            for k in ("a", "c", "sd"):
                if k in e:
                    e[k] *= FACTOR
            if "samples" in e:
                e["samples"] = {n: [v * FACTOR for v in vs] for n, vs in e["samples"].items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / out).write_text(json.dumps(p, indent=1))
    print(f"{path} → {OUT / out} (device {DEV} service × {FACTOR})")


scale("data/profiles/testbed.json", "testbed_mini_fast.json")
scale("data/profiles/cost_init.json", "cost_init_mini_fast.json")
