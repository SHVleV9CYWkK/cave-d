"""Small facts quoted in the paper that no earlier report prints (post hoc, 2026-12-22).

1. Agreement of the answers given on the devices in the closed-loop sessions with the judgment record (made on the Mac).
2. Placement with the same number of crops on both sides (E1 P1, unshaped network).
3. People and time blocks per split.
Run from the repository root:  .venv/bin/python scripts/x_facts.py   → data/results/x_report/facts.json
(or the folder given as first argument)
"""
import collections
import csv
import glob
import json
import pathlib
import sys

D = pathlib.Path("data/wildtrack")
rows = lambda p: map(json.loads, open(p, encoding="utf-8"))
MODEL = {d["id"]: d["model"] for d in json.load(open(D / "world.json"))["devices"]}

record = {m: {(r["crop"], r["qk"]): r["answer"] for r in rows(D / f"bank_{m}.jsonl")} for m in set(MODEL.values())}
agree = collections.defaultdict(collections.Counter)
for f in sorted(glob.glob("data/runs/2026121[89]-E6-always_think-*/dev*.jsonl") + glob.glob("data/runs/2026121[89]-E6-fastest-*/dev*.jsonl")):
    buf = []
    for line in open(f, encoding="utf-8"):
        if '"type":"judgment"' in line:
            buf.append(json.loads(line))
        elif '"type":"serve"' in line:                       # a served remote judgment closes its crops
            r = json.loads(line)
            for j in buf[-r["n"]:] if r["kind"] == "T" and len(buf) >= r["n"] else []:
                a = record[MODEL[r["dev"]]].get((f"{r['frame']}_{r['cam']}_{j['cand']}", r["qk"]))
                agree[r["dev"]]["not in record" if a is None else "same" if a == j["answer"] else "different"] += 1
            buf = []
        elif '"type":"ask_local"' in line:
            buf = []
n = {k: sum(c[k] for c in agree.values()) for k in ("same", "different", "not in record")}
out = {"device_vs_record": {str(d): dict(agree[d]) for d in sorted(agree)} | {"all": n, "share_same": n["same"] / (n["same"] + n["different"])}}

p = [r for r in csv.DictReader(open("data/results/e1/p1_placement.csv")) if r["condition"] == "base" and r["asker"] != r["owner"]]
local = {float(r["dev"]): float(r["elapsed"]) for r in csv.DictReader(open("data/results/e1/p1_median.csv"))
         if r["condition"] == "base" and r["dev"] == r["owner"] and r["mode"] == "T" and float(r["n"]) == 2}
out["placement_equal_crops"] = {}
for k in ("1.0", "2.0", "4.0"):
    s = [r for r in p if r["n"] == k]
    win = {(float(r["asker"]), float(r["owner"])) for r in s if float(r["S_ms"]) < float(r["T_ms"])}
    faster = {(float(r["asker"]), float(r["owner"])) for r in s if local[float(r["asker"])] < local[float(r["owner"])]}
    out["placement_equal_crops"][k] = {"pairs": len(s), "crop_request_faster": len(win), "same_pairs_as_asker_faster": win == faster}

eps = list(rows(D / "episodes.jsonl"))
frames = sorted({e["frame"] for e in eps})
people = {s: {e["target"] for e in eps if e["split"] == s and e["target"] >= 0} for s in ("train", "dev", "test")}
fr = {s: {e["frame"] for e in eps if e["split"] == s} for s in people}
top = collections.Counter(e["target"] for e in eps if e["split"] == "test" and e["target"] >= 0)
out["splits"] = {"people": {s: len(v) for s, v in people.items()}, "present_test_queries": sum(top.values()),
                 "largest_five_people_queries": sum(v for _, v in top.most_common(5)),
                 "shared_people": sum(len(people[a] & people[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))),
                 "shared_frames": sum(len(fr[a] & fr[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")))}
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/results/x_report")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "facts.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
