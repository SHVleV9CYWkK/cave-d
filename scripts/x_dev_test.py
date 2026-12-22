"""AUROC and FPR at TPR >= 0.8 of every judge on dev and test, same definition (identity truth, unique-or-absent
queries, top-4 crops); post hoc, 2026-12-22. Run: PYTHONPATH=analysis .venv/bin/python scripts/x_dev_test.py [OUT]"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, "analysis")
from cave_analysis import judges                             # noqa: E402

TAGS = {2: "Qwen3-VL-2B", 4: "Qwen3-VL-4B", 8: "Qwen3-VL-8B", 216: "LFM2.5-VL-1.6B", 230: "LFM2.5-VL-3B", 105: "FastVLM-0.5B", 115: "FastVLM-1.5B"}


def one(job):
    tag, split = job
    rows, missing, n = judges.collect(pathlib.Path("data/wildtrack"), tag, split)
    e = judges.evaluate([r for r in rows if r[6]], n, B=1)
    return TAGS[tag], split, {"auroc": round(e["auroc"], 3), "fpr_at_tpr": round(e["fpr_at_tpr"], 3), "targets": e["targets"], "missing": missing}


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(7) as ex:
        for name, split, r in ex.map(one, [(t, s) for t in TAGS for s in ("dev", "test")]):
            out.setdefault(name, {})[split] = r
    folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/results/x_report")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dev_test.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, v)
