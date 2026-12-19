"""Cross-device answer consistency.

``make``: stratified (by answer) random sample of ≥500 bank records per model, with the crop
embedded, as ``check_<g>.jsonl`` for the app's check mode. ``score``: agreement of each
device's re-run with the bank (target ≥ 98 %; otherwise closed-loop results use device outputs
and the disagreement rate is reported).
"""

from __future__ import annotations

import base64
import pathlib

import numpy as np

from .common import iter_jsonl, read_jsonl, write_jsonl


def make(bank_file: pathlib.Path, pack_all: pathlib.Path, queries: dict[int, str], out: pathlib.Path,
         n: int = 500, seed: int = 0) -> int:
    rng = np.random.default_rng(seed)
    rows = list(iter_jsonl(bank_file))
    by_ans: dict[int, list[dict]] = {}
    for r in rows:
        by_ans.setdefault(int(r["answer"]), []).append(r)
    per = {a: max(1, round(n * len(v) / len(rows))) for a, v in by_ans.items()}
    pick = []
    for a, v in by_ans.items():
        for i in rng.choice(len(v), size=min(per[a], len(v)), replace=False):
            pick.append(v[i])
    items = []
    for r in pick:
        crop = pack_all / "crops" / f"{r['crop']}.jpg"
        items.append({"key": r["key"], "query": queries[int(r["qk"])], "answer": int(r["answer"]),
                      "jpeg_b64": base64.b64encode(crop.read_bytes()).decode()})
    return write_jsonl(out, items)


def score(result_files: list[pathlib.Path]) -> dict:
    out = {}
    for p in result_files:
        rs = read_jsonl(p)
        if not rs:
            continue
        dev = rs[0].get("device", p.stem)
        agree = sum(r["answer"] == r["answer_ref"] for r in rs)
        out[dev] = {"n": len(rs), "agree": agree, "rate": agree / len(rs), "pass_98": agree / len(rs) >= 0.98}
    return out
