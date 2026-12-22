"""Exploratory banks X3 / X4 (docs/records/exploratory_x3_x7.md)."""

import csv

import pytest

from cave_analysis import synthetic
from cave_analysis.bank import Bank, MixedBank
from cave_analysis.common import read_jsonl
from cave_analysis.prep.episodes import usable
from cave_analysis.x_banks import AttributeBank, SyntheticBank


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn_x")
    synthetic.generate(d, n_frames=60, n_people=30, n_episodes={"train": 60, "dev": 30, "test": 60})
    bank = Bank({g: d / f"bank_{g}.jsonl" for g in (2, 4, 8) if (d / f"bank_{g}.jsonl").exists()})
    pid = {(c["frame"], c["camera"], c["cand"]): c["pid"] for c in read_jsonl(d / "candidates.jsonl")}
    eps = {e["id"]: e for e in read_jsonl(d / "episodes.jsonl")}
    f = next(d.rglob("identity_attrs.csv"), None)
    attrs = {int(r["pid"]): usable(r) for r in csv.DictReader(open(f))} if f else {}
    for e in eps.values():                       # the generator may keep labels only in the episodes
        if e["target"] >= 0:
            attrs.setdefault(e["target"], {}).update(e["attrs"])
    return bank, pid, attrs, [(eps[r["episode"]], r) for r in read_jsonl(d / "relevance.jsonl") if r["episode"] in eps]


def test_attribute_judge_contains_the_identity_judge(data):
    bank, pid, attrs, rows = data
    a, i, real = AttributeBank(bank, 1, pid, attrs), MixedBank(bank, 1, pid), AttributeBank(bank, 0, pid, attrs)
    g = bank.models[0]
    for e, r in rows:
        assert real.episode_judgments(g, e, r["camera"], r) == bank.episode_judgments(g, e, r["camera"], r)
        if e["target"] < 0:      # synthetic data have false detections with pid −1 = the absent target's id
            continue
        ya, yi = ([x[1] for x in b.episode_judgments(g, e, r["camera"], r)] for b in (a, i))
        assert all(p >= q for p, q in zip(ya, yi))


def test_synthetic_judge_extremes_nesting_and_rates(data):
    bank, pid, _, rows = data
    g = bank.models[0]
    absent = [(e, r) for e, r in rows if e["target"] < 0]
    assert absent and not any(x[1] for e, r in absent for x in SyntheticBank(bank, 1, 0, pid).episode_judgments(g, e, r["camera"], r))
    rows = [(e, r) for e, r in rows if e["target"] >= 0]
    ans = lambda t, f: [x[1] for e, r in rows for x in SyntheticBank(bank, t, f, pid).episode_judgments(g, e, r["camera"], r)]
    perfect = [x[1] for e, r in rows for x in MixedBank(bank, 1, pid).episode_judgments(g, e, r["camera"], r)]
    assert ans(1, 0) == perfect
    lo, hi = ans(0.8, 0.05), ans(0.9, 0.3)
    assert all(b >= a for a, b in zip(lo, hi))
    neg = [y for y, t in zip(hi, perfect) if not t]
    assert abs(sum(neg) / len(neg) - 0.3) < 0.06
