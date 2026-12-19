"""prereg-v2: Track C (MixedBank), B1–B3 / q* report, judge leaderboard, E6 policy set."""

import json

import numpy as np
import pandas as pd
import pytest

from cave_analysis import judges, obs_model, replay_bank, schedules, synthetic, v2
from cave_analysis.bank import Bank, MixedBank, replace_draw
from cave_analysis.common import read_json, read_jsonl


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn_v2")
    synthetic.generate(d, n_frames=120, n_people=40, n_episodes={"train": 300, "dev": 100, "test": 100})
    return d


def _inputs(d):
    world = read_json(d / "world.json")
    bank = Bank({g: d / f"bank_{g}.jsonl" for g in (2, 4, 8) if (d / f"bank_{g}.jsonl").exists()})
    pid = {(c["frame"], c["camera"], c["cand"]): c["pid"] for c in read_jsonl(d / "candidates.jsonl")}
    return read_jsonl(d / "episodes.jsonl"), read_jsonl(d / "relevance.jsonl"), bank, world, pid


def test_mixed_bank_q0_is_the_real_bank_and_q1_is_perfect(syn):
    eps, rel, bank, world, pid = _inputs(syn)
    K = read_json(syn / "zones.json")["K"]
    tau = read_json(syn / "probe_threshold.json")["tau_p_q"] if (syn / "probe_threshold.json").exists() else 150
    m0, _ = obs_model.build(eps, rel, MixedBank(bank, 0.0, pid), world, K, tau)
    mr, _ = obs_model.build(eps, rel, bank, world, K, tau)
    assert m0["alpha"] == mr["alpha"] and m0["table"] == mr["table"]
    assert replay_bank.build(eps, rel, MixedBank(bank, 0.0, pid)) == replay_bank.build(eps, rel, bank)
    by = {(r["episode"], r["camera"]): r for r in rel}
    perfect = MixedBank(bank, 1.0, pid)
    for e in eps[:50]:
        for (ep, cam), r in by.items():
            if ep != e["id"]:
                continue
            for g in bank.models:
                for (z, a, p), c in zip(perfect.episode_judgments(g, e, cam, r), r["ranked"][:4]):
                    t = pid.get((e["frame"], cam, c)) == e["target"]
                    assert a == int(t) and p == float(t)


def test_mixed_bank_replacements_are_nested_in_q(syn):
    eps, rel, bank, world, pid = _inputs(syn)
    e, r = eps[0], next(r for r in rel if r["episode"] == eps[0]["id"])
    draws = [replace_draw(e["id"], r["camera"], j, g) for j in range(4) for g in bank.models]
    for lo, hi in ((0.5, 0.75), (0.75, 0.9), (0.9, 1.0)):
        assert {i for i, u in enumerate(draws) if u < lo} <= {i for i, u in enumerate(draws) if u < hi}
    assert replace_draw(1, 2, 3, 4) == replace_draw(1, 2, 3, 4)


def _queries(diff_bytes=0.1, n_clusters=40, lambdas=(0.005, 0.05), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_clusters):
        for ep in range(3):
            e = c * 3 + ep
            truth = int(rng.integers(0, 9))
            for lam in lambdas:
                for pol, net in (("caved", 0.4), ("caved_bytes", 0.4 - diff_bytes), ("caved_tokens", 0.4 - diff_bytes),
                                 ("reference", 0.4), ("always_think", 0.1)):
                    rows.append(dict(policy=pol, episode=e, cluster=f"{c}-1", asker=0, seed=0, warmup=0, tmax_s=5,
                                     truth=truth, utility=net, net=net + rng.normal(0, 0.01), rounds=1, bytes=0,
                                     elapsed_ms=1, timeouts=0, **{"lambda": lam}))
    return pd.DataFrame(rows)


def _episodes(path, n):
    prior = [0.1] * 8 + [0.2]
    path.write_text("\n".join(json.dumps({"id": i, "prior": prior}) for i in range(n)) + "\n")


def test_b1_equivalence_and_b2_one_sided(tmp_path):
    epf = tmp_path / "episodes.jsonl"
    _episodes(epf, 120)
    for name, diff in (("same", 0.0), ("diff", 0.1)):
        d = tmp_path / name
        d.mkdir()
        _queries(diff).to_csv(d / "queries.csv", index=False)
    same, diff = v2.load_isolated(tmp_path / "same", epf), v2.load_isolated(tmp_path / "diff", epf)
    assert set(same["policy"]) >= {v2.NOASK}
    b1 = v2.b1(same, (0.005, 0.05), others=("caved_bytes", "caved_tokens"), B=500)
    assert b1["holds"]
    assert not v2.b1(diff, (0.005,), others=("caved_bytes",), B=500)["holds"]
    b2 = v2.b2(diff, B=500)
    assert b2["B2a"] and b2["B2b"] and len(b2["rows"]) == 4
    assert not v2.b2(same, B=500)["B2a"]


def test_b3_not_evaluable_without_gap(tmp_path):
    rows = [dict(policy="caved", warmup=0, asker_set="0+1+2+3", rate_per_s=0.2, staleness_ms=0, seed=s, info=i, net=0.3)
            for s in range(5) for i in ("none", "piggyback", "oracle")]
    pd.DataFrame(rows).to_csv(tmp_path / "queries.csv", index=False)
    assert v2.b3(tmp_path)["evaluable"] is False
    rows = [dict(r, net={"none": 0.1, "piggyback": 0.25, "oracle": 0.3}[r["info"]] + 0.001 * r["seed"]) for r in rows]
    pd.DataFrame(rows).to_csv(tmp_path / "queries.csv", index=False)
    r = v2.b3(tmp_path)
    assert r["evaluable"] and r["holds"] and abs(r["share"] - 0.75) < 1e-9


def test_judges_metrics_on_known_scores():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.75, 0.3, 0.1, 0.1, 0.05, 0.0])
    w = np.ones(len(y))
    from cave_analysis.admission import auroc
    assert abs(judges.auroc_w(y, s, w) - auroc(y, s)) < 1e-12
    tpr, fpr = judges.op_point_w(y, s, w, 0.75)
    assert tpr == 0.75 and abs(fpr - 1 / 6) < 1e-12
    w2 = np.r_[np.full(5, 2.0), np.ones(5)]          # weights act like duplicated crops
    yy, ss = np.r_[y, y[:5]], np.r_[s, s[:5]]
    assert abs(judges.auroc_w(y, s, w2) - auroc(yy, ss)) < 1e-12


def test_judges_leaderboard_runs_on_synthetic(syn):
    res = judges.leaderboard(syn, [4], split="dev", B=50)
    m = res["models"]["4"]
    assert m["missing"] == 0 and m["all"]["judgments"] > 0
    assert 0 <= m["all"]["auroc"] <= 1 and m["all"]["auroc_ci"][0] <= m["all"]["auroc_ci"][1]


def test_e6_uses_policies_that_ask(syn):
    world, eps = read_json(syn / "world.json"), read_jsonl(syn / "episodes.jsonl")
    s = schedules.e6("20270112", world, eps, minutes=1)
    assert {x["condition"].split("_rate")[0] for x in s} == {"always_think", "always_show", "fastest", "text"}
    assert len(s) == 12


def test_tied_ranking_groups_equal_values():
    import pandas as pd
    from cave_analysis.reports import _tied_ranking
    s = pd.Series({"text": 1.0, "fastest": 0.99, "always_show": 1.0, "always_think": 1.0})
    assert _tied_ranking(s) == [["fastest"], ["always_show", "always_think", "text"]]
    assert _tied_ranking(pd.Series({"a": 2.0, "b": 1.0})) == [["b"], ["a"]]
