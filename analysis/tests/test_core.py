"""Unit tests of the conventions shared with Swift and of the statistical helpers."""

import math

import numpy as np
import pandas as pd
import pytest

from cave_analysis import common, cost_model, stats
from cave_analysis.bank import ask_outcome, probe_outcome
from cave_analysis.obs_model import fit_alpha, smooth
from cave_analysis.prep import geometry
from cave_analysis.prep.episodes import describe, usable


def test_outcome_matches_swift_convention():
    K = 4
    assert common.outcome([], K) == 0
    assert common.outcome([2], K) == 3
    assert common.outcome([2, 2], K) == 3
    assert common.outcome([1, 3], K) == K + 1
    assert common.outcome([-1, 7], K) == 0                 # invalid zones ignored (as in Swift)


def test_quantize_matches_swift():
    assert common.quantize(1.0) == 255 and common.quantize(-1.0) == 0
    # Swift: ((Double(Float(x)) + 1) / 2 * 255).rounded()  (half away from zero)
    for x in np.linspace(-1, 1, 1001):
        ref = math.floor((float(np.float32(x)) + 1) / 2 * 255 + 0.5)
        assert common.quantize(x) == max(0, min(255, ref))


def test_rank_order_is_deterministic_with_ties():
    rel = np.array([0.5, 0.7, 0.5, 0.7000000001])
    ids = np.array([3, 1, 2, 0])
    order = common.rank_order(rel, ids)
    # 0.7 and 0.7000000001 share a key at 1e-6 → tie broken by id (0 before 1)
    assert [ids[i] for i in order] == [0, 1, 2, 3]


def test_probe_and_ask_outcomes():
    assert probe_outcome([10, 200, 130], 128, 3) == 4         # two zones flagged
    js = [(1, 1, 0.9), (2, 0, 0.1), (1, 1, 0.8), (0, 1, 0.6)]
    assert ask_outcome(js, 2, 3) == 2                          # top-2: zone 1 only
    assert ask_outcome(js, 4, 3) == 4                          # zones 1 and 0
    assert ask_outcome(js, 4, 3, flag_threshold=0.7) == 2      # soft rule drops the 0.6


def test_t1_utility_matches_report_table():
    U = common.t1_utility(3)
    assert U.shape == (5, 4)
    assert U[1, 1] == 1.0 and U[1, 2] == -0.3 and U[1, 3] == -0.3
    assert U[3, 0] == 0.3 and U[3, 3] == -0.2                   # escalate
    assert U[4, 0] == -1.0 and U[4, 3] == 0.0                   # no action


def test_foot_to_ground_round_trip():
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    dist = np.zeros(5)
    rvec = np.array([-2.0, 0.1, 0.05])                          # looking down at the plane
    tvec = np.array([0.0, 1.0, 10.0])
    pts = np.array([[1.0, 2.0], [-3.0, 4.5], [0.5, -1.0]])
    uv, front = geometry.ground_to_image(pts, K, dist, rvec, tvec)
    assert front.all()
    for (u, v), (x, y) in zip(uv, pts):
        g = geometry.foot_to_ground(u, v, K, dist, rvec, tvec)
        assert g is not None and abs(g[0] - x) < 1e-6 and abs(g[1] - y) < 1e-6


def test_hungarian_matching():
    dets = [(0, 0, 10, 10), (100, 100, 10, 10), (50, 50, 10, 10)]
    gts = [(101, 101, 10, 10), (1, 0, 10, 10)]
    assert geometry.match_boxes(dets, gts) == [1, 0, -1]


def test_descriptions():
    a = usable({"upper": "red", "lower": "unknown", "bag": "none", "hat": "yes"})
    assert a == {"upper": "red", "hat": "yes"}
    assert describe(a) == "red upper clothing, wearing a hat"


def test_smoothing_rows_sum_to_one_and_alpha_fit():
    rng = np.random.default_rng(0)
    K = 3
    counts = {f"4-{c}-1-4": rng.integers(0, 20, size=(K + 1, K + 2)).astype(float) for c in range(3)}
    table = smooth(counts)
    for m in table.values():
        assert np.allclose(np.sum(m, axis=1), 1)
    prior = np.full(K + 1, 1 / (K + 1))
    items = [(y, [(f"4-{c}-1-4", int(rng.integers(K + 2))) for c in range(3)]) for y in rng.integers(0, K + 1, 50)]
    a, scores = fit_alpha(items, table, prior)
    assert 0.2 <= a <= 1.0 and len(scores) > 5


def test_kappa_definition():
    c = np.array([100.0, 200.0, 400.0])
    k, g = cost_model.kappa(c * 3, c)                 # exact up to scale → κ = 1
    assert abs(k - 1) < 1e-9 and abs(g - 1 / 3) < 1e-9
    k, _ = cost_model.kappa(np.array([1.0, 1.0]), np.array([1.0, 4.0]))
    assert abs(k - 4) < 1e-9                          # ratio spread 4 → κ = 4
    k, _ = cost_model.kappa(np.array([0.0, 1.0]), np.array([1.0, 1.0]))
    assert math.isinf(k)                              # "free" asks


def test_wire_sizes_match_swift():
    # values asserted by WireTests in Swift: request 19 B, probe reply 23 + 1 + 2K, …
    assert cost_model.REQUEST == 19
    assert cost_model.wire_bytes("P", 0, 3, 0) == 19 + 23 + 1 + 6
    assert cost_model.wire_bytes("T", 2, 3, 0) == 19 + 23 + 5 + 8
    assert cost_model.wire_bytes("S", 1, 3, 1000) == 19 + 23 + 1 + 1007


def test_fit_linear_recovers_parameters():
    n = np.repeat([1, 2, 4, 8], 50)
    s = 30 + 400 * n + np.random.default_rng(1).normal(0, 5, size=len(n))
    p = cost_model.fit_linear(n, s)
    assert abs(p["a"] - 30) < 5 and abs(p["c"] - 400) < 2


def test_paired_cluster_bootstrap_and_holm():
    rng = np.random.default_rng(0)
    rows = []
    for c in range(40):
        for e in range(5):
            base = rng.normal()
            rows.append({"cluster": c, "episode": f"{c}-{e}", "policy": "a", "net": base + 0.2})
            rows.append({"cluster": c, "episode": f"{c}-{e}", "policy": "b", "net": base})
    r = stats.paired_cluster_bootstrap(pd.DataFrame(rows), "a", "b", B=2000)
    assert abs(r["diff"] - 0.2) < 1e-9 and r["lo"] > 0 and r["p"] < 0.01 and r["n_clusters"] == 40
    adj = stats.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_model_registry_matches_swift():
    """models.py mirrors Sources/CaveCore/Models.swift (tags, names, folders)."""
    import pathlib, re
    from cave_analysis import models
    swift = (pathlib.Path(__file__).resolve().parents[2] / "Sources/CaveCore/Models.swift").read_text()
    rows = re.findall(r'ModelSpec\(tag: (\d+), family: "([^"]+)", name: "([^"]+)", dir: "([^"]+)"\)', swift)
    assert {int(t): (f, n, d) for t, f, n, d in rows} == models.REGISTRY


def test_model_tag_from_log_meta():
    from cave_analysis.models import tag_of, world_models
    assert tag_of("8B") == 8                       # logs written before the second family
    assert tag_of("FastVLM-1.5B") == 115
    assert tag_of("LFM2.5-VL-3B") == 230
    assert tag_of("whatever", 170) == 170
    assert tag_of("Qwen3-VL-2B", float("nan")) == 2
    assert tag_of("none") == 0
    world = {"devices": [{"id": 0, "model": 170}, {"id": 1, "model": 115}, {"id": 2, "model": 115}, {"id": 3, "model": 0}]}
    assert world_models(world) == [115, 170]


def test_default_assignment_per_family():
    from cave_analysis.prep.pack import default_assignment
    assert default_assignment(7)["models"] == {0: 8, 1: 4, 2: 4, 3: 2}
    a = default_assignment(7, "fastvlm")
    assert a["models"] == {0: 170, 1: 115, 2: 115, 3: 105} and a["owner"][6] == 3
    assert default_assignment(7, "lfm2.5-vl")["models"] == {0: 230, 1: 230, 2: 230, 3: 216}


def test_visibility_prefers_unoccluded_and_untruncated_views():
    from cave_analysis.prep.labels import visibility
    c = [{"frame": 0, "camera": 0, "bbox": [0.10, 0.20, 0.10, 0.30]},     # behind the next one
         {"frame": 0, "camera": 0, "bbox": [0.12, 0.25, 0.10, 0.35]},     # closer to the camera
         {"frame": 0, "camera": 1, "bbox": [0.00, 0.20, 0.10, 0.30]},     # touches the border
         {"frame": 0, "camera": 1, "bbox": [0.50, 0.20, 0.10, 0.30]}]
    s = visibility(c)
    assert s[0] < s[1] and s[1] == pytest.approx(1.0)
    assert s[2] == pytest.approx(0.3 * s[3])


def test_label_agreement_rejects_values_outside_the_vocabulary(tmp_path):
    from cave_analysis.prep.labels import agreement
    rows = "pid,upper,lower,bag,hat\n1,red,blue,none,no\n2,{},black,backpack,\n"
    (tmp_path / "a.csv").write_text(rows.format("gray"))
    (tmp_path / "b.csv").write_text(rows.format("gray"))
    r = agreement(tmp_path / "a.csv", tmp_path / "b.csv", tmp_path)
    assert r["upper"]["agree"] == 1.0 and r["hat"]["n"] == 2
    (tmp_path / "b.csv").write_text(rows.format("grey"))
    with pytest.raises(ValueError):
        agreement(tmp_path / "a.csv", tmp_path / "b.csv", tmp_path)


def test_adjudication_packet_and_merge(tmp_path):
    import json

    from cave_analysis.prep.labels import adjudication_packet, agreement, merge
    (tmp_path / "a.csv").write_text("pid,upper,lower,bag,hat\n1,red,blue,none,no\n2,gray,black,backpack,no\n")
    (tmp_path / "b.csv").write_text("pid,upper,lower,bag,hat\n1,red,blue,none,no\n2,black,black,shoulder bag,no\n")
    agreement(tmp_path / "a.csv", tmp_path / "b.csv", tmp_path)
    (tmp_path / "sheets").mkdir()
    for p in (1, 2):
        (tmp_path / "sheets" / f"{p}.jpg").write_bytes(b"jpg")
    d = adjudication_packet(tmp_path / "disagreements.csv", tmp_path / "sheets", tmp_path / "adj", "toy")
    s = (d / "manifest.js").read_text()
    m = json.loads(s[s.index("{"):s.rindex("}") + 1])
    assert [(it["pid"], it["attribute"]) for it in m["items"]] == [(2, "upper"), (2, "bag")]
    assert sorted(x.name for x in (d / "sheets").iterdir()) == ["2.jpg"] and (d / "adjudicate_tool.html").exists()
    # the page exports the disagreements with "final" filled; an undecided row becomes unknown
    (tmp_path / "adj.csv").write_text("pid,attribute,a,b,final\n2,upper,gray,black,gray\n2,bag,backpack,shoulder bag,\n")
    df = merge(tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "adj.csv", tmp_path / "out.csv").set_index("pid")
    assert (df.loc[2, "upper"], df.loc[2, "bag"], df.loc[1, "upper"]) == ("gray", "unknown", "red")


def test_admission_reads_dev_only_and_skips_unknown_truth(tmp_path):
    import json

    from cave_analysis import admission
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "identity_attrs.csv").write_text(
        "pid,upper,lower,bag,hat\n1,red,blue,none,no\n2,black,blue,none,no\n3,unknown,blue,none,no\n")
    cands = [{"frame": f, "camera": 0, "cand": c, "pid": c + 1, "bbox": [0.05, 0.3, 0.1, 0.1 * (c + 1)]}
             for f in (10, 20) for c in range(3)]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cands))
    eps = [{"frame": 10, "qk": 0, "attrs": {"upper": "red"}, "split": "dev"},
           {"frame": 20, "qk": 0, "attrs": {"upper": "red"}, "split": "train"}]
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))

    def j(frame, cand, pyes, answer):
        return json.dumps({"frame": frame, "cam": 0, "cand": cand, "qk": 0, "pyes": pyes, "answer": answer,
                           "model_sha": "abc"}) + "\n"
    # dev: pid 1 matches (0.9), pid 2 does not (0.2), pid 3 has no truth; train judgments are never read
    (tmp_path / "bank_7.jsonl").write_text(j(10, 0, 0.9, 1) + j(10, 1, 0.2, 0) + j(10, 2, 0.5, 2)
                                           + j(20, 0, 0.0, 0) + j(20, 1, 1.0, 1))
    # crop height is the bbox's h ([x, y, w, h]), not h − y
    assert admission.load_truth(tmp_path)[0][(10, 0, 2)] == (3, 0.1 * 3)
    m = admission.check(tmp_path, [7])["models"]["7"]
    assert (m["dev_judgments"], m["unsure"], m["no_truth"], m["positives"], m["negatives"]) == (3, 1, 1, 1, 1)
    assert m["auroc"] == 1.0 and m["criterion_i"] and m["criterion_ii"]
    # a judgment without P(yes) fails (i); reversed scores fail (ii)
    (tmp_path / "bank_8.jsonl").write_text(j(10, 0, 0.1, 0) + j(10, 1, 0.8, 1) + j(10, 2, None, 2))
    m = admission.check(tmp_path, [8])["models"]["8"]
    assert m["auroc"] == 0.0 and not m["criterion_i"] and not m["criterion_ii"]
    assert admission.auroc([True, False, True, False], [0.5, 0.5, 0.5, 0.5]) == 0.5
