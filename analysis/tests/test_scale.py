"""Scale-out (prereg.md): N-device worlds, the N = 4 check on result files, report scale."""

import numpy as np
import pandas as pd
import pytest

from cave_analysis import reports, scale
from cave_analysis.common import jsonable_world
from cave_analysis.prep.pack import default_assignment


def wildtrack_world():
    asg = default_assignment(7, "qwen3-vl")
    return jsonable_world(8, asg["owner"], asg["models"], crop_bytes=11819.0)


def test_worlds_follow_the_registered_camera_moves():
    base = wildtrack_world()
    worlds, moves = scale.scale_worlds(base)
    assert sorted(worlds) == [4, 5, 6, 7] and worlds[4] == base
    # prereg.md: N = 5 camera 5 (iPhone Air → copy), N = 6 camera 3 (iPad Air → copy), N = 7 camera 1 (Mac → mini copy)
    assert [(m["n"], m["camera"], m["from"], m["copy_of"], m["device"]) for m in moves] == \
        [(5, 5, 2, 2, 4), (6, 3, 1, 1, 5), (7, 1, 0, 3, 6)]
    w7 = worlds[7]
    owner = {c["camera"]: c["device"] for c in w7["cameras"]}
    assert sorted(owner.values()) == list(range(7))                     # one camera per device
    devs = {d["id"]: d for d in w7["devices"]}
    assert [(devs[i]["model"], devs[i].get("copy_of")) for i in (4, 5, 6)] == [(4, 2), (4, 1), (2, 3)]
    assert all("copy_of" not in devs[i] for i in range(4))
    for n in (5, 6):                                                    # nested: earlier moves are kept
        prev = {c["camera"]: c["device"] for c in worlds[n]["cameras"]}
        assert all(owner[c] == d for c, d in prev.items() if c not in {m["camera"] for m in moves if m["n"] > n})
    with pytest.raises(ValueError):                                     # N may not exceed the cameras
        scale.add_copy(w7, 2)
    with pytest.raises(ValueError):                                     # only measured devices are copied
        scale.add_copy(worlds[5], 4)


def test_ties_go_to_the_same_type_then_the_lowest_id():
    w = jsonable_world(4, {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 3}, {0: 8, 1: 4, 2: 4, 3: 2})
    _, mv = scale.add_copy(w, 1)          # tie Mac / iPad (2 each): the iPad, the copy's own type
    assert (mv["from"], mv["camera"]) == (1, 3)
    _, mv = scale.add_copy(w, 2)          # tie, no camera-rich iPhone Air: lowest id (the Mac)
    assert (mv["from"], mv["camera"]) == (0, 1)


LAB = dict(mode="isolated", mu=0, tmax_s=5, info="piggyback", staleness_ms=0, rate_per_s=0, warmup=0)


def _queries(lams, seeds=(0, 1), policies=("caved", "always_think"), episodes=(1, 2), shift=0.0):
    rows = []
    for p in policies:
        for lam in lams:
            for s in seeds:
                for e in episodes:
                    net = 0.1 * e + 0.01 * s + (0.05 if p == "caved" else 0) - (lam * 0.1 if p == "caved" else 0) + shift
                    rows.append({**LAB, "policy": p, "lambda": lam, "seed": s, "asker_set": e % 2, "query": 0, "asker": e % 2,
                                 "episode": e, "cluster": f"c{e}", "net": round(net, 6)})
    return pd.DataFrame(rows)


def _asks(lams, seeds=(0, 1)):
    rows = []
    for s in seeds:
        for lam in lams:                                     # λ-dependent: one simulation per λ
            rows.append({**LAB, "policy": "caved", "lambda": lam, "seed": s, "asker_set": 0, "query": 0, "req": 1, "asker": 0, "owner": 2})
        # λ-independent: simulated once, labelled with the grid's first λ
        rows.append({**LAB, "policy": "always_think", "lambda": lams[0], "seed": s, "asker_set": 0, "query": 0, "req": 1, "asker": 0, "owner": 1})
    return pd.DataFrame(rows)


def test_same_cells_compares_the_matching_rows_exactly(tmp_path):
    ref, n4 = tmp_path / "e2_main", tmp_path / "scale" / "isolated" / "n4"
    ref.mkdir(); n4.mkdir(parents=True)
    _queries([0.05, 0.2, 0.4]).to_csv(ref / "queries.csv", index=False)
    _asks([0.05, 0.2, 0.4]).to_csv(ref / "asks.csv", index=False)
    _queries([0.2]).to_csv(n4 / "queries.csv", index=False)
    _asks([0.2]).to_csv(n4 / "asks.csv", index=False)
    r = scale.check_n4(tmp_path / "scale", e2_dir=ref)
    assert r["pass"]
    q, a = r["isolated"]
    assert q["rows"] == q["ref_rows"] == 8 and q["identical"]
    assert a["identical"] and a["lambda_ignored_for"] == ["always_think"]
    # one changed field fails the check
    bad = _queries([0.2]); bad.loc[3, "net"] = 9.0
    bad.to_csv(n4 / "queries.csv", index=False)
    r = scale.check_n4(tmp_path / "scale", e2_dir=ref)
    assert not r["pass"] and r["isolated"][0]["first_difference"]["scale"]["net"] == "9.0"
    # a cell the reference does not have fails too
    _queries([0.3]).to_csv(n4 / "queries.csv", index=False)
    assert not scale.check_n4(tmp_path / "scale", e2_dir=ref)["pass"]


def test_report_scale(tmp_path):
    root = tmp_path / "e2_scale"
    cols = ["n_P", "n_T", "n_S", "n_C", "n_Y"]
    for n in (4, 5):
        d = root / "isolated" / f"n{n}"; d.mkdir(parents=True)
        q = _queries([0.2], policies=("caved", "always_think", "reference", "fastest"), episodes=range(1, 9))
        q.loc[q["policy"] == "reference", "net"] += 0.2
        q.loc[q["policy"] == "fastest", "net"] -= 0.1
        for c in cols:
            q[c] = 1
        q["timeouts"] = 0; q["utility"] = q["net"]
        q.to_csv(d / "queries.csv", index=False)
        d = root / "concurrent" / f"n{n}"; d.mkdir(parents=True)
        rows, dev = [], []
        for info, bonus in (("none", 0.0), ("piggyback", 0.06), ("oracle", 0.1)):
            for p in ("caved", "fastest"):
                for s in range(3):
                    for k in range(20):
                        net = 0.2 + (bonus if p == "caved" else 0) + 0.01 * ((k * 7 + s) % 5)
                        rows.append({**LAB, "mode": "concurrent", "policy": p, "lambda": 0.2, "seed": s, "info": info,
                                     "asker_set": "+".join(map(str, range(n))), "rate_per_s": 0.2, "query": k, "asker": k % n,
                                     "episode": k, "cluster": f"c{k % 6}", "net": net, "utility": net, "timeouts": 0,
                                     **{c: 1 for c in cols}})
                    for dv in range(n):
                        dev.append({"policy": p, "info": info, "seed": s, "device": dv, "utilization": 0.1 * (dv + 1)})
        pd.DataFrame(rows).to_csv(d / "queries.csv", index=False)
        pd.DataFrame(dev).to_csv(d / "devices.csv", index=False)
    r = reports.scale(root, B=200)
    vs = pd.read_csv(root / "report" / "scale_vs_fixed.csv")
    assert set(vs["n_devices"]) == {4, 5}
    iso = vs[vs["part"] == "isolated"]
    assert set(iso["best_fixed"]) == {"always_think"} and (iso["diff"] > 0).all()
    assert r["same_sign_as_n4"]["isolated/piggyback"] and r["same_sign_as_n4"]["concurrent/piggyback"]
    h3 = pd.read_csv(root / "report" / "scale_h3.csv")
    assert np.allclose(h3[h3["policy"] == "caved"]["share"], 0.6)
    summ = pd.read_csv(root / "report" / "scale_summary.csv")
    assert np.allclose(summ[(summ["part"] == "concurrent") & (summ["n_devices"] == 5)]["busiest_utilization"], 0.5)
    assert np.allclose(summ[(summ["part"] == "isolated") & (summ["policy"] == "reference")]["regret"], 0.0)
