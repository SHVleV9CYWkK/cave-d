"""End-to-end tests on the synthetic testbed: episodes, observation model, replay bank,
schedules, ingest / sanity / calibration on generated device logs, and (if built) the Swift
simulator reading the Python outputs."""

import json
import pathlib
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from cave_analysis import cost_model, ingest, reports, sanity, schedules, synthetic
from cave_analysis.common import REPO, read_json, read_jsonl, write_json, write_jsonl


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    info = synthetic.generate(d, n_frames=120, n_people=40, n_episodes={"train": 300, "dev": 100, "test": 100})
    return d, info


def test_splits_are_disjoint_in_identity_and_time(syn):
    d, _ = syn
    eps = read_jsonl(d / "episodes.jsonl")
    ids, blocks = {}, {}
    for e in eps:
        pid, block = e["cluster"].split("-")
        ids.setdefault(pid, set()).add(e["split"])
        blocks.setdefault(block, set()).add(e["split"])
    assert all(len(v) == 1 for v in ids.values())
    assert all(len(v) == 1 for v in blocks.values())
    assert abs(np.mean([e["target"] < 0 for e in eps]) - 0.25) < 0.02


def test_obs_model_and_replay_bank_formats(syn):
    d, _ = syn
    m = read_json(d / "obs_model.json")
    K = m["zones"]
    for key, rows in m["table"].items():
        assert len(key.split("-")) == 4
        assert np.asarray(rows).shape == (K + 1, K + 2)
        assert np.allclose(np.sum(rows, axis=1), 1)
    assert 0 < m["alpha"] <= 1
    rb = read_jsonl(d / "replay_bank.jsonl")
    assert len(rb) == len(read_jsonl(d / "episodes.jsonl"))
    cam = rb[0]["cams"][0]
    assert len(cam["probe"]) == K and set(cam["judge"]) == {"2", "4", "8"}


def cost_init_fixture(per_crop={0: 1245.0, 1: 1071.0, 2: 497.0, 3: 1430.0}, models={0: 8, 1: 4, 2: 4, 3: 2}):
    return {"devices": [{"id": d, "model": models[d], "service": {"judge": [{"a": 20.0, "c": c, "sd": 50.0}]}}
                        for d, c in per_crop.items()]}


def test_schedules_are_valid_session_configs(syn, tmp_path):
    d, _ = syn
    world, eps = read_json(d / "world.json"), read_jsonl(d / "episodes.jsonl")
    ci = cost_init_fixture()
    sessions = (schedules.g0("20261201", world, eps) + schedules.e1_p1("20261207", world, eps, reps=2, parts=2)
                + schedules.e1_p1("20261207", world, eps, reps=2, parts=1, condition="ul5", modes=("S",), remote_only=True)
                + schedules.e1_p2("20261208", world, eps, n=6) + schedules.e1_p3("20261209", world, eps, ci, minutes=1)
                + schedules.e1_local("20261209", world, eps, "qwen", c_reps=2, text_per_asker=1)
                + schedules.e1_local("20261209", world, eps, "fastvlm", t_ms=(1, 8), t_reps=2, c_reps=1, text_per_asker=1)
                + schedules.e1_p4("20261210", world, minutes=1)
                + schedules.e6("20270112", world, eps, minutes=1))
    names = [s["session"] for s in sessions]
    assert len(names) == len(set(names))
    for s in sessions:
        assert set(s) >= {"session", "experiment", "condition", "world", "schedules", "tmax_s", "seed", "info"}
        for dev, entries in s["schedules"].items():
            assert int(dev) in {x["id"] for x in world["devices"]}
            assert entries[0]["kind"] == "ping_peers"
            assert all(e["at_ms"] >= 0 for e in entries)
            for e in entries:
                if e["kind"] == "ask" and e["mode"] == "T":
                    owner = {c["camera"]: c["device"] for c in world["cameras"]}[e["camera"]]
                    assert {x["id"]: x["model"] for x in world["devices"]}[owner] > 0
    p1 = [s for s in sessions if s["experiment"] == "E1-P1"]
    asks = [e for s in p1 for v in s["schedules"].values() for e in v if e["kind"] == "ask"]
    assert len(asks) > 0
    owner = {c["camera"]: c["device"] for c in world["cameras"]}
    shaped = [(int(dev), e) for s in p1 if s["condition"] == "ul5" for dev, v in s["schedules"].items() for e in v
              if e["kind"] == "ask"]
    assert shaped and all(e["mode"] == "S" and owner[e["camera"]] != dev for dev, e in shaped)
    # every session waits for its last query (the controller stops at the last item's end)
    for s in sessions:
        for v in s["schedules"].values():
            assert all(e.get("duration_ms") == s["tmax_s"] * 1000 for e in v if e["kind"] == "query")
    p4 = [s for s in sessions if s["experiment"] == "E1-P4"]
    assert len(p4) == 1 and {int(k) for k, v in p4[0]["schedules"].items() if any(e["kind"] == "burn" for e in v)} \
        == {x["id"] for x in world["devices"] if x["model"]}
    lt = {s["condition"]: s for s in sessions if s["experiment"] == "E1-LT"}
    for cond, s in lt.items():
        first = {}
        for c, o in sorted(owner.items()):
            first.setdefault(o, c)
        for dev, v in s["schedules"].items():
            local = [e for e in v if e["kind"] == "ask"]
            assert all(e["camera"] == first[int(dev)] for e in local)
            assert {e["mode"] for e in local} == ({"C"} if cond == "qwen" else {"T", "C"})
        assert s["policy"]["kind"] == "text"


def test_p1_spacing_changes_timing_only(syn):
    """Measured spacing without cooling breaks keeps the trials, their split and the episodes."""
    d, _ = syn
    world, eps = read_json(d / "world.json"), read_jsonl(d / "episodes.jsonl")
    def asks(sessions):
        return [[(int(dev), e["camera"], e["mode"], e["n"], e["episode"]) for dev, v in s["schedules"].items()
                 for e in sorted(v, key=lambda e: e["at_ms"]) if e["kind"] == "ask"] for s in sessions]
    def end(s):
        return max(e["at_ms"] for v in s["schedules"].values() for e in v)
    old = schedules.e1_p1("20261207", world, eps, reps=3, parts=3)
    owner = {c["camera"]: c["device"] for c in world["cameras"]}
    cells = {(int(dev), owner[e["camera"]], e["mode"], e["n"]) for s in old for dev, v in s["schedules"].items()
             for e in v if e["kind"] == "ask"}
    measured = {c: 1000.0 for c in cells}
    new = schedules.e1_p1("20261207", world, eps, reps=3, parts=3, measured=measured, slack=1.3, gap_ms=1500, cool_ms=0)
    assert asks(new) == asks(old)
    for s in new:
        at = sorted(e["at_ms"] for v in s["schedules"].values() for e in v if e["kind"] == "ask")
        assert all(abs((b - a) - 2800) < 0.2 for a, b in zip(at, at[1:]))       # 1.3 × 1000 + 1500, no breaks
        assert "no cooling breaks" in s["notes"]["spacing"]
    assert all(end(n) < end(o) for n, o in zip(new, old)) and "spacing" not in old[0]["notes"]


def test_p3_plan_sends_every_asker_to_the_fastest_device(syn):
    d, _ = syn
    world = read_json(d / "world.json")
    plan = schedules.p3_plan(world, cost_init_fixture())
    assert plan["responder"] == 2 and plan["askers"] == [1, 3, 0]
    n_cams = sum(c["device"] == 2 for c in world["cameras"])
    assert plan["query_service_s"] == pytest.approx(n_cams * (20 + 497 * world["m"]) / 1000)
    assert plan["rates"][0.3] == pytest.approx(0.3 / plan["query_service_s"])
    tie = schedules.p3_plan(world, cost_init_fixture(per_crop={0: 1245.0, 1: 497.0, 2: 497.0, 3: 1430.0}))
    assert tie["responder"] == 1 and tie["askers"] == [2, 3, 0]     # first in order, like Swift's min


def test_timing_pack_has_enough_crops_and_no_labels(tmp_path):
    from cave_analysis.common import jsonable_world
    from cave_analysis.prep import timing
    from cave_analysis.prep.pack import default_assignment
    rng = np.random.default_rng(0)
    cands = []
    for f in range(0, 200, 5):
        for c in range(7):
            n = 9 if f % 10 == 0 else 3
            cands += [{"frame": f, "camera": c, "cand": i, "zone": int(rng.integers(-1, 8)), "pid": i,
                       "bbox": [0.1, 0.1, 0.1, 0.3], "crop": f"crops/{f}_{c}_{i}.jpg", "bytes": 12000} for i in range(n)]
    asg = default_assignment(7)
    world = jsonable_world(8, asg["owner"], asg["models"])
    s = timing.build(cands, {"K": 8, "zones": []}, world, tmp_path, "wildtrack", n_frames=10, per_frame=2)
    assert s["frames"] == 10 and s["episodes"] == 20 and min(s["min_per_view"].values()) >= 8
    eps = read_jsonl(tmp_path / "episodes.jsonl")
    assert all(e["split"] == "timing" and e["target"] == -1 and e["zone"] == 8 for e in eps)
    texts = {q["text"] for q in read_json(tmp_path / "queries.json")["queries"]}
    assert {e["text"] for e in eps} <= texts
    assert read_json(tmp_path / "obs_model.json")["table"] == {}
    assert "pid" in read_jsonl(tmp_path / "candidates.jsonl")[0]          # stripped only when packed
    with pytest.raises(ValueError):
        timing.build(cands, {"K": 8, "zones": []}, world, tmp_path, "wildtrack", n_frames=30)


def fake_session(root: pathlib.Path, name: str, experiment: str, rng) -> pathlib.Path:
    """Device logs with the event schema of the app (Telemetry.event)."""
    s = root / name
    s.mkdir(parents=True)
    cfg = {"session": name, "experiment": experiment, "condition": "base", "schedules": {"0": [{}], "1": [{}]}}
    write_json(s / "session.json", cfg)
    per_crop = {0: 400.0, 1: 800.0}
    for dev in (0, 1):
        ev, t = [], 1000.0
        ev.append({"type": "session_start", "t": t, "dev": dev, "sess": name, "model": "8B" if dev == 0 else "4B"})
        ev.append({"type": "schedule_start", "t": t, "dev": dev, "t0": t})
        for i in range(120):
            n = int(rng.choice([1, 2, 4, 8]))
            svc = 30 + per_crop[dev] * n * (1 + 0.15 * (i > 80)) + rng.normal(0, 10)
            th = 1 if i > 80 else 0
            t += svc + 50
            ev.append({"type": "infer", "t": t, "dev": dev, "tag": "think", "n": n, "kind": "judge",
                       "service_ms": svc, "wait_ms": 0, "pred_ms": svc, "thermal": th})
            ev.append({"type": "sample", "t": t, "dev": dev, "thermal": th})
        for j in range(30):
            ev.append({"type": "ping", "t": t + j, "dev": dev, "peer": 1 - dev, "rtt": float(rng.normal(8, 1))})
        ev.append({"type": "serve", "t": t, "dev": dev, "kind": "P", "proc_ms": 3.0})
        for j in range(20):
            ev.append({"type": "query_start", "t": t + 10 * j, "dev": dev, "q": j, "episode": j, "policy": "caved", "y": 0})
            ev.append({"type": "commit", "t": t + 10 * j + 5, "dev": dev, "q": j, "episode": j, "action": 0, "utility": 1.0,
                       "elapsed": 1500.0, "timeouts": 0, "rounds": 1})
        for j in range(40):
            mode, nn = ("T", 4) if j % 2 else ("S", 2)
            other = 1 - dev
            el = (30 + per_crop[other] * 4 + 8) if mode == "T" else (30 + per_crop[dev] * 2 + 8 + 60_000 / 2500)
            t += el + 2 * per_crop[1] * 4 + 500          # one ask in flight at a time on the testbed
            ev.append({"type": "raw_ask", "t": t, "dev": dev, "entry": j, "episode": 0, "cam": other, "owner": other,
                       "mode": mode, "n": nn, "elapsed": el, "outcome": 0, "timeout": False})
        ev.append({"type": "schedule_done", "t": t + 1, "dev": dev})
        write_jsonl(s / f"dev{dev}.jsonl", ev)
    return s


def test_ingest_sanity_and_calibration(tmp_path):
    rng = np.random.default_rng(0)
    s = fake_session(tmp_path, "20261207-E1-P1-base-1", "E1-P1", rng)
    sizes = ingest.write(s)
    assert sizes["infer"] == 240 and sizes["queries"] == 40
    r = sanity.check(s)
    assert r["ok"], r["issues"]
    t = {n: ingest.load([s], n) for n in ingest.TABLES}
    ci, tb, kap = cost_model.calibrate(t, K=6, crop_bytes=30_000)
    dev0 = next(d for d in ci["devices"] if d["id"] == 0)
    assert abs(dev0["service"]["judge"][0]["c"] - 400) < 15
    assert ci["thermal_slowdown"][1] > 1.05
    assert ci["byte_gamma"] > 0 and kap["bytes"]["kappa"] > kap["static"]["kappa"]
    checks = reports.e1(t, tmp_path / "e1")
    assert "H1a" in checks
    assert checks["P1_excluded"]["asks"] == 80


def test_calibration_network_sessions_and_burn_heat(tmp_path):
    """Links and γ/κ can be restricted to unshaped sessions; the heat model uses burn sessions only."""
    rng = np.random.default_rng(0)
    sessions = {}
    for name, per_ms in (("20261207-E1-P1-base-1", 2500.0), ("20261207-E1-P1-ul5-1", 625.0)):
        s = fake_session(tmp_path, name, "E1-P1", rng)
        for dev in (0, 1):
            log = s / f"dev{dev}.jsonl"
            ev = read_jsonl(log)
            recv = [{"type": "ask_recv", "t": 9000.0 + j, "dev": dev, "q": -1 - j, "req": j, "ask": f"S{1 - dev}@{1 - dev}n2",
                     "bytes_in": 60_000.0, "rtt": 8.0 + 60_000.0 / per_ms, "elapsed": 900.0, "timeout": False}
                    for j in range(10)]
            write_jsonl(log, ev[:-1] + recv + ev[-1:])
        sessions[name] = s
    burn = fake_session(tmp_path, "20261207-E1-P4-all-1", "E1-P4", rng)
    for dev in (0, 1):
        log = burn / f"dev{dev}.jsonl"
        ev = read_jsonl(log)
        for e in ev:
            if e["type"] == "infer":
                e["tag"] = "burn"
        write_jsonl(log, ev)
    paths = list(sessions.values()) + [burn]
    t = {n: ingest.load(paths, n) for n in ingest.TABLES}
    ci_all, tb_all, kap_all = cost_model.calibrate(t, K=6, crop_bytes=30_000)
    ci, tb, kap = cost_model.calibrate(t, K=6, crop_bytes=30_000, network_sessions={"20261207-E1-P1-base-1"})
    bw = {(l["from"], l["to"]): l["bytes_per_ms"] for l in ci["links"]}
    assert all(abs(v - 2500.0) < 50 for v in bw.values())          # bytes / (rtt − median ping)
    assert any(l["bytes_per_ms"] < 2000 for l in ci_all["links"])
    assert kap["bytes"]["n"] == 80 and kap_all["bytes"]["n"] == 240
    tb_burn = {n: v[v["session"] == "20261207-E1-P4-all-1"] for n, v in t.items() if not v.empty and "session" in v}
    expect = cost_model.heat_model(tb_burn["infer"], tb_burn["samples"])
    assert {d["id"]: d["thermal"] for d in tb["devices"]} == expect
    # FastVLM: service from its own session, links from another calibration
    ci2, tb2 = cost_model.take_links(ci_all, tb_all, ci, tb)
    assert ci2["links"] == ci["links"] and tb2["links"] == tb["links"] and tb2["default_link"] == tb["default_link"]
    assert ci2["devices"] == ci_all["devices"] and ci_all["links"] != ci["links"]


def test_sanity_e1_timeouts_fail_raw_asks_only(tmp_path):
    """In E1 a timed-out raw ask (q < 0) fails the session; timeouts of asks made by queries hit
    the policy deadline (E1/P3 herding) and are only reported."""
    rng = np.random.default_rng(0)
    s = fake_session(tmp_path, "20261207-E1-P3-n3u45-1", "E1-P3", rng)
    log = s / "dev0.jsonl"
    ev = read_jsonl(log)
    recv = [{"type": "ask_recv", "t": 5000.0 + j, "dev": 0, "q": j, "req": j, "ask": "T4@1n4", "timeout": j < 5,
             "elapsed": 30_000.0} for j in range(20)]
    write_jsonl(log, ev[:-1] + recv + ev[-1:])
    r = sanity.check(s)
    assert r["ok"], r["issues"]
    assert r["info"]["ask_timeout_rate"] == 0.25 and "timeout_warning" in r["info"]
    write_jsonl(log, ev[:-1] + recv + [{"type": "ask_recv", "t": 6000.0, "dev": 0, "q": -3, "req": 99,
                                        "ask": "T4@1n4", "timeout": True, "elapsed": 120_000.0}] + ev[-1:])
    r = sanity.check(s)
    assert not r["ok"] and any("raw asks timed out" in i for i in r["issues"])


def test_p1_excludes_asks_that_overlap_or_were_retried():
    """Asks are excluded when an earlier ask sharing a device is still running at their start,
    or when the judging device's inference job for them was retried."""
    def ask(dev, owner, mode, end, el):
        return {"kind": "raw_ask", "experiment": "E1-P1", "session": "s", "dev": dev, "owner": owner, "mode": mode,
                "n": 2, "t": 1000.0 + end, "elapsed": el, "timeout": False}
    asks = pd.DataFrame([ask(1, 3, "T", 3000, 2000),      # 1→3 T, 1000–3000
                         ask(1, 2, "T", 5000, 1500),      # starts at 3500: clean
                         ask(1, 3, "T", 9000, 4000),      # 5000–9000, judged on 3 and retried
                         ask(3, 0, "S", 10000, 2000),     # starts at 8000 while 1→3 runs: overlap
                         ask(2, 1, "T", 9900, 900)])      # starts as 1→3 ends, shares nothing with 3→0: clean
    events = pd.DataFrame([{"session": "s", "dev": d, "t": 1000.0, "type": "schedule_start"} for d in range(4)])
    infer = pd.DataFrame([{"session": "s", "dev": 3, "t": 1000.0 + 8990, "attempts": 2},
                          {"session": "s", "dev": 2, "t": 1000.0 + 4990, "attempts": 1}])
    r = reports.p1_clean(asks, events, infer).sort_values("start")
    assert r["excluded"].tolist() == ["", "", "retry", "overlap", ""]
    assert r["start"].tolist() == [1000.0, 3500.0, 5000.0, 8000.0, 9000.0]


def test_synth_jobs_are_modelled_as_constant():
    rng = np.random.default_rng(0)
    rows = [{"dev": 0, "kind": "synth", "n": 1, "service_ms": float(x), "thermal": 0, "tag": "synth"}
            for x in rng.normal(5000, 200, 8)]
    rows += [{"dev": 0, "kind": "describe", "n": n, "service_ms": 50 + 1500 * n + float(rng.normal(0, 20)), "thermal": 0,
              "tag": "local"} for n in (1, 2, 4) for _ in range(6)]
    prof = cost_model.service_profiles(pd.DataFrame(rows))
    syn = prof[0]["synth"][0]
    assert syn["c"] == 0 and abs(syn["a"] - 5000) < 200 and list(syn["samples"]) == ["1"]
    assert abs(prof[0]["describe"][0]["c"] - 1500) < 30


@pytest.mark.skipif(not (REPO / ".build" / "release" / "cave-replay").exists(), reason="swift build -c release first")
def test_swift_simulator_reads_python_outputs(syn, tmp_path):
    d, _ = syn
    cfg = {"name": "pytest", "inputs": {k: str(d / v) for k, v in {
        "episodes": "episodes.jsonl", "bank": "replay_bank.jsonl", "obs_model": "obs_model.json",
        "testbed": "testbed.json", "world": "world.json", "cost_init": "cost_init.json"}.items()},
        "split": "test", "mode": "isolated", "lambdas": [0.2], "tmax_s": [5], "seeds": [0], "max_episodes": 5,
        "policies": [{"name": "caved", "kind": "caved"}, {"name": "reference", "kind": "reference", "cost": "oracle"},
                     {"name": "always_think", "kind": "always_think"}]}
    write_json(tmp_path / "cfg.json", cfg)
    exe = REPO / ".build" / "release" / "cave-replay"
    out = subprocess.run([str(exe), "run", "--config", str(tmp_path / "cfg.json"), "--out", str(tmp_path / "res"),
                          "--threads", "2"], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    q = pd.read_csv(tmp_path / "res" / "queries.csv")
    assert len(q) == 5 * 4 * 3
    assert (q["elapsed_ms"] <= 5000 + 1e-6).all()
    meta = json.loads((tmp_path / "res" / "run_meta.json").read_text())
    assert not meta["config_path"].startswith("/")          # anonymity: no absolute paths
    checks = reports.e2(tmp_path / "res", d / "episodes.jsonl", B=200)
    assert "regret" in checks


def test_synth_profile_pools_levels_when_level0_is_short():
    """A device with 5 synth jobs, some warm, still gets a synth profile (else Replay uses 1000 ms)."""
    rows = [{"dev": 1, "kind": "synth", "tag": "synth", "n": 1, "thermal": th, "service_ms": v}
            for th, v in ((0, 4900.0), (0, 4950.0), (0, 4960.0), (1, 5040.0), (2, 4850.0))]
    rows += [{"dev": 3, "kind": "synth", "tag": "synth", "n": 1, "thermal": 1, "service_ms": 1000.0 + j} for j in range(5)]
    rows += [{"dev": 2, "kind": "synth", "tag": "synth", "n": 1, "thermal": 0, "service_ms": 600.0} for _ in range(4)]
    prof = cost_model.service_profiles(pd.DataFrame(rows))
    assert len(prof[1]["synth"]) == 1 and abs(prof[1]["synth"][0]["a"] - 4940.0) < 1e-6
    assert abs(prof[3]["synth"][0]["a"] - 1002.0) < 1e-6
    assert 2 not in prof                                       # fewer than 5 jobs: no profile
