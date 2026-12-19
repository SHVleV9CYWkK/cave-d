"""Command-line interface: ``python -m cave_analysis <command> …`` (run from the repository root).

See docs/PIPELINE.md for the order of commands and the files each one reads and writes.
Every command that writes a derived file also writes ``<file>.meta.json`` (script, commit,
input hashes, parameters).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from . import common, models
from .common import read_json, read_jsonl, write_json, write_jsonl, write_meta

P = pathlib.Path


def _ds(a):
    from .prep import datasets
    return datasets.load(a.dataset, a.root)


# ------------------------------------------------------------------------- data preparation

def cmd_check_calib(a):
    from .prep import datasets
    print(json.dumps(datasets.check_calibration(_ds(a)), indent=1))


def cmd_list_images(a):
    from .prep import datasets
    print(datasets.list_images(_ds(a), a.out), "images")


def cmd_zones(a):
    from .prep import zones
    ds = _ds(a)
    calibs = [ds.calibration(c) for c in range(ds.n_cams)]
    pos = np.array([p["ground"] for f in ds.frames for p in ds.annotations(f)])
    lo, hi = np.percentile(pos, a.margin, axis=0), np.percentile(pos, 100 - a.margin, axis=0)
    res = zones.search((lo[0], hi[0], lo[1], hi[1]), calibs, ds.image_size, pos, Ks=tuple(a.ks))
    res.update({"dataset": ds.name, "units": ds.units})
    write_json(a.out, res)
    write_meta(a.out, "zones", [], {"ks": a.ks, "margin": a.margin})
    print(f"K = {res['K']}, coverage {res['coverage']}")


def cmd_candidates(a):
    from .prep import candidates
    ds = _ds(a)
    z = read_json(a.zones)["zones"]
    n = candidates.build(ds, z, P(a.out_dir), None if a.gt_boxes else P(a.detections), a.min_conf, a.min_height)
    write_meta(P(a.out_dir) / "candidates.jsonl", "candidates", [a.zones] + ([] if a.gt_boxes else [a.detections]),
               {"gt_boxes": a.gt_boxes, "min_conf": a.min_conf, "min_height": a.min_height})
    print(n, "candidates")


def cmd_labels(a):
    from .prep import labels
    if a.action == "template":
        pids = sorted({c["pid"] for c in read_jsonl(a.candidates) if c["pid"] >= 0})
        for who in ("A", "B"):
            labels.template(pids, P(a.out), who)
    elif a.action == "sheets":
        print(labels.contact_sheets(read_jsonl(a.candidates), P(a.candidates).parent, P(a.out)), "identities")
    elif a.action == "packet":
        cands = read_jsonl(a.candidates)
        pids = sorted({c["pid"] for c in cands if c["pid"] >= 0})
        sheets = P(a.out) / "sheets"
        if not any(sheets.glob("*.jpg")):
            labels.contact_sheets(cands, P(a.candidates).parent, sheets)
        for who in ("A", "B"):
            print(common.rel(labels.packet(sheets, pids, P(a.out), who, a.dataset or P(a.candidates).parent.name)),
                  len(pids), "identities")
    elif a.action == "agree":
        print(json.dumps(labels.agreement(P(a.a), P(a.b), P(a.out)), indent=1))
    elif a.action == "adjudicate":
        dis = P(a.disagreements)
        d = labels.adjudication_packet(dis, P(a.sheets) if a.sheets else dis.parent / "sheets", P(a.out),
                                       a.dataset or dis.parent.parent.name)
        print(common.rel(d))
    elif a.action == "merge":
        labels.merge(P(a.a), P(a.b), P(a.adjudicated) if a.adjudicated else None, P(a.out))


def cmd_episodes(a):
    import pandas as pd

    from .prep import episodes
    from .prep.geometry import zone_of
    ds = _ds(a)
    zs = read_json(a.zones)
    people = {f: {p["pid"]: zone_of(*p["ground"], zs["zones"]) for p in ds.annotations(f)} for f in ds.frames}
    lab = pd.read_csv(a.labels, dtype=str).fillna("unknown")
    attrs = {int(r["pid"]): {k: r[k] for k in ("upper", "lower", "bag", "hat")} for _, r in lab.iterrows()}
    eps, qs = episodes.generate(ds.frames, people, attrs, zs["K"], ds.name,
                                {"train": a.n_train, "dev": a.n_dev, "test": a.n_test}, neg_ratio=a.neg_ratio,
                                block_frames=a.block_frames, seed=a.seed)
    out = P(a.out_dir)
    write_jsonl(out / "episodes.jsonl", eps)
    write_json(out / "queries.json", {"queries": qs})
    write_meta(out / "episodes.jsonl", "episodes", [a.zones, a.labels], {k: v for k, v in vars(a).items() if k != "f"})
    s = episodes.split_summary(eps)
    print(json.dumps(s, indent=1))
    if s["test"]["clusters"] < 30:
        print("G2 WARNING: fewer than 30 test clusters", file=sys.stderr)


def cmd_embed(a):
    from .prep import embed
    d = P(a.dir)
    cands = read_jsonl(d / "candidates.jsonl")
    qs = read_json(d / "queries.json")["queries"]
    img = embed.image_embeddings([d / c["crop"] for c in cands])
    txt = embed.text_embeddings([q["text"] for q in qs])
    embed.save(img, d / "emb" / "img_emb.f16")
    embed.save(txt, d / "emb" / "txt_emb.f16")
    write_json(d / "emb" / "emb_meta.json", {"model": embed.MODEL, "pretrained": embed.PRETRAINED, "dim": int(img.shape[1]),
                                             "images": len(cands), "texts": len(qs)})
    write_meta(d / "emb" / "img_emb.f16", "embed", [d / "candidates.jsonl", d / "queries.json"])


def _load_emb(d: P):
    from .prep import embed
    dim = read_json(d / "emb" / "emb_meta.json")["dim"]
    return embed.load(d / "emb" / "img_emb.f16", dim), embed.load(d / "emb" / "txt_emb.f16", dim)


def cmd_relevance(a):
    from .prep import relevance
    d = P(a.dir)
    eps = read_jsonl(d / "episodes.jsonl")
    cands = read_jsonl(d / "candidates.jsonl")
    img, txt = _load_emb(d)
    K = read_json(d / "zones.json")["K"]
    cams = sorted({c["camera"] for c in cands})
    rows = relevance.build(eps, cands, img, {q: txt[q] for q in range(len(txt))}, K, cams)
    write_jsonl(d / "relevance.jsonl", rows)
    tau, f1 = relevance.tau_probe(rows, {e["id"]: e for e in eps}, K)
    write_json(d / "probe_threshold.json", {"tau_p_q": tau, "f1_train": f1})
    write_meta(d / "relevance.jsonl", "relevance", [d / "episodes.jsonl", d / "candidates.jsonl", d / "emb" / "img_emb.f16"])
    print(f"τ_P = {tau} (train F1 {f1:.3f})")


def cmd_world(a):
    from .prep.pack import default_assignment
    asg = default_assignment(a.n_cams, a.family)
    if a.mini_model is not None:
        asg["models"][3] = a.mini_model
    K = read_json(a.zones)["K"]
    write_json(a.out, common.jsonable_world(K, asg["owner"], asg["models"], crop_bytes=a.crop_bytes))
    print(read_json(a.out))


def cmd_scale_worlds(a):
    from . import scale
    base = read_json(a.world)
    copies = tuple(int(x) for x in a.copies.split(","))
    worlds, moves = scale.scale_worlds(base, copies)
    out = P(a.out_dir)
    for n, w in sorted(worlds.items()):
        if n == len(base["devices"]):
            continue                     # N = 4 is the base world itself (configs point at it)
        write_json(out / f"world_n{n}.json", w)
        write_meta(out / f"world_n{n}.json", "scale_worlds", [a.world], {"copies": list(copies), "n": n})
    for m in moves:
        print(f"N = {m['n']}: device {m['device']} (copy of {m['copy_of']}) takes camera {m['camera']} from device {m['from']}")


def cmd_pack(a):
    from .prep import pack
    d = P(a.dir)
    world = read_json(d / "world.json")
    cands = read_jsonl(d / "candidates.jsonl")
    img, txt = _load_emb(d)
    qs = read_json(d / "queries.json")["queries"]
    eps = read_jsonl(d / "episodes.jsonl")
    zones = read_json(d / "zones.json")
    extra = {"obs_model.json": d / "obs_model.json", "cost_init.json": P(a.cost_init) if a.cost_init else None,
             "decide_beliefs.json": d / "decide_beliefs.json"}     # E7 decide() benchmark (cave-replay decide-beliefs)
    owner = {c["camera"]: c["device"] for c in world["cameras"]}
    all_cams = sorted(owner)
    emb_model = read_json(d / "emb" / "emb_meta.json").get("model", "MobileCLIP-S2")
    root = P(a.crops_root) if a.crops_root else d
    meta = pack.build(d / "pack_all", root, read_json(d / "zones.json").get("dataset", d.name), all_cams, cands, img, qs, txt,
                      zones, world, eps, extra, embedding_model=emb_model)
    print("pack_all", meta)
    for dev in sorted(set(owner.values())):
        cams = [c for c, o in owner.items() if o == dev]
        out = P(a.out) / f"dev{dev}" / "pack"
        m = pack.build(out, root, meta["dataset"], cams, cands, img, qs, txt, zones, world, eps, extra,
                       embedding_model=emb_model)
        write_json(P(a.out) / f"dev{dev}" / "device.json",
                   {"device_id": dev, "model_dir": None if world["devices"][dev]["model"] == 0
                    else f"models/{models.folder(world['devices'][dev]['model'])}",
                    "model_tag": world["devices"][dev]["model"], "pack_dir": "pack", "autostart": False})
        print(f"dev{dev}", m["count"], "candidates, cameras", m["cameras"])


def cmd_timing_pack(a):
    from .prep import timing
    from .prep.pack import default_assignment
    cands = read_jsonl(a.candidates)
    zs = read_json(a.zones)
    asg = default_assignment(a.n_cams, a.family)
    sizes = [c["bytes"] for c in cands if c.get("bytes")]
    world = common.jsonable_world(zs["K"], asg["owner"], asg["models"], crop_bytes=round(float(np.mean(sizes))))
    out = P(a.out_dir)
    summary = timing.build(cands, zs, world, out, a.dataset, n_frames=a.frames, per_frame=a.per_frame, seed=a.seed)
    write_meta(out / "episodes.jsonl", "timing_pack", [a.candidates, a.zones],
               {"family": a.family, "frames": a.frames, "per_frame": a.per_frame, "seed": a.seed})
    print(json.dumps(summary, indent=1))
    print(f"next: pack --dir {common.rel(out)} --crops-root {common.rel(P(a.candidates).parent)} --cost-init … --out …")


def _models(d: P) -> list[int]:
    """Model tags that run in d/world.json: they select the bank, synth and description files."""
    return models.world_models(read_json(d / "world.json"))


def _bank(d: P, tags=None):
    from .bank import Bank
    tags = _models(d) if tags is None else tags
    return Bank({g: d / f"bank_{g}.jsonl" for g in tags if (d / f"bank_{g}.jsonl").exists()})


def cmd_admission(a):
    from . import admission
    d = P(a.dir)
    tags = [int(t) for t in a.tags]
    res = admission.check(d, tags, a.threshold)
    out = P(a.out) if a.out else d / "admission.json"
    write_json(out, res)
    write_meta(out, "admission", [d / "candidates.jsonl", d / "episodes.jsonl", d / "labels" / "identity_attrs.csv"]
               + [d / f"bank_{t}.jsonl" for t in tags], {"tags": tags, "threshold": a.threshold})
    print(admission.summary(res))


def cmd_obs_model(a):
    from . import obs_model
    d = P(a.dir)
    eps = read_jsonl(d / "episodes.jsonl")
    rel = read_jsonl(d / "relevance.jsonl")
    bank = _bank(d)
    world = read_json(d / "world.json")
    K = read_json(d / "zones.json")["K"]
    tau = a.tau if a.tau is not None else read_json(d / "probe_threshold.json")["tau_p_q"]
    eps_by = {e["id"]: e for e in eps}
    for g in bank.models:
        mm = bank.rank_mismatches(g, rel, eps_by)
        if mm:
            print(f"WARNING: {mm} bank ranks differ from the canonical ranking (model {g})", file=sys.stderr)
    model, diag = obs_model.build(eps, rel, bank, world, K, tau, m=a.m, k=a.k, eta=a.eta,
                                  flag_threshold=a.flag_threshold, alpha=a.alpha, source=d.name)
    out = d / a.out
    write_json(out, model)
    write_json(out.with_suffix(".diag.json"), diag)
    write_meta(out, "obs_model", [d / "episodes.jsonl", d / "relevance.jsonl"] + [d / f"bank_{g}.jsonl" for g in bank.models],
               {"tau": tau, "m": a.m, "k": a.k, "eta": a.eta, "flag_threshold": a.flag_threshold})
    print(f"α = {model['alpha']}, {len(model['table'])} keys, min train count {diag['min_train_count']}; bank {diag['bank']}")
    for g, s in diag["bank"].items():
        if s["unsure_rate"] > 0.10:
            print(f"WARNING: model {g} answers 'unsure' {s['unsure_rate']:.1%} of the time (> 10 %: revise the prompt)", file=sys.stderr)


def cmd_replay_bank(a):
    from . import replay_bank
    d = P(a.dir)
    rows = replay_bank.build(read_jsonl(d / "episodes.jsonl"), read_jsonl(d / "relevance.jsonl"), _bank(d),
                             {g: d / f"synth_{g}.jsonl" for g in _models(d)},
                             {g: d / f"descriptions_{g}.jsonl" for g in _models(d)})
    write_jsonl(d / "replay_bank.jsonl", rows)
    write_meta(d / "replay_bank.jsonl", "replay_bank", [d / "episodes.jsonl", d / "relevance.jsonl"])
    print(len(rows), "episodes")


def cmd_track_c(a):
    """prereg-v2 §4: Track C observation model and replay bank per evidence quality q."""
    from . import obs_model, replay_bank
    from .bank import MixedBank
    d, out = P(a.dir), P(a.out)
    eps, rel = read_jsonl(d / "episodes.jsonl"), read_jsonl(d / "relevance.jsonl")
    world, K = read_json(d / "world.json"), read_json(d / "zones.json")["K"]
    tau = read_json(d / "probe_threshold.json")["tau_p_q"]
    base = _bank(d)
    pid = {(c["frame"], c["camera"], c["cand"]): c["pid"] for c in read_jsonl(d / "candidates.jsonl")}
    inputs = [d / "episodes.jsonl", d / "relevance.jsonl", d / "candidates.jsonl"] + [d / f"bank_{g}.jsonl" for g in base.models]
    for q in a.q:
        bank = MixedBank(base, q, pid)
        model, diag = obs_model.build(eps, rel, bank, world, K, tau, m=a.m, k=a.k, eta=a.eta, source=f"{d.name} track C q={q:g}")
        if q == 0 and (d / "obs_model.json").exists():
            reg = read_json(d / "obs_model.json")
            diff = max(float(np.abs(np.asarray(model["table"][k]) - np.asarray(reg["table"][k])).max()) for k in reg["table"])
            if model["alpha"] != reg["alpha"] or set(model["table"]) != set(reg["table"]) or diff > 1e-12:
                sys.exit(f"q = 0 does not reproduce {common.rel(d / 'obs_model.json')} (α {model['alpha']} vs {reg['alpha']}, max diff {diff})")
            print("q = 0 reproduces the registered observation model")
        qd = out / f"q{q:g}"
        params = {"q": q, "m": a.m, "k": a.k, "eta": a.eta, "tau": tau}
        write_json(qd / "obs_model.json", model)
        write_json(qd / "obs_model.diag.json", diag)
        write_meta(qd / "obs_model.json", "track_c.obs_model", inputs, params)
        rows = replay_bank.build(eps, rel, bank, {g: d / f"synth_{g}.jsonl" for g in _models(d)},
                                 {g: d / f"descriptions_{g}.jsonl" for g in _models(d)},
                                 splits=set(a.splits) if a.splits else None)
        write_jsonl(qd / "replay_bank.jsonl", rows)
        write_meta(qd / "replay_bank.jsonl", "track_c.replay_bank", inputs, params | {"splits": a.splits})
        print(f"q = {q:g}: α {model['alpha']}, {len(model['table'])} keys, {len(rows)} episodes → {common.rel(qd)}")


def cmd_v2_report(a):
    """prereg-v2 §6: B1, B2, q*, B3."""
    from . import v2
    tc = {float(k): P(v) for k, v in (x.split("=", 1) for x in a.track_c)}
    r = v2.report(P(a.track_r), tc, P(a.episodes), P(a.out), P(a.e3) if a.e3 else None, B=a.B)
    print(json.dumps(r["head"], indent=1, default=float))


def cmd_judges(a):
    """prereg-v2 §7: judge leaderboard."""
    from . import judges
    d = P(a.dir)
    tags = [int(t) for t in a.tags]
    res = judges.leaderboard(d, tags, split=a.split, B=a.B)
    out = P(a.out)
    write_json(out / "judges.json", res)
    write_meta(out / "judges.json", "judges", [d / "episodes.jsonl", d / "relevance.jsonl", d / "candidates.jsonl"]
               + [d / f"bank_{t}.jsonl" for t in tags], {"tags": tags, "split": a.split, "B": a.B})
    md = judges.table(res)
    (out / "judges.md").write_text(f"# Judge leaderboard ({a.split})\n\n{md}\n", encoding="utf-8")
    print(md)


def cmd_consistency(a):
    from . import consistency
    if a.action == "make":
        d = P(a.dir)
        qs = {q["qk"]: q["text"] for q in read_json(d / "queries.json")["queries"]}
        for g in a.models or _models(d):
            n = consistency.make(d / f"bank_{g}.jsonl", d / "pack_all", qs, P(a.out) / f"check_{g}.jsonl", n=a.n, seed=a.seed)
            print(f"check_{g}.jsonl: {n} items")
    else:
        print(json.dumps(consistency.score([P(p) for p in a.results]), indent=1))


# ------------------------------------------------------------------------- devices

def _sessions(paths) -> list[P]:
    out = []
    for p in paths:
        p = P(p)
        out += sorted(x for x in p.iterdir() if x.is_dir()) if not list(p.glob("dev*.jsonl")) else [p]
    return out


def cmd_ingest(a):
    from . import ingest
    for s in _sessions(a.sessions):
        print(s.name, ingest.write(s))


def cmd_sanity(a):
    from . import sanity
    bad = 0
    for s in _sessions(a.sessions):
        r = sanity.check(s)
        bad += not r["ok"]
        print(json.dumps(r, indent=1))
    sys.exit(1 if bad else 0)


def _tables(paths) -> dict:
    from . import ingest
    ss = _sessions(paths)
    return {n: ingest.load(ss, n) for n in ingest.TABLES}


def cmd_cost_model(a):
    from . import cost_model
    t = _tables(a.sessions)
    pack_meta = read_json(P(a.pack) / "pack_meta.json")
    net = None
    if a.network_from:
        net = [read_json(P(s) / "session.json").get("session", P(s).name) if (P(s) / "session.json").exists()
               else P(s).name for s in a.network_from]
    ci, tb, kap = cost_model.calibrate(t, pack_meta["zones"], pack_meta.get("mean_crop_bytes") or 30_000,
                                       network_sessions=net)
    if a.links_from:
        src = P(a.links_from)
        ci, tb = cost_model.take_links(ci, tb, read_json(src / "cost_init.json"), read_json(src / "testbed.json"))
    out = P(a.out)
    write_json(out / "cost_init.json", ci)
    write_json(out / "testbed.json", tb)
    write_json(out / "kappa.json", kap)
    write_meta(out / "cost_init.json", "cost_model", [P(s) for s in a.sessions], {"network_from": net, "links_from": common.rel(P(a.links_from)) if a.links_from else None})
    print(json.dumps(kap, indent=1, default=float))


def cmd_schedules(a):
    from . import schedules as sch
    d = P(a.pack)
    world, eps = read_json(d / "world.json"), read_jsonl(d / "episodes.jsonl")
    per_crop, ci = None, None
    if a.cost_init:
        ci = read_json(a.cost_init)
        per_crop = sch.per_crop_from_cost_init(ci)
    if a.per_crop:                       # e.g. "8:1800,4:2200,2:4000" (model tag → ms per crop, measured)
        per_crop = {int(k): float(v) for k, v in (x.split(":") for x in a.per_crop.split(","))}
    if a.kind == "e1p3":
        if ci is None:
            sys.exit("e1p3 needs --cost-init (the calibrated E1/P1 cost model, also packed for the devices)")
        if ci != read_json(d / "cost_init.json"):
            sys.exit(f"--cost-init differs from {common.rel(d / 'cost_init.json')}: re-pack with it first, so that the "
                     "devices pick the same fastest device")
        print(json.dumps(sch.p3_plan(world, ci), indent=1, default=float))
    ints = lambda s: tuple(int(x) for x in s.split(",")) if s else ()
    measured = None
    if a.slots_from:
        from . import reports
        t = _tables(a.slots_from)
        p1 = reports.p1_clean(t["asks"], t["events"], t["infer"])
        p1 = p1[p1["condition"] == "base"]
        measured = sch.measured_slots(p1)
        print(f"spacing from {len(measured)} measured cells ({int(p1['clean'].sum())} clean asks)")
    gen = {
        "g0": lambda: sch.g0(a.date, world, eps, n_each=a.n_each, seed=a.seed, per_crop=per_crop, rep=a.rep),
        "e1p1": lambda: sch.e1_p1(a.date, world, eps, seed=a.seed, condition=a.condition, per_crop=per_crop,
                                  modes=tuple(a.modes.split(",")), remote_only=a.remote_only, parts=a.parts,
                                  measured=measured, slack=a.slack, gap_ms=a.gap_ms,
                                  cool_ms=0 if a.no_cool else 120_000),
        "e1p2": lambda: sch.e1_p2(a.date, world, eps, seed=a.seed, per_crop=per_crop),
        "e1p3": lambda: sch.e1_p3(a.date, world, eps, ci, seed=a.seed),
        "e1p4": lambda: sch.e1_p4(a.date, world, rep=a.rep),
        "e1local": lambda: sch.e1_local(a.date, world, eps, a.condition, t_ms=ints(a.t_ms), t_reps=a.t_reps,
                                        c_ns=ints(a.c_ns), c_reps=a.c_reps, text_per_asker=a.text_per_asker,
                                        text_gap_s=a.text_gap, seed=a.seed, per_crop=per_crop, rep=a.rep),
        "e6": lambda: sch.e6(a.date, world, eps, day=a.rep, seed=a.seed, lam=a.lam),
    }[a.kind]
    sessions = gen()
    if a.write_parts:                    # e1p1: the split is fixed by the seed; write only these parts
        keep = {f"-{i}" for i in ints(a.write_parts)}
        sessions = [s for s in sessions if any(s["session"].endswith(k) for k in keep)]
    for p in sch.write_all(sessions, P(a.out)):
        print(common.rel(p))


def cmd_validate_config(a):
    from . import reports
    t = _tables([a.session])
    s = read_json(P(a.session) / "session.json")
    cfg = reports.validation_config(t, s, read_json(a.base))
    write_json(a.out, cfg)
    print(f"{len(cfg['schedule'])} queries → {common.rel(a.out)}")


def cmd_report(a):
    from . import reports
    if a.exp == "e2":
        r = reports.e2(P(a.results), P(a.episodes) if a.episodes else None, P(a.kappa) if a.kappa else None)
    elif a.exp == "e3":
        r = reports.e3(P(a.results))
    elif a.exp == "scale":
        r = reports.scale(P(a.results), P(a.e2) if a.e2 else None, P(a.e3) if a.e3 else None)
        print(json.dumps({"same_sign_as_n4": r["same_sign_as_n4"],
                          "n4_check": r.get("n4_check", {}).get("pass")}, indent=1))
        return
    elif a.exp in ("e1", "e7"):
        t = _tables(a.sessions)
        r = getattr(reports, a.exp)(t, P(a.out))
    elif a.exp == "e6":
        t = _tables(a.sessions)
        sims = {p.name.removeprefix("validate_"): p for p in P(a.sim_root).iterdir() if p.is_dir()}
        r = reports.e6(t, sims, P(a.out))
    print(json.dumps({k: v for k, v in r.items() if k.startswith("H") or k in ("pass", "ranking_completion_time_agree", "ranking_timeout_rate_agree", "ranking_J_agree")},
                     indent=1, default=float))


def cmd_scale_check(a):
    from . import scale
    r = scale.check_n4(P(a.scale), P(a.e2) if a.e2 else None, P(a.e3) if a.e3 else None)
    for part, files in ((k, v) for k, v in r.items() if k != "pass"):
        for f in files:
            state = "identical" if f["identical"] else f"DIFFERS: {f['first_difference']}"
            extra = f" (λ not compared for {', '.join(f['lambda_ignored_for'])})" if f.get("lambda_ignored_for") else ""
            print(f"{part}/{f['file']}: {f['rows']} rows vs {f['ref_rows']} reference rows, {state}{extra}")
    print("N = 4 check:", "pass" if r["pass"] else "FAIL")
    sys.exit(0 if r["pass"] else 1)


def cmd_synthetic(a):
    from . import synthetic
    kw = {}
    if a.g0:          # small testbed with rendered crops, packed for gate G0
        kw = dict(n_frames=60, n_people=40, n_episodes={"train": 200, "dev": 60, "test": 120}, render=True)
    print(json.dumps(synthetic.generate(P(a.out), seed=a.seed, **kw), indent=1, default=float))


# ------------------------------------------------------------------------- parser

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m cave_analysis", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def ds(p):
        p.add_argument("--dataset", required=True, choices=["wildtrack", "multiviewx"])
        p.add_argument("--root", required=True, help="raw dataset directory")
        return p

    ds(sub.add_parser("check-calib", help="verify calibration / ground-grid conventions")).set_defaults(f=cmd_check_calib)
    p = ds(sub.add_parser("list-images", help="images.jsonl for cave-bank detect")); p.add_argument("--out", required=True); p.set_defaults(f=cmd_list_images)
    p = ds(sub.add_parser("zones", help="ground-zone partition")); p.add_argument("--out", required=True)
    p.add_argument("--ks", type=int, nargs="+", default=[6, 7, 8]); p.add_argument("--margin", type=float, default=1.0); p.set_defaults(f=cmd_zones)
    p = ds(sub.add_parser("candidates", help="candidates + crops")); p.add_argument("--zones", required=True)
    p.add_argument("--detections"); p.add_argument("--gt-boxes", action="store_true"); p.add_argument("--out-dir", required=True)
    p.add_argument("--min-conf", type=float, default=0.3); p.add_argument("--min-height", type=float, default=0.04); p.set_defaults(f=cmd_candidates)
    p = sub.add_parser("labels", help="identity attribute annotation")
    p.add_argument("action", choices=["template", "sheets", "packet", "agree", "adjudicate", "merge"]); p.add_argument("--candidates")
    p.add_argument("--dataset", help="packet / adjudicate: dataset name shown on the page")
    p.add_argument("--disagreements", help="adjudicate: disagreements.csv from agree")
    p.add_argument("--sheets", help="adjudicate: contact sheets (default: sheets/ next to the disagreements)")
    p.add_argument("--a"); p.add_argument("--b"); p.add_argument("--adjudicated"); p.add_argument("--out", required=True); p.set_defaults(f=cmd_labels)
    p = ds(sub.add_parser("episodes", help="queries, splits, priors")); p.add_argument("--zones", required=True)
    p.add_argument("--labels", required=True); p.add_argument("--out-dir", required=True)
    p.add_argument("--n-train", type=int, default=1400); p.add_argument("--n-dev", type=int, default=400); p.add_argument("--n-test", type=int, default=600)
    p.add_argument("--neg-ratio", type=float, default=0.25); p.add_argument("--block-frames", type=int, default=40)
    p.add_argument("--seed", type=int, default=0); p.set_defaults(f=cmd_episodes)
    p = sub.add_parser("embed", help="MobileCLIP embeddings (optional deps)"); p.add_argument("--dir", required=True); p.set_defaults(f=cmd_embed)
    p = sub.add_parser("relevance", help="ranking + probe scores + τ_P"); p.add_argument("--dir", required=True); p.set_defaults(f=cmd_relevance)
    p = sub.add_parser("world", help="camera → device and device → model"); p.add_argument("--zones", required=True)
    p.add_argument("--n-cams", type=int, required=True); p.add_argument("--family", choices=sorted(models.FAMILIES), default="qwen3-vl")
    p.add_argument("--mini-model", type=int, help="tag for the iPhone 13 mini (0 = no VLM); default: the family's")
    p.add_argument("--crop-bytes", type=float, default=30000); p.add_argument("--out", required=True); p.set_defaults(f=cmd_world)
    p = sub.add_parser("scale-worlds", help="scale-out: worlds with N = 5, 6, 7 devices (copies of measured devices)")
    p.add_argument("--world", required=True, help="the 4-device world (N = 4), e.g. data/wildtrack/world.json")
    p.add_argument("--copies", default="2,1,3", help="measured devices copied in turn (default 2,1,3: iPhone Air, iPad Air, iPhone 13 mini)")
    p.add_argument("--out-dir", required=True, help="writes world_n<N>.json"); p.set_defaults(f=cmd_scale_worlds)
    p = sub.add_parser("pack", help="device data packs + pack_all"); p.add_argument("--dir", required=True)
    p.add_argument("--out", default="data/device_pack"); p.add_argument("--cost-init")
    p.add_argument("--crops-root", help="folder the candidates' crop paths are relative to (default: --dir)")
    p.set_defaults(f=cmd_pack)
    p = sub.add_parser("timing-pack", help="E1 timing-only data (no labels needed), then run pack --crops-root")
    p.add_argument("--candidates", required=True, help="ground-truth-box candidates.jsonl (crops next to it)")
    p.add_argument("--zones", required=True); p.add_argument("--n-cams", type=int, required=True)
    p.add_argument("--family", choices=sorted(models.FAMILIES), default="qwen3-vl"); p.add_argument("--dataset", required=True)
    p.add_argument("--frames", type=int, default=40); p.add_argument("--per-frame", type=int, default=2)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--out-dir", required=True); p.set_defaults(f=cmd_timing_pack)
    p = sub.add_parser("admission", help="second-family admission on dev: P(yes) present, AUROC ≥ threshold")
    p.add_argument("--dir", required=True); p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--threshold", type=float, default=0.70); p.add_argument("--out", help="default <dir>/admission.json")
    p.set_defaults(f=cmd_admission)
    p = sub.add_parser("obs-model", help="observation model + α"); p.add_argument("--dir", required=True)
    p.add_argument("--out", default="obs_model.json"); p.add_argument("--m", type=int, default=4); p.add_argument("--k", type=int, default=2)
    p.add_argument("--eta", type=float, default=2.0); p.add_argument("--tau", type=int); p.add_argument("--alpha", type=float)
    p.add_argument("--flag-threshold", type=float, help="soft-observation ablation: P(yes) threshold"); p.set_defaults(f=cmd_obs_model)
    p = sub.add_parser("replay-bank", help="simulator outcomes"); p.add_argument("--dir", required=True); p.set_defaults(f=cmd_replay_bank)
    p = sub.add_parser("track-c", help="prereg-v2 Track C: obs model + replay bank per evidence quality q")
    p.add_argument("--dir", required=True); p.add_argument("--out", required=True, help="writes <out>/q<q>/")
    p.add_argument("--q", type=float, nargs="+", default=[0.5, 0.75, 0.9, 1.0])
    p.add_argument("--splits", nargs="*", default=[], help="replay bank splits (default: all)")
    p.add_argument("--m", type=int, default=4); p.add_argument("--k", type=int, default=2); p.add_argument("--eta", type=float, default=2.0)
    p.set_defaults(f=cmd_track_c)
    p = sub.add_parser("judges", help="prereg-v2 judge leaderboard (identity truth, top-4 crops)")
    p.add_argument("--dir", required=True); p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--split", default="test", choices=["train", "dev", "test"]); p.add_argument("--B", type=int, default=2000)
    p.add_argument("--out", required=True); p.set_defaults(f=cmd_judges)
    p = sub.add_parser("v2-report", help="prereg-v2 B1–B3 and q* from Track R / Track C Replay results")
    p.add_argument("--track-r", required=True, help="Track R results (queries.csv)")
    p.add_argument("--track-c", nargs="+", default=[], help="q=results_dir, e.g. 1=data/results/v2_trackC_q1")
    p.add_argument("--e3", help="Track C q = 1 concurrent results (B3)"); p.add_argument("--episodes", required=True)
    p.add_argument("--B", type=int, default=10_000); p.add_argument("--out", required=True); p.set_defaults(f=cmd_v2_report)
    p = sub.add_parser("consistency", help="cross-device answer consistency"); p.add_argument("action", choices=["make", "score"])
    p.add_argument("--dir"); p.add_argument("--out"); p.add_argument("--models", type=int, nargs="+", help="model tags (default: those in world.json)")
    p.add_argument("--n", type=int, default=500); p.add_argument("--seed", type=int, default=0); p.add_argument("--results", nargs="*", default=[])
    p.set_defaults(f=cmd_consistency)
    p = sub.add_parser("ingest", help="device logs → parquet"); p.add_argument("sessions", nargs="+"); p.set_defaults(f=cmd_ingest)
    p = sub.add_parser("sanity", help="post-session checks / exclusion rules"); p.add_argument("sessions", nargs="+"); p.set_defaults(f=cmd_sanity)
    p = sub.add_parser("cost-model", help="calibration → cost_init / testbed / kappa"); p.add_argument("sessions", nargs="+")
    p.add_argument("--pack", required=True); p.add_argument("--out", default="data/profiles")
    p.add_argument("--network-from", nargs="+", help="links and γ/κ only from these sessions (e.g. the unshaped ones)")
    p.add_argument("--links-from", help="take the links from this profile folder (e.g. FastVLM service with the Qwen network)")
    p.set_defaults(f=cmd_cost_model)
    p = sub.add_parser("schedules", help="session configs")
    p.add_argument("kind", choices=["g0", "e1p1", "e1p2", "e1p3", "e1p4", "e1local", "e6"])
    p.add_argument("--date", required=True, help="YYYYMMDD"); p.add_argument("--pack", required=True); p.add_argument("--out", default="data/sessions")
    p.add_argument("--cost-init"); p.add_argument("--per-crop", help="model:ms per crop used to space raw asks, e.g. 8:1800,4:2200,2:4000")
    p.add_argument("--condition", default="base"); p.add_argument("--rep", type=int, default=1)
    p.add_argument("--n-each", type=int, default=100, help="G0: round trips per mode in total")
    p.add_argument("--modes", default="T,S", help="e1p1: ask modes (shaped network conditions: S)")
    p.add_argument("--remote-only", action="store_true", help="e1p1: skip asker = owner pairs")
    p.add_argument("--parts", type=int, default=4, help="e1p1: number of sessions the trials are split into")
    p.add_argument("--slots-from", nargs="*", default=[], help="e1p1: ingested base P1 runs; each ask is spaced by "
                   "the median measured time of its (asker, owner, mode, n) cell instead of the per-crop estimate")
    p.add_argument("--slack", type=float, default=1.5, help="e1p1: spacing = slack x expected time + gap")
    p.add_argument("--gap-ms", type=float, default=2000.0); p.add_argument("--no-cool", action="store_true",
                                                                            help="e1p1: no 2-min break every 5 min")
    p.add_argument("--write-parts", default="", help="e1p1: write only these parts, e.g. 2,3,4")
    p.add_argument("--t-ms", default="", help="e1local: T crop counts, e.g. 1,2,4,8 (FastVLM)")
    p.add_argument("--t-reps", type=int, default=15); p.add_argument("--c-ns", default="1,2,4")
    p.add_argument("--c-reps", type=int, default=10); p.add_argument("--text-per-asker", type=int, default=5)
    p.add_argument("--text-gap", type=float, default=70.0, help="e1local: seconds between text queries")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--lam", type=float, default=0.2); p.set_defaults(f=cmd_schedules)
    p = sub.add_parser("validate-config", help="Replay config reproducing one real session"); p.add_argument("--session", required=True)
    p.add_argument("--base", required=True); p.add_argument("--out", required=True); p.set_defaults(f=cmd_validate_config)
    p = sub.add_parser("report", help="experiment reports"); p.add_argument("exp", choices=["e1", "e2", "e3", "e6", "e7", "scale"])
    p.add_argument("--results"); p.add_argument("--episodes"); p.add_argument("--kappa"); p.add_argument("--sessions", nargs="*", default=[])
    p.add_argument("--sim-root"); p.add_argument("--out")
    p.add_argument("--e2", help="scale: e2_main results, for the N = 4 check"); p.add_argument("--e3", help="scale: e3_concurrency results")
    p.set_defaults(f=cmd_report)
    p = sub.add_parser("scale-check", help="scale-out: N = 4 results reproduce the e2_main / e3_concurrency cells exactly")
    p.add_argument("--scale", required=True, help="e2_scale results (isolated/n4, concurrent/n4)")
    p.add_argument("--e2", help="e2_main results"); p.add_argument("--e3", help="e3_concurrency results")
    p.set_defaults(f=cmd_scale_check)
    p = sub.add_parser("synthetic", help="synthetic testbed for smoke tests"); p.add_argument("--out", default="data/synthetic")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--g0", action="store_true", help="small testbed with rendered crops for the G0 device pack")
    p.set_defaults(f=cmd_synthetic)

    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
