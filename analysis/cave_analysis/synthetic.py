"""Synthetic testbed for smoke tests (no dataset, no devices, no VLM).

Generates the same intermediate files the real pipeline produces after detection and VLM
inference — candidates, float16 embeddings, episodes, Evidence-Bank answers, text-baseline
outputs, device profiles — and then runs the real builders (relevance, observation model,
replay bank). The numbers mean nothing; the point is that every stage runs and that the
Swift simulator accepts the files. Used by ``make smoke`` and the test suite.
"""

from __future__ import annotations

import pathlib

import numpy as np

from . import obs_model as obsm
from . import replay_bank
from .bank import Bank
from .common import jsonable_world, write_json, write_jsonl, write_meta
from .prep import episodes as ep_mod
from .prep import relevance as rel_mod
from .prep.labels import ATTRIBUTES
from .prep.pack import default_assignment

ACC = {8: 0.93, 4: 0.86, 2: 0.72}          # P(yes | matching person)
FPR = {8: 0.02, 4: 0.05, 2: 0.10}          # P(yes | non-matching person), grows with partial matches


def generate(out: pathlib.Path, n_cams: int = 7, K: int = 6, n_frames: int = 240, n_people: int = 60,
             per_frame: int = 14, dim: int = 32, n_episodes: dict | None = None, seed: int = 0,
             render: bool = False) -> dict:
    """``render=True`` also draws a 224 × 448 JPEG for every candidate, so that the result can
    be packed for the devices (gate G0: functional round trips, memory test)."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    n_episodes = n_episodes or {"train": 900, "dev": 300, "test": 300}

    # world (camera → device, device → model) and camera coverage of zones
    asg = default_assignment(n_cams)
    world = jsonable_world(K, asg["owner"], asg["models"], crop_bytes=30_000)
    covers = {c: sorted(rng.choice(K, size=3, replace=False).tolist()) for c in range(n_cams)}
    for z in range(K):                                # every zone seen by ≥ 2 cameras
        while sum(z in v for v in covers.values()) < 2:
            covers[int(rng.integers(n_cams))].append(z)

    # identities and attribute embeddings
    vocab_vec = {(a, v): rng.normal(size=dim) for a, vals in ATTRIBUTES.items() for v in vals}
    attrs = {}
    for pid in range(n_people):
        attrs[pid] = {"upper": str(rng.choice(ATTRIBUTES["upper"][:8])), "lower": str(rng.choice(ATTRIBUTES["lower"][:6])),
                      "bag": str(rng.choice(["none", "none", "backpack", "handbag"])),
                      "hat": str(rng.choice(["no", "no", "no", "yes"]))}

    def person_vec(pid):
        v = sum(vocab_vec[(a, attrs[pid][a])] for a in ("upper", "lower", "bag", "hat"))
        return v / np.linalg.norm(v)

    # frames: people wander between zones
    frames = list(range(n_frames))
    zone_of = {pid: int(rng.integers(K)) for pid in range(n_people)}
    people, candidates, img = {}, [], []
    for f in frames:
        present = rng.choice(n_people, size=per_frame, replace=False)
        for pid in present:
            if rng.random() < 0.1:
                zone_of[pid] = int(rng.integers(K))
        people[f] = {int(p): zone_of[int(p)] for p in present}
        for c in range(n_cams):
            cand = 0
            for p in sorted(people[f]):
                z = people[f][p]
                if z in covers[c] and rng.random() < 0.85:
                    zz = z if rng.random() > 0.05 else int(rng.integers(K))
                    candidates.append({"frame": f, "camera": c, "cand": cand, "zone": zz, "pid": int(p),
                                       "bbox": [0.1, 0.2, 0.05, 0.2], "crop": f"crops/{f}_{c}_{cand}.jpg",
                                       "bytes": int(rng.normal(30_000, 3_000))})
                    img.append(person_vec(p) + rng.normal(scale=0.06, size=dim))
                    cand += 1
            if rng.random() < 0.3:                    # false detection
                candidates.append({"frame": f, "camera": c, "cand": cand, "zone": int(rng.integers(K)), "pid": -1,
                                   "bbox": [0.5, 0.2, 0.05, 0.2], "crop": f"crops/{f}_{c}_{cand}.jpg",
                                   "bytes": int(rng.normal(30_000, 3_000))})
                img.append(rng.normal(size=dim))
    img = np.array([v / np.linalg.norm(v) for v in img]).astype(np.float16)

    # episodes and queries (+ text embeddings)
    episodes, queries = ep_mod.generate(frames, people, attrs, K, "synthetic", n_episodes, block_frames=20, seed=seed)
    txt = {}
    for q, e in ((q, next(e for e in episodes if e["qk"] == q["qk"])) for q in queries):
        v = sum(vocab_vec[(a, val)] for a, val in e["attrs"].items())
        txt[q["qk"]] = (v / np.linalg.norm(v)).astype(np.float16)

    rel_rows = rel_mod.build(episodes, candidates, img, txt, K, list(range(n_cams)))

    # files the device-pack builder expects (cave_analysis pack)
    from .prep import embed as emb_mod
    emb_mod.save(img, out / "emb" / "img_emb.f16")
    emb_mod.save(np.stack([txt[q["qk"]] for q in queries]), out / "emb" / "txt_emb.f16")
    write_json(out / "emb" / "emb_meta.json", {"model": "synthetic", "dim": dim, "images": len(candidates),
                                               "texts": len(queries)})
    import csv
    with open(out / "identity_attrs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "upper", "lower", "bag", "hat"])
        w.writeheader()
        for pid, a in sorted(attrs.items()):
            w.writerow({"pid": pid, **a})
    if render:
        render_crops(out, candidates, attrs, seed)
    by_id = {e["id"]: e for e in episodes}
    tau, f1 = rel_mod.tau_probe(rel_rows, by_id, K)

    # Evidence Bank (answers of 2B / 4B / 8B for the top-4 candidates of every camera)
    cand_pid = {(c["frame"], c["camera"], c["cand"]): c["pid"] for c in candidates}
    bank_files, synth_files, desc_files = {}, {}, {}
    for g in (2, 4, 8):
        rows = []
        for r in rel_rows:
            e = by_id[r["episode"]]
            for rank, cid in enumerate(r["ranked"][:4]):
                pid = cand_pid[(e["frame"], r["camera"], cid)]
                match = sum(attrs.get(pid, {}).get(k) == v for k, v in e["attrs"].items()) if pid >= 0 else 0
                full = pid >= 0 and match == len(e["attrs"])
                p = ACC[g] if full else min(0.9, FPR[g] * (1 + 2 * match))
                pyes = float(np.clip(rng.normal(0.8 if full else 0.2, 0.15), 0.01, 0.99))
                ans = 1 if rng.random() < p else (2 if rng.random() < 0.03 else 0)
                crop = f"{e['frame']}_{r['camera']}_{cid}"
                rows.append({"key": f"{crop}|{e['qk']}|{g}|p1", "crop": crop, "frame": e["frame"], "cam": r["camera"],
                             "cand": cid, "zone": r["zones"][rank], "rank": rank, "qk": e["qk"], "model": g,
                             "prompt": "p1", "answer": ans, "raw": ["no", "yes", "unsure"][ans], "pyes": pyes})
        bank_files[g] = out / f"bank_{g}.jsonl"
        write_jsonl(bank_files[g], {r["key"]: r for r in rows}.values())
        synth_files[g] = out / f"synth_{g}.jsonl"
        write_jsonl(synth_files[g], [{"episode": e["id"], "model": g,
                                      "answer": e["zone"] if rng.random() < 0.45 + 0.05 * g else int(rng.integers(K + 2))}
                                     for e in episodes if e["split"] == "test"])
        desc_files[g] = out / f"descriptions_{g}.jsonl"
        write_jsonl(desc_files[g], [{"crop": "x", "text": "a person in a red jacket carrying a backpack"}])

    bank = Bank(bank_files)
    model, diag = obsm.build(episodes, rel_rows, bank, world, K, tau, source="synthetic")
    rb = replay_bank.build(episodes, rel_rows, bank, synth_files, desc_files)

    testbed, cost_init = synthetic_testbed(world)
    files = {
        "world.json": world, "obs_model.json": model, "testbed.json": testbed, "cost_init.json": cost_init,
        "zones.json": {"K": K, "dataset": "synthetic", "zones": [{"id": z, "xmin": z, "xmax": z + 1, "ymin": 0, "ymax": 1} for z in range(K)],
                       "coverage": {str(z): [c for c in covers if z in covers[c]] for z in range(K)}},
    }
    for name, obj in files.items():
        write_json(out / name, obj)
    write_jsonl(out / "episodes.jsonl", episodes)
    write_json(out / "queries.json", {"queries": queries})
    write_jsonl(out / "relevance.jsonl", rel_rows)
    write_jsonl(out / "candidates.jsonl", candidates)
    write_jsonl(out / "replay_bank.jsonl", rb)
    write_json(out / "obs_model.diag.json", diag)
    write_meta(out / "obs_model.json", "cave_analysis.synthetic", [out / "episodes.jsonl"], {"seed": seed, "tau": tau})
    return {"episodes": len(episodes), "candidates": len(candidates), "tau": tau, "tau_f1": f1,
            "alpha": model["alpha"], "splits": ep_mod.split_summary(episodes)}


COLORS = {"black": (25, 25, 28), "white": (235, 235, 230), "gray": (128, 128, 128), "red": (190, 30, 35),
          "blue": (35, 70, 180), "green": (40, 140, 60), "yellow": (230, 200, 40), "brown": (110, 70, 40),
          "pink": (230, 140, 170), "purple": (110, 50, 140), "orange": (235, 120, 30), "beige": (220, 200, 160)}


def render_crops(out: pathlib.Path, candidates: list[dict], attrs: dict, seed: int = 0) -> None:
    """Draws a stylised pedestrian per candidate: upper / lower clothing colours, bag, hat, on a
    textured background, letterboxed like the real crops (224 × 448, JPEG quality 85). The
    content only needs to be a plausible image of the right size: G0 tests function, memory and
    timing, not accuracy."""
    from PIL import Image, ImageDraw, ImageFilter

    rng = np.random.default_rng(seed)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    for c in candidates:
        bg = rng.integers(60, 200, size=3)
        arr = np.clip(rng.normal(bg, 25, size=(448, 224, 3)), 0, 255).astype(np.uint8)
        im = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(1.2))
        d = ImageDraw.Draw(im)
        a = attrs.get(c["pid"], {"upper": "gray", "lower": "black", "bag": "none", "hat": "no"})
        jitter = int(rng.integers(-12, 13))
        cx = 112 + jitter
        d.ellipse([cx - 22, 40, cx + 22, 92], fill=(205, 170, 140))                       # head
        if a.get("hat") == "yes":
            d.rectangle([cx - 26, 28, cx + 26, 52], fill=COLORS["black"])
        d.rectangle([cx - 45, 96, cx + 45, 250], fill=COLORS.get(a.get("upper"), (128, 128, 128)))   # torso
        d.rectangle([cx - 40, 250, cx - 4, 410], fill=COLORS.get(a.get("lower"), (30, 30, 30)))     # legs
        d.rectangle([cx + 4, 250, cx + 40, 410], fill=COLORS.get(a.get("lower"), (30, 30, 30)))
        if a.get("bag") == "backpack":
            d.rectangle([cx + 40, 110, cx + 70, 220], fill=(70, 60, 50))
        elif a.get("bag") == "handbag":
            d.rectangle([cx + 48, 230, cx + 78, 270], fill=(150, 90, 50))
        im.save(out / c["crop"], "JPEG", quality=85)
        c["bytes"] = (out / c["crop"]).stat().st_size
    write_jsonl(out / "candidates.jsonl", candidates)


def synthetic_testbed(world: dict) -> tuple[dict, dict]:
    """Device profiles loosely shaped like the testbed: Mac fast and cool, phones heat up."""
    per_crop = {0: 380.0, 1: 760.0, 2: 620.0, 3: 1500.0}
    heat = {0: [], 1: [120.0, 300.0, 600.0], 2: [60.0, 150.0, 400.0], 3: [40.0, 100.0, 250.0]}
    devs, cdevs = [], []
    models = {d["id"]: d["model"] for d in world["devices"]}
    for d, g in models.items():
        c = per_crop[d]
        svc = {"judge": [{"a": 25.0, "c": c * f, "sd": 0.08 * c * f} for f in (1.0, 1.12, 1.35, 1.7)],
               "describe": [{"a": 25.0, "c": 5 * c * f, "sd": 0.3 * c * f} for f in (1.0, 1.12, 1.35, 1.7)],
               "synth": [{"a": 8 * c * f, "c": 0.0, "sd": c * f} for f in (1.0, 1.12, 1.35, 1.7)]} if g else {}
        devs.append({"id": d, "name": f"dev{d}", "model": g, "service": svc,
                     "thermal": {"cool_per_s": 0.004, "thresholds": heat[d]}, "probe_ms": 4.0})
        cdevs.append({"id": d, "name": f"dev{d}", "model": g,
                      "service": {k: v[:1] for k, v in svc.items()}, "probe_ms": 4.0})
    testbed = {"devices": devs, "links": [],
               "default_link": {"from": 0, "to": 0, "rtt_ms": [5.0, 6.5, 8.0, 9.0, 14.0],
                                "bytes_per_ms": [1800.0, 2500.0, 3200.0]}}
    cost_init = {"devices": cdevs, "default_rtt_ms": 8.0, "default_bytes_per_ms": 2500.0,
                 "thermal_slowdown": [1.0, 1.12, 1.35, 1.7], "byte_gamma": 0.03, "token_gamma": 4.0}
    return testbed, cost_init
