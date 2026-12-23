# Data formats

All files are UTF-8 JSON or JSONL unless stated otherwise. Times are milliseconds, utilities
are in the units of the utility matrix, λ is utility per second. The Swift decoder of every
format is named in brackets.

## Layout of the released data

The Hugging Face dataset mirrors the repository's `data/` folder, so `scripts/fetch_data.sh` (or
`hf download … --local-dir data`) puts every file where the code expects it.

```text
data/
├── wildtrack/                 episodes, queries, zones, world, candidates, relevance, decide_beliefs.json
│   ├── labels/                identity_attrs{,_A,_B}.csv, agreement.json, disagreements{,_adjudicated}.csv
│   ├── bank_<tag>.jsonl       Evidence Banks (tags 2, 4, 8, 216, 230, 105, 115, 170)
│   ├── descriptions_<g>.jsonl, synth_<g>.jsonl   text baseline (Qwen3-VL 2, 4, 8)
│   ├── obs_model.json, replay_bank.jsonl         Track R
│   ├── track_c/q<q>/          Track C observation model and replay bank per q
│   ├── track_c_m2/, sens/     sensitivity inputs (m = 2)
│   ├── scale/                 world_n5/6/7.json
│   ├── x3_attr/q<q>/, x4_rates/t<TPR>_f<FPR>/   inputs of the exploratory analyses X3 and X4
│   ├── checksums/             wildtrack_raw.sha256 (3 214 dataset files), crops.sha256 (41 499 crops)
│   └── logs/                  Evidence Bank generation logs
├── profiles/                  cost_init.json, testbed.json, kappa.json, sens/ (device 3 what-if)
├── profiles_fastvlm/          FastVLM cost model
├── runs/<session>/            device logs dev<d>.jsonl, session.json, controller.json, tables/*.parquet
├── results/                   summaries: v2_report, v2_judges*, v2_sensitivity, v2_sens_mini, v2_decomposition,
│                              v2_x1, x_report, e1, e6, e6_queue, e7, e7_decide, validate*, v2_logs, x_logs,
│                              <run>/report/
├── archives/replay_results/   <run>.tar.zst: full Replay output of the 104 runs (unpack into data/results/)
├── LICENSES/, LICENSE_MAP.csv per-file licences
├── SHA256SUMS                 every file above
└── croissant.json             Croissant metadata
```

Not released, rebuilt locally: `wildtrack/crops/` (`scripts/rebuild_crops.py`), `wildtrack/emb/`
(`cave_analysis embed`), `wildtrack/pack_all/` and `device_pack/` (`cave_analysis pack`), `models/`
(`scripts/download_models.sh` and the conversion scripts).

## Conventions shared by Swift and Python

| Item | Rule | Swift | Python |
|---|---|---|---|
| Hypotheses | `y ∈ {0..K−1}` zones, `y = K` target absent | `OutcomeSpace` | `common` |
| Outcomes | `0` none flagged, `z+1` only zone z, `K+1` several | `OutcomeSpace.summarize` | `common.outcome` |
| Flag rule (T, S) | candidate answered *yes* and its zone ≥ 0 (soft ablation: P(yes) ≥ threshold) | `ReplayBank.flagged` | `bank.flagged` |
| Flag rule (P) | zone's quantised max relevance ≥ τ_P | `summarizeProbe` | `bank.probe_outcome` |
| Quantisation | `q = round_half_up((float32(cos)+1)/2·255)` clipped to 0..255 | `ScoreQuantizer` | `common.quantize` |
| Relevance | Σ float64(img_f16)·float64(txt_f16) | `PackStore.relevance` | `common.relevance` |
| Ranking | key = ⌊rel·10⁶ + 0.5⌋ descending, then candidate id ascending | `PackStore.ranked` | `common.rank_order` |
| Observation key | `"g-i-r-n"`: judging model, camera, mode (0 P, 1 T, 2 S), n | `ObsKey.string` | `obs_model` |
| T1 utility | dispatch hit +1, wrong zone −0.3, false dispatch −0.3, escalate +0.3/−0.2, miss −1, correct reject 0 | `UtilityMatrix.t1` | `common.t1_utility` |

`analysis/tests/test_core.py` asserts these rules on the Python side, and the Swift tests do the same on the Swift side.

## Dataset preparation

**`zones.json`**: `{"K", "zones": [{"id","xmin","xmax","ymin","ymax"}], "coverage": {zone: [cameras]}, "entropy", "occupancy", "dataset", "units"}`. Frozen once written.

**`detections.jsonl`** (`cave-bank detect`): `{"id","frame","camera","width","height","ms","boxes": [[x,y,w,h,conf]]}`, normalised, top-left origin.

**`candidates.jsonl`**: `{"frame","camera","cand","zone","bbox":[x,y,w,h],"conf","pid","ground":[x,y]|null,"crop","bytes"}`. `pid` is the matched ground-truth identity (−1 if unmatched) and never reaches the devices.

**`labels/identity_attrs.csv`**: `pid, upper, lower, bag, hat` (final), plus `<attr>_a`, `<attr>_b` (two annotators). The vocabulary is defined in `prep/labels.py`, and uncertain values are `unknown`.

**`episodes.jsonl`** [`Episode`]: `{"id","dataset","frame","target","zone","qk","text","attrs","distractors","split","cluster","prior":[K+1]}`. `target = −1` and `zone = K` for negative queries. `cluster = "<pid>-<time block>"`.

**`queries.json`**: `{"queries": [{"qk","text"}]}`. In packs each query also carries `emb` (float16 values).

**`emb/img_emb.f16`, `emb/txt_emb.f16`**: little-endian float16 matrices, rows in `candidates.jsonl` / `qk` order; `emb_meta.json` gives `dim`.

**`relevance.jsonl`**: per (episode, camera): `{"episode","camera","ranked":[cand…≤8],"zones":[…],"bytes":[…],"rel":[…],"probe":[K],"counts":[K]}`.

**`world.json`** [`World`]: `{"zones": K, "cameras": [{"camera","device"}], "devices": [{"id","model"}], "m": 4, "k": 2, "crop_bytes", "text_bytes"}`. `model` is the parameter scale (2/4/8), and 0 means the device cannot run a VLM. Scale-out worlds (`scale-worlds`) add copies of measured devices, `{"id": 4, "model": 4, "copy_of": 2}`; Replay gives a copy its original's profiles, links and calibration, and `World` itself ignores the field.

## Device data pack [`PackStore`]

```text
pack/  pack_meta.json  candidates.jsonl  img_emb.f16  queries.json  zones.json  world.json
       episodes.jsonl  obs_model.json  cost_init.json  crops/  frames/ (optional)  decide_beliefs.json (optional)
```

`pack_meta.json`: `{"dataset","dim","count","cameras","zones","crop_w","crop_h","embedding_model","mean_crop_bytes"}`.
In the pack's `candidates.jsonl`, `idx` is the row in `img_emb.f16`, and identities have been removed.
`Documents/device.json` on each device: `{"device_id","model_dir","model_tag","pack_dir","autostart"}`.

## Evidence Bank (`cave-bank`)

**`bank_<g>.jsonl`**: `{"key": "<frame>_<cam>_<cand>|<qk>|<g>|<prompt>", "crop","frame","cam","cand","zone","rank","rel","qk","model","model_sha","prompt","answer" (0 no, 1 yes, 2 unsure),"raw","pyes","tok_in","tok_out","prefill_ms","decode_ms","ms"}`.

**`descriptions_<g>.jsonl`**: `{"crop","frame","cam","cand","zone","model","prompt","text","tok_out","ms"}`.

**`synth_<g>.jsonl`**: `{"episode","model","prompt","reports","raw","answer" (zone, K none, K+1 unparseable),"tok_in","ms"}`.

**`check_<g>.jsonl`** (input of the app's consistency check): `{"key","query","answer","jpeg_b64"}`. Results are `{"key","device","answer_ref","answer","raw","pyes","ms"}`.

## Models for the policies

**`obs_model.json`** [`ObsModel.load`]: `{"zones": K, "alpha", "table": {"g-i-r-n": [[P(o|y)] (K+1)×(K+2)]}, "meta": {"tau_p_q","m","k","flag_threshold","source"}}`.

**`cost_init.json`** [`CostInit`]: `{"devices": [{"id","name","model","service": {"judge"|"describe"|"synth": [{"a","c","sd"} per thermal level]},"probe_ms"}], "links": [{"from","to","rtt_ms","bytes_per_ms"}], "default_rtt_ms", "default_bytes_per_ms", "thermal_slowdown": [4], "byte_gamma", "token_gamma", "rls_forget"}`.

**`testbed.json`** [`Testbed`]: like `cost_init.json`, but service levels may carry `"samples": {"<n>": [ms…]}`, each device has `"thermal": {"cool_per_s","thresholds":[busy-seconds]}`, and each link has `"rtt_ms": [samples]` and `"bytes_per_ms": [samples]`. The optional `"network"` field holds `{"extra_rtt_ms","bw_cap_bytes_per_ms","loss","rto_ms"}`.

**`replay_bank.jsonl`** [`ReplayEpisode`]: `{"episode", "cams": [{"camera","probe":[K],"counts":[K],"judge":{"<g>": [[zone, answer(, pyes)]…]},"crop_bytes":[…]}], "synth": {"<g>": answer}, "desc_bytes"}`.

## Wire protocol (CaveCore/Messages.swift)

Each frame is a 4-byte big-endian length (covering type and payload), a 1-byte type, then the payload.

| Type | Payload |
|---|---|
| 0 hello | device id, role, model id, camera list, build string |
| 1/3/5/7 P/T/S/C request | reqID u32, queryKey u32, camera u8, frame u32, n u8 (14 B) |
| reply header (2/4/6/8) | reqID u32, responder processing time µs u32, piggybacked state (10 B) |
| 2 P reply | header, K, K × max score u8, K × count u8 |
| 4 T reply | header, service time µs u32, count, count × (cand u16, zone i8, answer u8) |
| 6 S reply | header, count, count × (cand u16, zone i8, JPEG length u32, JPEG) |
| 8 C reply | header, service time µs u32, count, count × (cand u16, zone i8, text) |
| 9 control | JSON `ControlMessage` (configure / start / stop / collect / status) |
| 10 log | session, file, chunk index, last flag, bytes |
| 11/12 ping/pong | nonce (pong also carries the state) |

The **piggybacked state** is 10 bytes: queue work ms u16, thermal u8, per-crop ms u16, sender clock u32 (used only for ordering), and model id u8. Receivers time-stamp state with their own clock (receive time − RTT/2), so the devices need no clock synchronisation.

## Sessions and logs

**Session config** [`SessionConfig`]: `{"session","experiment","condition","policy": PolicySpec,"tmax_s","seed","info": "piggyback"|"none","world","obs_model","cost_init","episodes","schedules": {"<device>": [ScheduleEntry]},"notes"}`.
A `ScheduleEntry` has `{"kind": query|ask|bg_load|burn|memtest|ping_peers, "at_ms", "episode", "camera", "mode", "n", "utilization", "duration_ms", "count"}`.

**PolicySpec**: `{"name","kind": caved|always_think|always_show|probe_topk|local_only|threshold|fastest|text|reference, "cost": state|state_frozen|static|homog|bytes|tokens|oracle, "caved": {"lambda","mu","delta","max_group","max_asks","candidate_limit","lookahead","lookahead_l","entropy_floor","softmax","soft_eps","soft_temp","lambda_ext","modes"}, "theta","top_cams","homog_device","ref_budget","ref_l"}`.

**Device log** `dev<d>.jsonl`: one event per line, each with `t` (monotonic ms), `type`, `sess` and `dev`. The main types are:

| type | fields |
|---|---|
| session_start | git, mlx_swift_lm, prompt, model, model_sha, os, hw, experiment, condition, policy, lambda, tmax, seed, info_cond, cameras, thermal, wall |
| schedule_start / schedule_done / session_stop | t0 |
| query_start / commit | q, episode, y, policy / action, action_name, utility, rounds, elapsed, belief, timeouts, by |
| round | q, r, asks |
| ask_sent / ask_recv / ask_local / raw_ask | q, req, ask (`T3@1n4`), owner, bytes_out / bytes_in, rtt, proc_ms, service_ms, state [queue, thermal, perCrop, model], outcome, judgments, timeout, late, elapsed |
| infer | tag, n, kind, service_ms, wait_ms, pred_ms, thermal, dur |
| judgment | cand, zone, raw, answer, pyes, tok_in, tok_out, prefill_ms, decode_ms |
| serve | kind, from, req, qk, cam, frame, n, proc_ms, service_ms, wait_ms, queue_at_arrival_ms, bytes |
| decide | tag (policy), q, round, dur |
| sample | thermal, mem_avail |
| ping / late_reply / bg_job / memtest / error | … |

`cave_analysis ingest` turns these logs into the parquet tables `meta, queries, asks, infer, judgments, serve, samples, pings, decide, events`.

## Replay outputs

`queries.csv` has one row per query × λ. Its columns are the labels `mode, policy, lambda, mu, tmax_s, seed, info, staleness_ms, asker_set, rate_per_s, warmup` followed by `query, asker, episode, cluster, split, truth, action, action_name, utility, correct, start_ms, elapsed_ms, bytes, rounds, n_P, n_T, n_S, n_C, n_Y, timeouts, committed_by, net`, where `net = utility − λ·elapsed/1000 − μ·bytes`.
`asks.csv` adds `pred_ms`, the policy's own cost-model prediction at send time, used to measure κ.
`devices.csv` gives per-device utilisation. `run_meta.json` records the commit, the config hash, the input hashes, and paths relative to the repository.
A suite config (`configs/e2_scale.json`: `{"name", "worlds": {"<N>": world.json}, "parts": [experiment configs]}`) writes one such folder per part and world, `<out>/<part>/n<N>/`; its `config.json` is the part with that world, and `run_meta.json` adds `suite`, `suite_part` and `n_devices`.

`decide_beliefs.json` (`cave-replay decide-beliefs`, E7): `{"source", "zones", "samples": [{"episode", "asker", "round", "remaining_ms", "b", "q"}]}`, the tempered and untempered posteriors of one decide() call each. `bench-decide` and the app's "E7 decide() benchmark" write `{"machine", "os", "build", "settings", "beliefs", "rows": [{"cameras", "policy", "calls", "median_ms", "p95_ms", "mean_ms", "max_ms", "asks_per_call", "commit_share", "base_mb", "peak_mb", "peak_over_base_mb"}]}`.
