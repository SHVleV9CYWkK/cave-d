# Pre-registration v2: test-split runs

What was run under `prereg-v2` (prereg.md, Version 2, §4–§10), in order. Code: commit `46297f3`
(tag `prereg-v2`; analysis code of `88d60a7`). `make build` at that commit reported the release
binaries up to date (no Swift change since the dev checks). cave-bank: the Release build of
`b52bdf6` used for every earlier bank. Logs: `logs/` in the data release (paths below starting with
`data/results/v2_logs/` refer to that folder).

Commit hashes and tags in this file refer to the development repository. The public repository is one
clean snapshot of its last commit (`36d9922`, 2026-12-19), so those hashes cannot be checked out there.
prereg.md is shipped byte for byte as it was at tag `prereg-v2` (see README.md in this folder).

## 1 Inputs (2026-12-16, assembly)

| Step | Command | Outcome | Time |
|---|---|---|---|
| Track R replay bank | `$CA replay-bank --dir data/wildtrack` | 2 400 episodes (all splits) | 2 s |
| Track C | `$CA track-c --dir data/wildtrack --out data/wildtrack/track_c --q 0 0.5 0.75 0.9 1` | q = 0 reproduces obs_model.json (alpha and every table entry; only `meta.source` differs) and its replay bank is byte-identical to Track R's; α 0.30 / 0.45 / 0.45 / 0.30 for q 0.5 / 0.75 / 0.9 / 1 (dev frontier: 0.30 / 0.45 / – / 0.30) | 8 s |
| Scale worlds | `$CA scale-worlds --world data/wildtrack/world.json --out-dir data/wildtrack/scale` | N = 5 camera 5 → copy of 2, N = 6 camera 3 → copy of 1, N = 7 camera 1 → copy of 3 (registered rule) | <1 s |
| Inspect | `cave-replay inspect` on all nine configs | all `checks ok`; 600 test episodes each | |

SHA-256 of the inputs (first 12 hex digits):

| File | SHA-256 |
|---|---|
| data/wildtrack/episodes.jsonl | 684e19ac92e7 |
| data/wildtrack/world.json | 50e14587a9af |
| data/profiles/cost_init.json / testbed.json | acfb236294e5 / 2e7c73c78887 |
| data/wildtrack/obs_model.json (Track R) | 4b495e9ae372 |
| data/wildtrack/replay_bank.jsonl (Track R; = track_c/q0) | 82a69c746f84 |
| track_c/q0.5 obs_model / replay_bank | 6b481a76ec49 / 4ac7e943dbec |
| track_c/q0.75 obs_model / replay_bank | 97cc68a11539 / b0754d68c098 |
| track_c/q0.9 obs_model / replay_bank | 924c5b7d1113 / 66d4a8f88948 |
| track_c/q1 obs_model / replay_bank | 7201c998e822 / 779e82592551 |
| scale/world_n5 / n6 / n7 | bb2dacf97c06 / 146d5ccf399f / 39c4fdc9fe43 |
| data/wildtrack/decide_beliefs.json | 02e3f5c5620e |

Banks read by track-c (meta.json): bank_2 a48a0766e3aa, bank_4 6172557696a5, bank_8 693f33de175c.

## 2 Checks before the full runs

- `cave-replay check-scale --config configs/e2_scale.json --ref configs/e2_main.json --ref configs/e3_concurrency.json --max-episodes 50`:
  isolated and concurrent N = 4 reproduce the reference cells exactly (21 000 / 391 743 query rows).
- `check-scale --config configs/v2_scale_trackC.json --ref configs/v2_trackC_q1.json --ref configs/v2_e3_trackC.json --max-episodes 50`:
  isolated part reproduces v2_trackC_q1 exactly (19 000 rows); the concurrent part cannot be compared
  with v2_e3_trackC because that config has λ 0.05 only and the scale part λ 0.2 (registered scale λ).
  Extra check, nothing changed in any config: a scratch copy of v2_e3_trackC with λ [0.2] as reference,
  `--part concurrent`: reproduced exactly (391 743 rows).

## 3 E7 decision overhead, Mac (appendix)

`cave-replay decide-beliefs --config configs/e2_main.json --out data/wildtrack/decide_beliefs.json`
(1 000 beliefs, random test episodes), then `cave-replay bench-decide --config configs/e2_main.json
--beliefs data/wildtrack/decide_beliefs.json --out data/results/e7_decide/mac.json`, run while only
the LFM2.5-VL-1.6B test bank (GPU) was running and no Replay job.

| C | caved median / p95 (ms) | caved_restricted median / p95 (ms) | peak memory |
|---|---|---|---|
| 7 | 0.399 / 0.432 | 0.399 / 0.424 | 4.5–4.7 MB |
| 16 | 0.464 / 0.480 | 0.466 / 0.492 | 4.9 MB |
| 32 | 0.595 / 0.633 | 0.588 / 0.610 | 5.2 MB |
| 64 | 0.860 / 0.898 | 0.849 / 0.882 | 5.6 MB |
| 128 | 1.391 / 1.544 | 1.368 / 1.441 | 6.4 MB |

The same benchmark on device 3 (iPhone 13 mini, app button) is in `results/e7_decide/` of the data release.

## 4 Replay runs

Started 2026-12-16 21:32 (`data/results/v2_logs/run_chain.sh`, `cave-replay run --threads 9`,
out `data/results/<config name>`), in this order: v2_trackC_q1, v2_e3_trackC, v2_trackR,
v2_trackC_q0.5, q0.75, q0.9, v2_e3_trackR, e2_scale, v2_scale_trackC. In parallel the test banks
of §5 run on the GPU; Replay slowed the bank by about 18 % (1.71 → 1.41 judgments per s), so both
were run together. All nine finished without error; the chain ended 2026-12-17 03:04 (logs
data/results/v2_logs/run_*.log). `run_meta.json` records git `prereg-v2-1-gacc9638` for every run: the
description is read when a run writes its files, after the records-only commit acc9638 (no code change
since the tag).

| Run | config SHA-256 | query rows | wall s |
|---|---|---|---|
| v2_trackC_q1 | 086b71f3cc7e | 7 296 000 | 6 246 |
| v2_e3_trackC | 32cba98a8a16 | 5 354 424 | 689 |
| v2_trackR | 06d8d7b3497b | 8 064 000 | 5 427 |
| v2_trackC_q0.5 | 0d710be16d6a | 1 824 000 | 1 474 |
| v2_trackC_q0.75 | 67a361d1885f | 1 824 000 | 1 603 |
| v2_trackC_q0.9 | 39aa5f1a268c | 1 824 000 | 1 593 |
| v2_e3_trackR | 46ab99df5a7c | 10 708 848 | 619 |
| e2_scale (8 cells: isolated / concurrent × N 4–7) | bd015e0aec05 | 252 000–441 000 / 391 743–679 698 | 1 062 in all |
| v2_scale_trackC (8 cells) | c31291813772 | 228 000–399 000 / 391 743–679 698 | 1 189 in all |

## 5 Test-split Evidence Banks (leaderboard, §7)

`STEPS=bank SPLIT=test caffeinate -dims scripts/run_bank.sh data/wildtrack 216 230 115 105`,
started 2026-12-16 21:26, one model after another, Mac on AC power with the lid open.
Ran alongside the Replay and sensitivity runs (about 18 % slower than alone). Log
`data/results/v2_logs/bank_chain.log`; exit 0 on 2026-12-17 10:25. Every bank holds 600 test episodes,
7 cameras; 10 688 judgments were already present from the dev/train banks; 26 213 lines afterwards.

| tag | model | start | end | wall | bank SHA-256 (12) |
|---|---|---|---|---|---|
| 216 | LFM2.5-VL-1.6B | 12-16 21:26 | 12-17 00:14 | 2 h 47 | 7775e793a09d |
| 230 | LFM2.5-VL-3B | 12-17 00:14 | 04:41 | 4 h 27 | 8d5ab47ae0a6 |
| 115 | FastVLM-1.5B | 04:41 | 08:03 | 3 h 22 | bb8c4ff533b6 |
| 105 | FastVLM-0.5B | 08:03 | 10:25 | 2 h 22 | e26b27202817 |

The log shows one "AGX: exceeded compiled variants footprint limit" warning per model (Metal shader
cache); no judgment is missing (column "missing" below).

Leaderboard: `cave_analysis judges --dir data/wildtrack --tags 2 4 8 216 230 105 115 --split test
--out data/results/v2_judges` (B = 2 000, git 1bd8547, 72 s). Output `data/results/v2_judges/judges.md`;
inputs hashed in `judges.json.meta.json` (banks 2/4/8 as in §1). Tags: 2/4/8 = Qwen3-VL-2B/4B/8B.

| model | subset | judgments | missing | AUROC [CI] | TPR / FPR plain | FPR at TPR ≥ 0.8 [CI] | × reference | unsure | median ms |
|---|---|---|---|---|---|---|---|---|---|
| 2 | unique_or_absent | 8108 | 0 | 0.746 [0.698, 0.794] | 0.817 / 0.577 | 0.536 [0.366, 0.677] | 26.8 | 0.0000 | 355 |
| 2 | all | 16345 | 0 | 0.711 [0.683, 0.737] | 0.860 / 0.671 | 0.559 [0.466, 0.634] | 28.0 | 0.0000 | 355 |
| 4 | unique_or_absent | 8108 | 0 | 0.737 [0.686, 0.790] | 0.667 / 0.283 | 0.498 [0.374, 0.640] | 24.9 | 0.0039 | 652 |
| 4 | all | 16345 | 0 | 0.727 [0.701, 0.751] | 0.747 / 0.408 | 0.477 [0.426, 0.525] | 23.8 | 0.0032 | 652 |
| 8 | unique_or_absent | 8108 | 0 | 0.723 [0.674, 0.771] | 0.656 / 0.297 | 0.535 [0.389, 0.715] | 26.7 | 0.0019 | 1130 |
| 8 | all | 16345 | 0 | 0.720 [0.694, 0.745] | 0.749 / 0.434 | 0.506 [0.457, 0.554] | 25.3 | 0.0023 | 1129 |
| 216 | unique_or_absent | 8108 | 0 | 0.666 [0.622, 0.711] | 0.494 / 0.306 | 0.557 [0.480, 0.624] | 27.8 | 0.0000 | 643 |
| 216 | all | 16345 | 0 | 0.656 [0.631, 0.680] | 0.622 / 0.438 | 0.597 [0.564, 0.645] | 29.8 | 0.0001 | 641 |
| 230 | unique_or_absent | 8108 | 0 | 0.744 [0.699, 0.787] | 0.717 / 0.391 | 0.527 [0.399, 0.656] | 26.3 | 0.0000 | 1033 |
| 230 | all | 16345 | 0 | 0.731 [0.708, 0.754] | 0.798 / 0.509 | 0.515 [0.451, 0.544] | 25.7 | 0.0000 | 1033 |
| 105 | unique_or_absent | 8108 | 0 | 0.612 [0.570, 0.654] | 0.056 / 0.075 | 0.625 [0.554, 0.679] | 31.2 | 0.0000 | 550 |
| 105 | all | 16345 | 0 | 0.605 [0.578, 0.630] | 0.257 / 0.146 | 0.681 [0.641, 0.722] | 34.0 | 0.0000 | 548 |
| 115 | unique_or_absent | 8108 | 0 | 0.668 [0.622, 0.709] | 0.628 / 0.347 | 0.572 [0.463, 0.745] | 28.6 | 0.0261 | 781 |
| 115 | all | 16345 | 0 | 0.626 [0.600, 0.650] | 0.612 / 0.438 | 0.663 [0.620, 0.714] | 33.2 | 0.0347 | 780 |

Reading (descriptive): on unique-or-absent episodes no judge comes near the FPR 0.02 reference line;
at TPR ≥ 0.8 the best FPR is 0.498 (Qwen3-VL-4B), 25× the line. AUROC CIs of Qwen3-VL-2B/4B/8B and
LFM2.5-VL-3B overlap (0.72–0.75); LFM2.5-VL-1.6B and both FastVLMs are lower. FastVLM-0.5B almost
always answers "no" (plain TPR 0.056). The §7 synthetic-judge line recomputed on test is in §9.

FastVLM-7B (tag 170, optional per §7): test bank started 2026-12-17 10:27 alongside the sensitivity
runs, log `data/results/v2_logs/bank_170.log`; finished 18:51, exit 0 (8 h 24); 1 018 judgments were
present before, 16 543 lines after; bank SHA-256 c2e0b74a499f. Leaderboard row computed on its own so the
registered table above stays as run: `cave_analysis judges --dir data/wildtrack --tags 170 --split test
--out data/results/v2_judges_170` (B = 2 000).

| model | subset | judgments | missing | AUROC [CI] | TPR / FPR plain | FPR at TPR ≥ 0.8 [CI] | × reference | unsure | median ms |
|---|---|---|---|---|---|---|---|---|---|
| 170 | unique_or_absent | 8108 | 0 | 0.739 [0.699, 0.776] | 0.861 / 0.581 | 0.419 [0.355, 0.568] | 20.9 | 0.0000 | 2132 |
| 170 | all | 16345 | 0 | 0.677 [0.652, 0.701] | 0.860 / 0.678 | 0.569 [0.512, 0.629] | 28.5 | 0.0000 | 1908 |

FastVLM-7B is level with the top group on AUROC and has the lowest FPR at TPR ≥ 0.8 on unique-or-absent
(0.419, 21× the line), at about 2 s per judgment on the Mac (alongside other jobs).

## 6 E6 preparation (configs)

Pack decision: deviations.md 2026-12-16 "E6 device pack" (decided before any Replay
output was read). Checks before writing configs:
- Device code `git diff prereg-v1 prereg-v2 -- Sources device`: only `ModelRegistry` gains the
  LFM2.5-VL tags 216 / 230 and a cave-bank help string changes; nothing changes for Qwen3-VL.
- Re-pack (`$CA pack --dir data/wildtrack --cost-init data/profiles/cost_init.json`, 4 s; the old packs
  were kept for the comparison): SHA-256 of all 83 037 files of
  data/wildtrack/pack_all and data/device_pack before and after; the only differences are the added
  obs_model.json (4b495e9ae372), cost_init.json (acfb236294e5) and decide_beliefs.json
  (02e3f5c5620e) in pack_all and each device pack. Candidates per device 16 258 / 8 881 / 12 730 /
  3 630, as before.
- `schedules e6 --date 20270107 --pack data/wildtrack/pack_all --rep 1` and `--date 20270108 … --rep 2`
  → 24 configs in data/sessions (test episodes only; 218–1 490 queries per session; seeds 1 / 2).

## 7 Reports (2026-12-17)

Confirmatory, exactly as registered (§6):

```bash
$CA v2-report --track-r data/results/v2_trackR \
  --track-c 0.5=data/results/v2_trackC_q0.5 0.75=data/results/v2_trackC_q0.75 0.9=data/results/v2_trackC_q0.9 1=data/results/v2_trackC_q1 \
  --e3 data/results/v2_e3_trackC --episodes data/wildtrack/episodes.jsonl --out data/results/v2_report
```

Printed output (26 s; data/results/v2_report/report.md, b1.csv, b2.csv, q_star.csv, v2_summary.csv):

```json
{
 "B1": true,
 "B2a": false,
 "B2b": false,
 "q_star": {"0.005": 1.0, "0.05": null},
 "B3": {"policy": "caved", "asker_set": "0+1+2+3", "rate": 0.2, "seeds": 5,
        "gap": 0.0005586143663992016, "gap_lo": 0.00012882488284943205, "gap_hi": 0.0010059632781110918,
        "evaluable": true, "share": 1.0271565518390884, "lo": 0.3076361392099493, "hi": 4.687742211468545,
        "holds": true}
}
```

| Test | Cell | Difference | 95 % CI | Holm p (one-sided) |
|---|---|---|---|---|
| B1 | Track R, T_max 5 s, every λ: caved − no-ask / − caved_bytes / − caved_tokens | 0.000 (all 24) | [0.000, 0.000] | – |
| B2a | q = 1, λ 0.005: caved − caved_bytes | +0.022 | [−0.022, +0.070] | 0.354 |
| B2a | q = 1, λ 0.05: caved − caved_bytes | +0.092 | [+0.075, +0.112] | < 0.001 |
| B2b | caved − caved_tokens, same cells | identical to B2a | | |
| q\* | λ 0.005: caved − no-ask at q 0 / 0.5 / 0.75 / 0.9 / 1 | 0 / 0 / −0.007 / −0.007 / +0.158 | q = 1: [+0.078, +0.243] | |
| q\* | λ 0.05: same | 0 / 0 / 0 / 0 / +0.003 | q = 1: [−0.059, +0.071] | |

Descriptive (`report e2` on v2_trackR and v2_trackC_q{0.5,0.75,0.9,1} with --kappa data/profiles/kappa.json;
`report e3` on v2_e3_trackC and v2_e3_trackR; `report scale` on e2_scale with --e2 data/results/v2_trackR
--e3 data/results/v2_e3_trackR and on v2_scale_trackC with --e2 data/results/v2_trackC_q1; outputs in
each result folder's report/; all ran in 3 min, data/results/v2_logs/report_chain.log). v1 H2b / H2c at
Track C q = 1 (§6): H2b Spearman 1.0 over the four κ points; H2c ratio 1.015 (caved) and 0.996
(caved_restricted) of the reference's net value. Scale-out: CAVE-D − best fixed rule has the same sign at
every N as at N = 4 in both suites (isolated and each information condition). N = 4 check of `report scale`:
v2_scale_trackC passes; e2_scale reports `false` only for devices.csv of the concurrent part (540 rows vs
300 "in the same cells"): in v2_e3_trackR the λ-independent fixed rules (fastest, always_think and their
_dl variants) carry only the config's first λ (0.05), as the deviation of 2026-12-13 notes for asks.csv;
with λ set to 0.2 for those four policies the 540 rows are identical (checked with pandas, max difference 0);
queries.csv and asks.csv are identical as reported.

## 8 Observations (descriptive; the confirmatory rules and outcomes above stand as registered)

- B2a / B2b fail only at λ 0.005, where the CI of caved − caved_bytes includes 0 ([−0.022, +0.070]); at
  λ 0.05 the difference is +0.092 [+0.075, +0.112]. In the B2 cells caved_bytes and caved_tokens make
  identical decisions (equal differences to every digit), as on the dev frontier (100 % identical rows
  there); over the full v2_trackC_q1 grid they differ in 2.2 % of rows.
- B3 is evaluable by its rule (gap CI excludes 0) but uninformative: the none → oracle gap is 0.00056 per
  query, because under concurrency at λ 0.05 caved asks about 0.27 rounds per query (net 0.176–0.177 in
  none, piggyback and oracle alike at rate 0.2); hence the share CI [0.31, 4.69].
- At q = 1, λ 0.005, always_think gains more over no-ask than caved (+0.204 vs +0.158; caved − always_think
  −0.046 [−0.067, −0.022]); at λ 0.05 always_think − no-ask is −0.021 [−0.097, +0.053].
- In both E3 runs the fixed rules without the deadline-aware filter (always_think, fastest) time out on
  every ask at every rate (always_think 7 timeouts per query, fastest 2): with 4 askers the queues are
  overloaded. Their _dl variants time out in < 1.2 % of queries. In the isolated runs always_think,
  always_show and text also time out in every query at T_max 5 s (at least one of their seven asks misses
  the deadline).
- Track R: no CAVE-D variant and not the reference ever asks (0 rounds), so every cost-model comparison is 0.

## 9 Sensitivity and Track R decomposition (descriptive, appendix; added 2026-12-17, after the confirmatory results)

Registered in §6 (sensitivity as in v1: m ∈ {2, 4}, δ, utility ±50 %, deadline-aware rules; Track R
decomposition) but not generated by `make_v2_configs.py` at the freeze; added after the confirmatory
results above were seen. None of it feeds B1–B3, and no confirmatory config, input or code path changed
(`make_v2_configs.py` rewrites the existing configs byte-identically; checked with git).

Sensitivity configs: `scripts/make_v2_configs.py` now also writes configs/v2_sens_{R,C1}_* (30): Track R
and Track C q = 1, T_max 5 s, every λ, seeds 0–4, the main config's policies; m2 (world
data/wildtrack/sens/world_m2.json = world.json with m 2; observation model refitted with `--m 2`:
`$CA obs-model --dir data/wildtrack --m 2 --out sens/obs_model_m2.json`, α 0.2;
`$CA track-c --dir data/wildtrack --out data/wildtrack/track_c_m2 --q 1 --m 2`, α 0.3, replay bank
byte-identical to track_c/q1's); delta0.05 and delta0.2 (`caved.delta` on every policy); u_<entry>_{plus,minus}
(each T1 entry ×1.5 or ×0.5, the others unchanged; correct reject is 0 and is not run). Deadline-aware
rules: the *_dl policies of every main run. First generation failed `inspect` (the `utility` object needs
all seven entries); fixed in the generator before any run; all 30 pass `inspect`. Runs:
`data/results/v2_logs/run_sens.sh` (C1 first, then R; `--threads 9`), started 2026-12-17 03:09.
Summary: `scripts/v2_sensitivity.py` (caved − no-ask under the run's own utility, − bytes, − tokens,
− reference, − best fixed rule; v2.compare, B = 10 000). On v2_trackC_q1 it reproduces the v2-report
numbers exactly (+0.158, +0.022 [−0.022, +0.070], +0.092 [+0.075, +0.112], +0.003).

Sensitivity results: the 30 runs finished 2026-12-17 14:53, all exit 0, 1 189–1 771 s each (log
`data/results/v2_logs/run_sens.log`; ran alongside the test banks). `PYTHONPATH=analysis .venv/bin/python
scripts/v2_sensitivity.py --out data/results/v2_sensitivity data/results/v2_sens_*` → report.md (every λ)
and sensitivity.csv. CAVE-D minus the named policy at the two B2 λ, 95 % CI (the base runs are C1
= +0.158 / +0.022 / −0.046 at λ 0.005 and +0.003 / +0.092 / +0.025 at λ 0.05):

| config | λ 0.005: − no-ask | λ 0.005: − caved_bytes | λ 0.005: − best fixed | λ 0.05: − no-ask | λ 0.05: − caved_bytes | λ 0.05: − best fixed |
|---|---|---|---|---|---|---|
| C1_delta0.05 | +0.158 [+0.078, +0.243] | +0.022 [-0.022, +0.070] | -0.046 [-0.067, -0.022] (always_think) | +0.003 [-0.059, +0.071] | +0.092 [+0.075, +0.112] | +0.025 [-0.003, +0.054] (always_think) |
| C1_delta0.2 | +0.158 [+0.078, +0.243] | +0.022 [-0.022, +0.070] | -0.046 [-0.067, -0.022] (always_think) | +0.003 [-0.059, +0.071] | +0.092 [+0.075, +0.112] | +0.025 [-0.003, +0.054] (always_think) |
| C1_m2 | +0.145 [+0.080, +0.210] | -0.029 [-0.043, -0.016] | -0.060 [-0.093, -0.028] (always_think) | +0.012 [-0.048, +0.081] | +0.063 [+0.031, +0.093] | +0.021 [-0.018, +0.059] (always_think_dl) |
| C1_u_escalateAbsent_minus | +0.157 [+0.078, +0.241] | +0.021 [-0.022, +0.068] | -0.047 [-0.068, -0.023] (always_think) | +0.004 [-0.056, +0.072] | +0.093 [+0.078, +0.111] | +0.026 [-0.004, +0.057] (always_think) |
| C1_u_escalateAbsent_plus | +0.157 [+0.077, +0.242] | +0.021 [-0.023, +0.069] | -0.047 [-0.069, -0.022] (always_think) | +0.001 [-0.065, +0.070] | +0.090 [+0.068, +0.116] | +0.023 [-0.003, +0.051] (always_think) |
| C1_u_escalatePresent_minus | +0.195 [+0.098, +0.300] | +0.024 [-0.029, +0.082] | -0.058 [-0.086, -0.027] (always_think) | +0.038 [-0.045, +0.127] | +0.092 [+0.067, +0.122] | +0.010 [-0.022, +0.044] (always_think) |
| C1_u_escalatePresent_plus | +0.118 [+0.056, +0.184] | +0.017 [-0.016, +0.053] | -0.036 [-0.052, -0.017] (always_think) | +0.000 [+0.000, +0.000] | +0.124 [+0.067, +0.173] | +0.065 [+0.011, +0.106] (probe_topk_dl) |
| C1_u_falseDispatch_minus | +0.157 [+0.077, +0.242] | +0.021 [-0.023, +0.069] | -0.047 [-0.069, -0.022] (always_think) | +0.001 [-0.060, +0.069] | +0.090 [+0.074, +0.109] | +0.023 [-0.006, +0.054] (always_think) |
| C1_u_falseDispatch_plus | +0.157 [+0.078, +0.241] | +0.021 [-0.022, +0.068] | -0.047 [-0.068, -0.023] (always_think) | +0.003 [-0.059, +0.070] | +0.091 [+0.075, +0.111] | +0.024 [-0.004, +0.054] (always_think) |
| C1_u_hit_minus | +0.026 [+0.006, +0.047] | +0.009 [+0.002, +0.016] | -0.004 [-0.012, +0.003] (always_think) | +0.000 [+0.000, +0.000] | +0.208 [+0.186, +0.227] | +0.110 [+0.094, +0.124] (probe_topk_dl) |
| C1_u_hit_plus | +0.286 [+0.148, +0.434] | +0.034 [-0.041, +0.115] | -0.083 [-0.121, -0.040] (always_think) | +0.114 [-0.011, +0.244] | +0.088 [+0.038, +0.145] | -0.029 [-0.065, +0.012] (always_think) |
| C1_u_miss_minus | +0.158 [+0.078, +0.243] | +0.022 [-0.022, +0.070] | -0.046 [-0.067, -0.022] (always_think) | +0.003 [-0.059, +0.071] | +0.092 [+0.075, +0.112] | +0.025 [-0.003, +0.054] (always_think) |
| C1_u_miss_plus | +0.158 [+0.078, +0.243] | +0.022 [-0.022, +0.070] | -0.046 [-0.067, -0.022] (always_think) | +0.003 [-0.059, +0.071] | +0.092 [+0.075, +0.112] | +0.025 [-0.003, +0.054] (always_think) |
| C1_u_wrongZone_minus | +0.159 [+0.078, +0.245] | +0.022 [-0.022, +0.070] | -0.046 [-0.069, -0.020] (always_think) | +0.004 [-0.059, +0.074] | +0.093 [+0.077, +0.111] | +0.025 [-0.003, +0.055] (always_think) |
| C1_u_wrongZone_plus | +0.157 [+0.078, +0.241] | +0.021 [-0.022, +0.067] | -0.047 [-0.068, -0.023] (always_think) | +0.005 [-0.055, +0.071] | +0.094 [+0.078, +0.111] | +0.026 [-0.004, +0.058] (always_think) |
| R_delta0.05 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_delta0.2 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_m2 | +0.000 [+0.000, +0.000] | +0.004 [+0.004, +0.005] | +0.013 [+0.013, +0.013] (fastest) | +0.000 [+0.000, +0.000] | +0.036 [+0.034, +0.038] | +0.132 [+0.132, +0.132] (fastest) |
| R_u_escalateAbsent_minus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_escalateAbsent_plus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_escalatePresent_minus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_escalatePresent_plus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_falseDispatch_minus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_falseDispatch_plus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_hit_minus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_hit_plus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_miss_minus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_miss_plus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_wrongZone_minus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |
| R_u_wrongZone_plus | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] (text_dl) |

Reading (descriptive):
- Track R: CAVE-D asks nothing (0 rounds) in every variant, m 2 included, so it equals no-ask
  everywhere; the best fixed rule (text_dl) ties it at 0.000 in those variants. With m 2 the
  fixed rules lose (fastest −0.132 at λ 0.05) while CAVE-D still stays at no-ask.
- Track C q = 1: the sign pattern of the main run holds in every variant except where the variant
  removes or doubles the asking incentive. Hit ×0.5 or escalate-present ×1.5 make no-ask the better
  choice at λ 0.05 (CAVE-D asks 0 rounds there, − no-ask 0.000 and − best fixed rule +0.110 / +0.065).
  Hit ×1.5 raises − no-ask to +0.286 (λ 0.005) and +0.114 [−0.011, +0.244] (λ 0.05). m 2 makes
  CAVE-D ask more (2.26 rounds at λ 0.005) and fall below caved_bytes there (−0.029 [−0.043, −0.016]).
  always_think beats CAVE-D at λ 0.005 in every C1 variant (−0.004 to −0.083).
- δ (0.05, 0.2) changes almost no decision: δ only sets the deadline quantile z in the time check, and at
  T_max 5 s few asks are near it. Row-level comparison with the base runs (same keys, decision columns):
  C1 δ 0.05 differs in 24 221 of 1 824 000 rows (24 000 of them always_show_dl, 185 caved_restricted,
  5 caved), C1 δ 0.2 in 306, R δ 0.05 in 24 008 (always_show_dl and probe_topk_dl only), R δ 0.2 in 0.
- Miss ×0.5 / ×1.5 leaves CAVE-D's net unchanged to six decimals (0.332891 at λ 0.005, as in the base
  run) and every difference unchanged to three. Not a bug (checked twice, independently): in v2_sens_C1_u_miss_plus/queries.csv no query ends in noAction (1 528 790 escalate, the rest
  dispatch). At T1 escalate beats no-action whenever P(present) > 0.2/1.5 ≈ 0.13 (> 0.2 with miss ×0.5)
  and the posteriors never fall that low, so the miss entry (Sources/CaveCore/Types.swift:156) never
  applies.

Decomposition: `scripts/v2_decomposition.py` → data/results/v2_decomposition/ (report.md,
decomposition.json; 9 s). Models fitted on train / dev only (Track R obs_model.json; Track C q = 1 for the
perfect identity judge; synthetic judges refitted on train with α on dev), realised on the 600 test
episodes; 95 % cluster bootstrap B = 2 000.
- Retrieval: of 3 150 views of the 450 present-target episodes, the target is visible in 1 742 and among
  the top 4 in 529 (30.4 % where visible; dev 43 %); then its candidate's zone is the episode zone in
  98.1 %. Cameras with the target in the top 4 per episode: 0: 144, 1: 154, 2: 96, 3: 42, 4: 13, 5: 1.
- Judges (plain answer, identity truth, top-4 crops, owners' models on their own cameras): 8B TPR 0.726 /
  FPR 0.457, 4B 0.721 / 0.399, 2B 1.000 / 0.629 (20 targets); unique-or-absent: 0.619 / 0.305,
  0.634 / 0.274, 1.000 / 0.544.
- Utility scale: real judges, all seven T free and best single T both +0.000 (best camera 3, 4.2 s); a
  perfect identity judge: all seven T free +0.345 [+0.258, +0.416], best single T (camera 5, 2.06 s)
  +0.108 [+0.046, +0.192], net of its time cost +0.098 [+0.036, +0.181] at λ 0.005 and +0.006
  [−0.057, +0.089] at λ 0.05.
- §7 reference line recomputed on test (synthetic judge, unique-or-absent, TPR 0.95): best single T gain
  +0.091 [+0.003, +0.201] at FPR 0, +0.007 [−0.006, +0.027] at FPR 0.02, ≤ 0 from FPR 0.05 (dev: +0.155,
  +0.098, +0.002).

## 10 E6 closed loop and E7 on devices (2026-12-18/19)

**Disclosure.** E6 was re-run in full on build 8e94d1a after two device-side fixes (a deadline race and a
memory leak, deviations.md 2026-12-17 and 2026-12-18); all earlier attempts are excluded (exclusions.md).

Build 8e94d1a on all four devices (deviations.md 2026-12-18, both rows). Configs: data/sessions
20261218-E6-*-1 (`--rep 1`) and 20261219-E6-*-2 (`--rep 2`), identical to the registered
20270107 / 20270108 files apart from the session name. Both rounds ran in the registered order with
`scripts/run_queue.py` (10 min nominal before each session):
- Round 1: 2026-12-18, sessions 13:08–20:58 local.
- Round 2: started 2026-12-18 23:58 under the 20261219 names (the date only enters the name),
  ended 2026-12-19 07:38. After the reboot of all devices the apps had
  to be opened once (iOS does not relaunch an app after a reboot; `autostart` acts only once the
  app runs).

All 24 sessions passed `sanity`, four devices connected throughout. Thermal state in every session:
devices 1–3 at L2 for 82–95 % of the time, device 0 at L0. Device 3 (iPhone 13 mini) completed every
session; lowest available memory 77 MB (always_think-r30-1), 99 / 86 MB in the two always_show-r30
sessions, 140–320 MB in the others (before the fix: 2–60 MB and terminated). MLX "Invalid Resource"
errors on device 3: 24 in round 1, 11 in round 2, all retried successfully (known since 2026-11-24).

Analysis (docs/PIPELINE.md, E6): cave-replay rebuilt at 2e18fc7 (release binary
SHA-256 6d45fd007d83). `git diff prereg-v2 HEAD -- Sources` adds only Sources/CaveCore/DeadlineRace.swift,
which is used by the device app alone; no Replay setting changed. validate-config + cave-replay per
session → data/results/validate_configs, data/results/validate; `report e6` → data/results/e6
(report.md, e6_validation.csv); `report e7` → data/results/e7.

**E6 acceptance (prereg.md v2 §8): passed.** Median relative error of the simulated query completion
time 0.9–1.8 % in all 24 sessions (tolerance 10 %); p95 error 4.3–6.1 %.

Reading of the result (descriptive):
- Nearly every query has at least one ask that times out (share of queries with ≥ 1 timeout, real /
  simulated: always_show 1.00 / 1.00, always_think 1.00 / 1.00, text 1.00 / 1.00, fastest 0.993 / 0.995),
  so nearly every query runs to T_max = 5 s, at all three rates. Real medians are 5 046–5 092 ms,
  simulated medians 5 000 ms. The median criterion therefore tests little beyond "the simulator also
  predicts the timeouts". The informative quantity is the number of timed-out asks per query, which
  the simulator reproduces: always_show 6.93 / 6.94, always_think 6.98 / 6.98, fastest 1.90 / 1.92,
  text 7.00 / 7.00 (real / simulated, mean over the six sessions of each policy).
- The simulator commits at T_max exactly; the devices commit 80–117 ms later on average (mean
  completion time, per session). The simulator does not model this commit latency. Utility per query
  is identical in real and simulated runs, so the gap in net value J (simulated higher by 0.016–0.023
  at λ 0.2) comes entirely from this latency.
- Policy rankings (registered, prereg.md v2 §8): per policy over all its queries, lowest first, equal
  values share a rank. Disclosure: `report e6` first ranked by net value J; after the E6 data were seen
  the ranking was changed back to the registered metrics (deviations.md 2026-12-19).
  - Timeout rate (share of queries with ≥ 1 timed-out ask): real and simulated **agree**: fastest
    (0.993 / 0.995), then always_show, always_think and text tied (1.000 / 1.000).
  - Mean completion time: real and simulated **do not agree**. Real: always_show 5 090, text 5 092,
    always_think 5 094, fastest 5 104 ms. Simulated: fastest 4 996, the other three 5 000 ms (tied).
    The real spread is 13 ms (0.3 %), inside the 80–117 ms commit latency the simulator omits; fastest
    is last in the real runs because its devices commit later after T_max, first in the simulation
    because 0.5 % of its queries end before T_max.
  - Net value J (not registered, reported alongside): real and simulated agree (always_think,
    always_show, fastest, text, highest first).

**E6 per-ask queue and service time (exploratory, not pre-registered; added 2026-12-19, after the E6
result).** Because nearly every E6 query runs to T_max, the median criterion does not test
timing below T_max. `scripts/v2_e6_queue.py` → data/results/e6_queue (report.md, pairs.parquet,
coverage.csv, by_session_owner.csv, by_wait_bin.csv; 10 s). Each remote ask the real owner finished
before the session stop (its `serve` record: queue wait and service time on the owner) is matched to
the same ask in the simulation by (asker, query rank in the schedule, owner, camera, ask mode): 9 530 of
9 530 matched, no duplicate keys (84 354 simulated remote asks; the rest were not finished on the
devices before the stop).
- Load: think asks (T, n = 7 207) waited a median 317 s real / 308 s simulated in the owner's queue;
  the registered rates overload the devices by a wide margin.
- Think asks, wait + service on the owner: median 322 s real / 313 s simulated (2.8 %); per ask, median
  error −9.7 %, median absolute error 14 %, Spearman 0.96.
- By owner (T): device 0 +14 % (simulated total vs real, medians), device 1 −5 %, device 2 −21 %,
  device 3 +109 %. The queue error follows the per-crop service time of the cost profile used by the
  simulator (cost_init.json from E1) against E6: simulated / real per crop, device 0 1.09
  (1.23 / 1.13 s), device 1 0.91 (1.54 / 1.69 s), device 2 0.94 (0.89 / 0.95 s), device 3 1.38
  (2.77 / 2.01 s; simulated p90 5.06 s against real 2.98 s). The iPhone 13 mini ran markedly faster in
  E6 (fixed build, on charger) than its E1 profile at thermal level 2 (≈ 5 s per crop in the E1 burn).
  Not investigated further.
- Short queues, the regime the median criterion missed (T asks with real wait < 20 s, n = 720):
  median wait + service 8.5 s real / 9.1 s simulated (+7 %); per ask, median error +5.6 %, median
  absolute error 26 %, 49 % of asks within ±25 %. Asks with an empty real queue (wait < 1 s, n = 148):
  in 43 % the simulation had a queue of > 1 s, so it overestimates (4.2 s real / 5.6 s simulated).
- Ask mode C (n = 2 323): service 9.5 s real / 7.9 s simulated (−17 %), total −18 %.
Reading: in the aggregate the simulated queues track the real ones (rank correlation 0.96, medians
within 3 %), but per device the error is set by the cost profile, and for the iPhone 13 mini the E1
profile is about 1.4× too slow under E6 conditions, doubling its simulated queue. Replay timing
results that depend on device 3's service time carry this caveat.

**E7 (appendix), from the E6 sessions:** decide() per call, median / p95: device 0 0.004 / 0.027 ms,
device 1 0.005 / 0.021 ms, device 2 0.008 / 0.014 ms, device 3 0.014 / 0.204 ms (9 312–9 662 calls each).
Piggybacked state as a share of reply bytes 0.04 % overall (T replies 23 %, S replies 0.04 %).

### 10.1 Sensitivity to device 3's service time (descriptive, appendix; 2026-12-19)

Why: in E6, device 3 (2B model) served per-crop requests about 1.375× faster than its E1 profile
(real 2.01 s vs simulated 2.77 s per crop, §10 exploratory paragraph). No Replay setting changes after E6
(prereg); this is a what-if run only, and it is not used for B1–B3.

Method: `scripts/v2_mini_fast_profiles.py` multiplies every device 3 service entry (a, c, sd, samples; every
kind and thermal level) by 1/1.375 = 0.727273 and writes `data/profiles/sens/testbed_mini_fast.json` and
`cost_init_mini_fast.json`. Other devices, links and thermal are unchanged. `scripts/make_v2_configs.py`
adds four configs: `v2_sens_C1_mini_fast_{truth,both}` (base v2_trackC_q1, T_max 5 s) and
`v2_sens_E3C_mini_fast_{truth,both}` (copy of v2_e3_trackC). *truth* = testbed only (the policy's prior cost
belief stays at the E1 profile and it learns online); *both* = testbed and prior. The generator rewrote all
existing configs byte for byte. Runs 2026-12-19 12:15–13:18, 9 threads, exit 0 (599 / 617 / 1472 / 1140 s;
`data/results/v2_logs/run_sens_mini.log`). Summary: `scripts/v2_sensitivity.py --out data/results/v2_sens_mini`
on the base and both C1 variants; B3 via `v2.b3` on each E3C folder. The base reproduces §9 exactly.

Track C q = 1, T_max 5 s, CAVE-D minus each comparison (paired cluster bootstrap 95 % CI):

| comparison | λ | base | truth | both |
|---|---|---|---|---|
| no-ask | 0.005 | +0.158 [+0.078, +0.243] | same | same |
| caved_bytes (B2a) | 0.005 | +0.022 [−0.022, +0.070] | same | same |
| best fixed (always_think) | 0.005 | −0.046 [−0.067, −0.022] | −0.053 [−0.078, −0.027] | −0.053 [−0.078, −0.027] |
| no-ask | 0.05 | +0.003 [−0.059, +0.071] | same | +0.020 [−0.040, +0.087] |
| caved_bytes (B2a) | 0.05 | +0.092 [+0.075, +0.112] | same | +0.109 [+0.094, +0.126] |
| best fixed (always_think) | 0.05 | +0.025 [−0.003, +0.054] | +0.018 [−0.017, +0.052] | +0.035 [−0.004, +0.073] |

Reading: CAVE-D's own results do not change under *truth*. All of CAVE-D's asks to device 3 at these λ are
mode P (no inference, 59 B, service 0), so device 3's VLM speed does not reach it; caved_bytes never asks device
3. Only always_think gains (its asks to device 3 stop timing out: 100 % → 2.7 %, median service 5.5 → 4.0 s), so
the gap to the best fixed rule moves by 0.007 at λ 0.005 and 0.007 at λ 0.05; signs and CI verdicts are
unchanged. Under *both*, CAVE-D's prior expects device 3 to be faster; at λ 0.05 it adds a few S asks to
device 3 (15) and its mean net rises 0.178 → 0.195, which widens B2a (+0.092 → +0.109). The B2a verdicts
(λ 0.005 not significant, λ 0.05 significant) hold in both variants. q* was not recomputed: it needs every
q track, and only q = 1 was rerun.

B3 (Track C concurrent, all four askers, rate 0.2, 5 seeds):

| run | none→oracle gap [CI] | evaluable | share [CI] |
|---|---|---|---|
| base | 0.00056 [0.00013, 0.00101] | yes | 1.027 [0.31, 4.69], holds |
| truth | 0.00078 [−0.00027, 0.00166] | no (gap CI includes 0) | — |
| both | 0.00067 [−0.00006, 0.00141] | no (gap CI includes 0) | — |

Reading: the gap that B3 divides by is already tiny (under 0.001 in net) and its CI was close to 0 in the
base run. With a faster device 3 the point gap stays at the same size, but the CI crosses 0, so B3 is not
evaluable by the registered rule. B3's base result is therefore fragile to device 3's service time. That
does not reverse it, but the paper should report B3 as weak evidence.

### 10.2 X1: where the evidence-quality threshold lies (descriptive, appendix; 2026-12-19)

Why: the registered q* grid (0.5 / 0.75 / 0.9 / 1) gives q* = 1 at λ 0.005 and none at λ 0.05 (§7), so the
threshold at λ 0.005 lies somewhere in (0.9, 1]. X1 adds Track C at q 0.95 and 0.99. Added after the test
results; it is not used for B1–B3 and does not change the registered q* or any existing config or input
(deviations.md, 2026-12-19).

Method and commands:

- Inputs: `$CA track-c --dir data/wildtrack --out data/wildtrack/track_c --q 0.95 0.99` (5 s). α 0.50 (q 0.95)
  and 0.45 (q 0.99), refitted on dev per q like the registered q values (0.30 / 0.45 / 0.45 / 0.30 for
  q 0.5 / 0.75 / 0.9 / 1). The command writes only the q folders it is given; the q 0, 0.5, 0.75, 0.9 and 1
  obs_model / replay_bank files have the SHA-256 of §1 afterwards (checked).
- Configs: `scripts/make_v2_configs.py` X1 block writes configs/v2_trackC_q0.95.json and v2_trackC_q0.99.json
  as copies of v2_trackC_q0.9 with only `inputs.bank` and `inputs.obs_model` changed (T_max 5 s, every λ, seeds
  and policies as q 0.9; checked with `diff`). The generator rewrote all existing configs byte for byte
  (`git status`: only the two new files and the script). `cave-replay inspect`: `checks ok`, 2 400 work items each.
- Runs: `data/results/v2_logs/run_x1.sh` (one after the other, `cave-replay run --threads 9`, nothing else
  running); 2026-12-19 14:16–15:01, exit 0, logs data/results/v2_logs/run_v2_trackC_q0.9{5,9}.log.
  `run_meta.json` records git `prereg-v2-13-g936f5ea-dirty` (the uncommitted generator and configs; no code change).
- Analysis: `PYTHONPATH=analysis .venv/bin/python scripts/v2_x1_threshold.py --out data/results/v2_x1
  0.5=… 0.75=… 0.9=… 0.95=… 0.99=… 1=data/results/v2_trackC_q1` (12 s; report.md, x1.csv, q_star.json,
  x1_equivalent_judge.csv). It runs `v2.qstar` (caved / reference / best fixed rule − no-ask, as in the
  registered report) and `v2.compare` for caved − caved_bytes and caved − best fixed rule (paired cluster
  bootstrap, B = 10 000). The four registered q values reproduce §7 exactly (caved − no-ask λ 0.005:
  0 / −0.007 / −0.007 / +0.158; λ 0.05: 0 / 0 / 0 / +0.003; same CIs) and §9's caved − caved_bytes /
  − best fixed rule.
- Equivalent judge: a fraction q of the top-4 judgments is replaced by a perfect identity judge, the rest are
  the model's plain answers, so on test FPR(q) = (1 − q)·FPR and 1 − TPR(q) = (1 − q)·(1 − TPR), with each
  device's model's plain rates from the test leaderboard (§5, data/results/v2_judges/judges.json; devices 0–3
  use models 8 / 4 / 4 / 2); mean over the four devices, all episodes and unique-or-absent episodes.

| Run | config SHA-256 | query rows | wall s |
|---|---|---|---|
| v2_trackC_q0.95 | ff935b8a58e7 | 1 824 000 | 1 435 |
| v2_trackC_q0.99 | 7d698d9a94a2 | 1 824 000 | 1 231 |

| File | SHA-256 |
|---|---|
| track_c/q0.95 obs_model / replay_bank | ea1156b18b9f / 58816f07c8c5 |
| track_c/q0.99 obs_model / replay_bank | aedacd343326 / b8fcc2abb2e0 |

Track C, T_max 5 s, 95 % paired cluster-bootstrap CI. Best fixed rule: highest mean net among the policies that
are neither caved*, reference nor no-ask (always_think at λ 0.005 from q 0.75 on and at λ 0.05 from q 0.95 on;
always_show_dl / probe_topk_dl below). Equivalent FPR / TPR: all episodes.

λ 0.005:

| q | equiv. FPR / TPR | caved rounds | caved − no-ask | reference − no-ask | best fixed − no-ask | caved − caved_bytes | caved − best fixed |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.240 / 0.888 | 0.00 | 0 | 0 | −0.017 [−0.018, −0.017] | 0 | +0.017 [+0.017, +0.018] |
| 0.75 | 0.120 / 0.944 | 1.38 | −0.007 [−0.016, −0.000] | −0.012 [−0.031, +0.003] | −0.009 [−0.031, +0.018] | +0.019 [+0.009, +0.027] | +0.002 [−0.029, +0.028] |
| 0.9 | 0.048 / 0.978 | 1.41 | −0.007 [−0.018, +0.002] | +0.002 [−0.017, +0.037] | +0.038 [−0.015, +0.098] | −0.011 [−0.054, +0.023] | −0.045 [−0.113, +0.012] |
| 0.95 | 0.024 / 0.989 | 2.82 | +0.028 [−0.001, +0.062] | +0.072 [+0.011, +0.145] | +0.110 [+0.047, +0.179] | −0.052 [−0.106, −0.005] | −0.082 [−0.135, −0.030] |
| 0.99 | 0.005 / 0.998 | 1.87 | +0.116 [+0.063, +0.172] | +0.103 [+0.053, +0.152] | +0.186 [+0.110, +0.261] | +0.001 [−0.024, +0.033] | −0.070 [−0.101, −0.037] |
| 1 | 0 / 1 | 1.69 | +0.158 [+0.078, +0.243] | +0.152 [+0.084, +0.225] | +0.204 [+0.128, +0.278] | +0.022 [−0.022, +0.070] | −0.046 [−0.067, −0.022] |

λ 0.05:

| q | equiv. FPR / TPR | caved rounds | caved − no-ask | reference − no-ask | best fixed − no-ask | caved − caved_bytes | caved − best fixed |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.240 / 0.888 | 0.00 | 0 | 0 | −0.148 [−0.168, −0.129] | 0 | +0.148 [+0.129, +0.168] |
| 0.75 | 0.120 / 0.944 | 0.00 | 0 | −0.001 [−0.003, −0.000] | −0.151 [−0.177, −0.121] | +0.249 [+0.236, +0.258] | +0.151 [+0.121, +0.177] |
| 0.9 | 0.048 / 0.978 | 0.00 | 0 | −0.001 [−0.003, −0.000] | −0.139 [−0.166, −0.109] | +0.218 [+0.184, +0.247] | +0.139 [+0.109, +0.166] |
| 0.95 | 0.024 / 0.989 | 0.60 | −0.006 [−0.010, −0.002] | −0.008 [−0.020, −0.001] | −0.115 [−0.178, −0.046] | +0.139 [+0.068, +0.198] | +0.109 [+0.037, +0.175] |
| 0.99 | 0.005 / 0.998 | 0.00 | 0 | −0.002 [−0.016, +0.023] | −0.039 [−0.115, +0.036] | +0.111 [+0.056, +0.162] | +0.039 [−0.036, +0.115] |
| 1 | 0 / 1 | 1.51 | +0.003 [−0.059, +0.071] | −0.010 [−0.061, +0.055] | −0.021 [−0.097, +0.053] | +0.092 [+0.075, +0.112] | +0.025 [−0.003, +0.054] |

On unique-or-absent episodes the equivalent FPR is 0.180 / 0.090 / 0.036 / 0.018 / 0.004 / 0 for q 0.5 … 1.

Reading:

- On the extended grid, q* at λ 0.005 is 0.99: CAVE-D's gain over no-ask has a CI above 0 at q 0.99
  (+0.116) and q 1, but not at q 0.95 (+0.028, CI [−0.001, +0.062]). So the threshold lies in (0.95, 0.99]. In
  judge terms that is an equivalent FPR between 0.024 and 0.005 on test: around and below the FPR 0.02 reference
  line of §5, and 20× or more below the best real judge at TPR ≥ 0.8 (0.419–0.498). The reference and the best
  fixed rule (always_think) gain over no-ask already at q 0.95. At λ 0.05 no q has a positive gain with CI
  above 0; q* stays none.
- The curve is not monotone in q. At λ 0.005, q 0.95, CAVE-D asks 2.82 rounds per query and sends about 24 KB
  (q 0.9: 1.41 rounds, 1.2 KB; q 0.99: 1.87, 13 KB), and caved_bytes beats it (−0.052 [−0.106, −0.005]):
  the one cell on the grid where a byte cost model does significantly better than CAVE-D's. At λ 0.05, q 0.95,
  CAVE-D asks 0.60 rounds and loses a little to no-ask (−0.006 [−0.010, −0.002]); at q 0.99 it does not ask at
  all; at q 1 it asks 1.51 rounds. A likely cause is the observation model's α, refitted on dev per q
  (0.45 / 0.50 / 0.45 / 0.30 at q 0.9 / 0.95 / 0.99 / 1); this was not checked separately.
- CAVE-D is below the best fixed rule (always_think) at λ 0.005 from q 0.95 on (−0.082, −0.070, −0.046),
  and above caved_bytes at λ 0.05 at every q where caved_bytes asks (+0.092 to +0.249). The B2a pattern of
  §7 (no separation from caved_bytes at λ 0.005, clear separation at λ 0.05) holds at q 0.99 as at q 1.
- For the paper: the policies separate from no-ask only once evidence is about as good as an FPR 0.02 judge or
  better. This narrows the degeneracy risk but does not remove it: CAVE-D's gain over no-ask appears only at
  q ≥ 0.99, while the policy-vs-policy contrasts (caved − caved_bytes at λ 0.05 from q 0.75 on, the reference
  and always_think − no-ask at λ 0.005 from q 0.95 on) separate at lower q.

### 10.3 X2: scale-out at the time prices where asking can pay (descriptive, appendix; 2026-12-21)

Why: the registered scale-out (§7, e2_scale and v2_scale_trackC) runs at λ 0.2 only, where CAVE-D and
the reference never ask at any N, even with a perfect judge, so it shows nothing about asking with more
devices. Added after all test results as a descriptive extension; not part of any confirmatory rule, no Replay
setting changed. Its results are in the data release from v1.1 on
(archives/replay_results/x2_scale_trackC.tar.zst).

Config: `configs/x2_scale_trackC.json` = v2_scale_trackC with λ [0.005, 0.05] in the isolated part and
[0.05] in the concurrent part (the concurrent reference v2_e3_trackC has λ 0.05 only). Same worlds
(N = 4–7, registered copy rule), Track C q = 1 bank, 5 seeds, T_max 5 s, binary built from the tagged code.
`check-scale --ref v2_trackC_q1 --ref v2_e3_trackC --max-episodes 50`: N = 4 reproduces both exactly
(38 000 / 391 743 query rows). Run: `cave-replay run --threads 9` → data/results/x2_scale_trackC, 1 999 s,
exit 0. `report scale --e2 data/results/v2_trackC_q1` →
report/ (n4_check true). Bootstrap (B 10 000, 84 clusters) in `scripts/paper_figures_appendix.py` a7 →
data/results/paper_appendix/scale_x2.csv; figure figA7_scale.pdf.

Isolated, minus no-ask, 95 % CI, N = 4 / 5 / 6 / 7:
- λ 0.005: CAVE-D +0.158 / +0.162 / +0.163 / +0.164 (each CI above 0); reference +0.152 / +0.158 / +0.159 /
  +0.160; best fixed rule (always_think) +0.204 / +0.206 / +0.234 / +0.229.
- λ 0.05: CAVE-D +0.003 / +0.032 / +0.038 / +0.041 (every CI includes 0); reference and best fixed rule
  within ±0.02 of 0 (CIs include 0).
- CAVE-D sends 4.7–5.0 (λ 0.005) and 4.1–4.3 (λ 0.05) requests per query at every N.
Concurrent (λ 0.05, rate 0.2 per asker, piggybacked state): CAVE-D net value 0.174–0.177 with 0.64–0.86
requests per query, timeout rate ≤ 0.001 and busiest-device utilisation 0.31–0.34 at every N;
always_think −0.075 to −0.077 with every request timing out and the busiest device saturated (1.0).

Reading: with 5–7 devices every comparison keeps the sign and size it has at N = 4. Limits: the added
devices are copies of measured ones (one camera moved to a copy), so N cannot exceed 7 with WildTrack.

Decision time with more cameras (E7 benchmark, data/results/e7_decide in the data release; figA6_decide_scale.pdf):
CAVE-D decide() median 0.399 → 1.391 ms on the Mac and 0.372 → 1.428 ms on the iPhone 13 mini
(e7-decide-dev3-1797499042.json, iPhone14,4) from 7 to 128 synthetic cameras; peak memory 4.5–6.4 MB
(Mac) and 22.2–24.1 MB (iPhone; the benchmark reports peak resident memory, and the two baselines differ). Beliefs from e2_main at λ 0.2, so every call ends in
commit after scoring all candidate requests.

### 10.4 Ablation and cost-model contrasts for the main results table (descriptive; 2026-12-21)

Paired cluster bootstrap (B 10 000, 84 clusters) on v2_trackC_q1, T_max 5 s, `v2.compare`, caved minus
the named policy:
- λ 0.005: caved_homog +0.104 [+0.045, +0.160]; caved_restricted +0.039 [+0.017, +0.067];
  caved_no_lookahead 0.000 [0.000, 0.000]; caved_no_probe −0.004 [−0.009, −0.000]; caved_static 0.000.
- λ 0.05: caved_homog +0.003 [−0.059, +0.071]; caved_restricted 0.000 [−0.023, +0.023];
  caved_no_lookahead 0.000 [−0.001, 0.000]; caved_no_probe −0.008 [−0.020, +0.001]; caved_static 0.000.
Reading: assuming identical devices costs 0.104 per query when time is cheap; the lookahead and the score
request change almost nothing; in isolated runs (no queues) an offline latency profile makes the same
decisions as the live device state.

### 10.5 Placement on a shaped uplink, per pair (descriptive figure; 2026-12-21)

From data/results/e1/p1_placement_by_network.csv (E1 P1 sessions, responder uplink unshaped, 20 and
5 Mbit/s; only S2 re-measured, T4 from the unshaped network). Crop request (S2) faster than remote
judgment (T4) in 10 / 9 / 9 of 12 ordered pairs. S2 median time changes against unshaped by median −0.4 %
(max |6.5 %|) at 20 Mbit/s and +2.5 % (max |12.0 %|) at 5 Mbit/s. Figure figA9_network.pdf
(`scripts/paper_figures_appendix.py` a9).

## 11 Exploratory analyses X3–X7 (post hoc; 2026-12-22)

Design fixed beforehand in exploratory_x3_x7.md (commit 3fdbc28; X7 had been computed at that commit, the X3–X6
runs had started and were unread). Not part of any confirmatory rule; B1–B3, the registered q* and all earlier
results are unchanged. Inputs `scripts/x_inputs.py`, configs `scripts/make_x_configs.py`, runs
`scripts/run_paper_replay.sh` (58 of 58 finished, 2026-12-22 18:34–23:38; the simulator binary of E6 and X1,
SHA-256 6d45fd007d83…), reports `scripts/x_report.py` → data/results/x_report/x3…x7.{md,csv}. Checks: the reduced grid
reproduces the old q 0.95 rows of the first 60 episodes exactly; the report code reproduces X1 at q 0.95 with
difference 0; X6 reproduces the `caved` cells of v2_e3_trackC. "Pays" = 95 % interval of policy − no-ask above 0.

**X3, perfect judge that only knows the description (λ 0.005).** Asking pays for no policy at any q.

| q | caved − no-ask | reference − no-ask | best fixed − no-ask |
|---|---|---|---|
| 0.95 | −0.010 [−0.035, +0.018] | +0.028 [−0.019, +0.089] | +0.037 [−0.025, +0.114] |
| 0.99 | +0.004 [−0.038, +0.057] | +0.029 [−0.022, +0.091] | +0.042 [−0.024, +0.127] |
| 1 | −0.002 [−0.046, +0.050] | +0.042 [−0.019, +0.118] | +0.044 [−0.025, +0.130] |

At q 1 this judge has FPR 0 on unique-or-absent episodes (the leaderboard subset) and 0.103 on all episodes.
So the threshold of X1 is that of a judge that recognises the target person, and an FPR of 0.02 on the
leaderboard subset is not sufficient for asking to pay. The intervals do not exclude a small gain.
Follow-up after seeing this (not in the design), q 1, always_think − no-ask: identity judge +0.279
[+0.212, +0.347] on look-alike episodes and +0.128 [+0.013, +0.240] on unique-or-absent; description judge
+0.023 [−0.055, +0.108] and +0.054 [−0.024, +0.163].

**X4, TPR and FPR apart (λ 0.005).** Largest FPR (grid 0.005–0.10) at which asking pays:

| TPR | caved | reference | best fixed |
|---|---|---|---|
| 0.80 | 0.005 | 0.02 | 0.02 |
| 0.90 | 0.01 | 0.05 | 0.02 |
| 0.985 | 0.01 | 0.02 | 0.05 |

The boundary moves mainly with FPR: for the best fixed rule the gain falls from +0.135 to +0.011 between FPR
0.005 and 0.05 at TPR 0.80, and rises only from +0.080 to +0.114 between TPR 0.80 and 0.985 at FPR 0.02. At TPR
0.80, the leaderboard's operating point, the reference and the best fixed rule pay at FPR 0.02. At λ 0.05 nothing pays.

**X5, other utilities (λ 0.005).** Smallest q that pays: between 0.9 and 1 in all twelve variants. It is 0.95 for
the reference in 8 and for the best fixed rule in 7 of 12, and 0.99 for caved in 7 of 12. Halving the reward of a
correct dispatch moves all three to 1, raising it by half moves all three to 0.9. At λ 0.05 only one cell pays (hit
+50 %, best fixed rule, q 1).
In X4 at FPR 0.02 `caved_bytes` beats `caved` at every TPR (−0.041 to −0.051, intervals below 0), so the
reversal of X1 at q 0.95 (−0.052) is not a single odd cell.

**X6, live state under load (Track C q 1, 48 cells per contrast).**

| contrast | intervals above 0 | below 0 | range of the difference |
|---|---|---|---|
| caved − caved_static, both piggyback | 42 | 1 | −0.077 to +0.259 |
| caved: oracle − none | 21 | 0 | −0.002 to +0.045 |
| caved: piggyback − none | 6 | 12 | −0.074 to +0.014 |

Under load, adapting the cost online beats an offline profile, mostly because the static variant keeps
asking until every query times out. State shared in replies does not help reliably and hurts with one asker at
low rates. Cause (follow-up, code read): `CostModel.queue` gives a reported queue a standard deviation of 0.2 ms
per ms of age without a cap; after a report has aged for tens of seconds no judgment passes the deadline
constraint, the policy stops asking and never receives a fresh report. With one asker at rate 0.02 and λ 0.05
it asks in 0–1 of 67–77 queries per seed under piggyback, against 62–76 under none. This is the registered design, not
changed. It affects concurrent runs only; every isolated query starts without reports. B3 (four askers, rate
0.2) stands as registered but is subject to the same effect.

**X7, operating points.** At TPR 0.985 the lowest FPR of the eight judges is 0.856 (43 × the line). At FPR ≤ 0.02
the best TPR is 0.256. MobileCLIP-S2 similarity as a judge: AUROC 0.477 [0.415, 0.538] on unique-or-absent.

## 12 Facts quoted in the paper (post hoc; 2026-12-22, `scripts/x_facts.py` → data/results/x_report/facts.json)

- Device answers against the judgment record (E6 sessions of always_think and fastest, remote judgments): iPad Air
  5 224 of 5 248 the same, iPhone Air 10 813 of 10 900, iPhone 13 mini 939 of 952; together 16 976 of 17 100, 99.3 %.
  The Mac made the record and agrees in all 2 936. 48 answers have no entry in the record (local crops outside it).
- Placement with equal crops (E1 P1, 1, 2 or 4 crops on both sides): the crop request is faster in 6 of 12 pairs at
  every count, exactly the pairs whose asker is the faster device.
- Splits: 119 / 12 / 24 people as present targets in train / dev / test, none shared, no frame shared. The 450
  present-target test queries concern 24 people; the five most frequent supply 220 of them.
- E7 medians from the E6 logs (§10) are those of the four fixed rules that ran there (37 962 decide records, none
  of CAVE-D). CAVE-D's own decide() takes 0.399 ms on the Mac and 0.372 ms on the iPhone 13 mini at 7 cameras (§3, §10.3).
- Herding p95 ratios to two decimals: 4.54 / 2.94 / 1.18 before and 4.46 / 2.88 / 1.15 after capping at the deadline.
- iPhone 13 mini, median per crop at thermal level 2: 4 435 ms in the battery burn (E1 P4), 2 057 ms in E6 on a
  charger. The level-2 profile comes mostly from the battery sessions, the likely reason for the 1.4× gap.
- Dev against test, one definition (identity truth, unique-or-absent, `scripts/x_dev_test.py`): AUROC falls for all seven
  judges with both banks. Qwen3-VL-2B 0.836 → 0.746, 4B 0.836 → 0.737, 8B 0.835 → 0.723, LFM2.5-VL-1.6B 0.784 → 0.666, 3B 0.835 → 0.744,
  FastVLM-0.5B 0.666 → 0.612, 1.5B 0.679 → 0.668. (The admission values 0.780 / 0.846 of data_prep.md use attribute truth on all
  dev queries and are not comparable with the test leaderboard.) Five of the seven fall by 0.09 to 0.12.
- Retrieval against chance (2026-12-23, `scripts/x_retrieval.py` → data/results/x_report/retrieval.json), test split: a visible target
  is among the top 4 in 30.4 % of 1 742 views, against 20.5 % for four random boxes of the view (difference 9.9 points
  [3.5, 16.6], cluster bootstrap). Per query, any camera: 68.0 % against 55.8 % (12.2 points [2.3, 22.1]). Dev views: 43.5 % against
  24.9 %. So the retrieval is weak but better than chance. The AUROC 0.477 of X7 covers only the four crops already chosen.

## 13 Follow-up numbers quoted in the paper (post hoc; 2026-12-23, scripts `x_review.py`, `x_fusion.py`, `x_crop_size.py` → data/results/x_report/{review,fusion,crop_size}.json)

Existing runs and logs only, except the crop-size rerun. No confirmatory result changes.

- **Crop request size.** A two-crop reply (mode S, k = 2) is 24 540 bytes in the median (360 replies of E1 P1, unshaped; p5 20 812,
  p95 29 592) and 24 414 in E6. The planning constant of world.json (`crop_bytes` 30 000 per crop)
  is larger than the real crops.
- **Effect of that constant.** The byte price γ_B (0.0926 ms per byte) was fitted with the mean crop of the E1 pack (11 922 bytes), but the
  policies plan with 30 000 bytes per crop. Replay charges the real size of each crop. Rerun with `crop_bytes` 11 922 in world.json (`x_crop_size.py`; same binary
  6d45fd007d83, same seeds, T_max 5 s, q 0.9, 0.95, 0.99 and 1, λ 0.005, 0.02 and 0.05): `caved_bytes` and `caved_tokens` are unchanged in every row. The mean
  net of `caved` changes by at most 0.0005 (0 to 19 % of its rows). Nothing is replaced by this rerun.
- **Token price.** Tokens are those that cross the network, not those a model processes: 1 for a score request, 1 per crop for a remote
  judgment (4), 98 per crop for a crop request (196). γ_T = 11.7 ms per token, so a remote judgment costs 47 ms and a crop request 2.3 s. By bytes a
  remote judgment costs about 6 ms. Both variants see a remote judgment as nearly free. At q 1 and T_max 5 s they
  give the same net value in every row at every λ.
- **Intervals by person.** The 84 test clusters (person × time block) belong to 49 people, 24 of them present targets. Bootstrap over people instead of
  clusters, 60 contrasts (q 0.5, 0.75, 0.9, 0.95, 0.99 and 1; λ 0.005 and 0.05; caved, reference and best fixed rule against no-ask, caved against
  caved_bytes and always_think): whether the interval excludes 0, and on which side, is the same in 60 of 60.
- **Intermediate price, q 1, λ 0.02** (in the grid, not in B2): caved − no-ask +0.103 [+0.032, +0.176]; caved − caved_bytes +0.042 [+0.013, +0.076];
  caved − always_think −0.025 [−0.046, −0.001]. At λ 0.01: +0.138 [+0.063, +0.218], +0.027 [−0.010, +0.070], −0.040 [−0.057, −0.021]. At q 0.95 and
  0.99, λ 0.02, caved is not above caved_bytes (−0.023 [−0.111, +0.047] and −0.007 [−0.036, +0.027]) and not above no-ask (−0.018 [−0.042, +0.004] and
  +0.032 [−0.013, +0.080]). No λ of the grid has caved above no-ask, caved_bytes and always_think at once.
- **Why always_think leads at q 1, λ 0.005.** Share of its remote judgments that arrive in time, by owner: device 0 29 %, device 1 50 %, device 2 99 %,
  device 3 0 %. caved skips asks that fail its deadline constraint (δ 0.1) and sends no remote judgment to devices 0 and 3. With the same constraint the
  rule (always_think_dl) earns 0.336 against 0.333 for caved, difference −0.003 [−0.009, +0.000]; always_think − always_think_dl is +0.043 [+0.019, +0.065].
- **P(yes) on the devices** (E6, as in §12, Qwen3-VL only): correlation with the record 0.999 (iPad Air), 0.998 (iPhone Air), 0.993 (iPhone 13 mini);
  median absolute difference below 0.002, 95th percentile about 0.05.
- **Coverage of the judgment record**: Qwen3-VL 2B / 4B / 8B on all three splits, LFM2.5-VL and FastVLM-0.5B / 1.5B on dev and test, FastVLM-7B on test
  (dev: 1 018 of 10 688).
- **Probability fusion (dev, `x_fusion.py`, the paper's table)**: gain over no-ask +0.012 [−0.025, +0.053] for probabilities, 0.000 for answers, +0.431 [+0.322, +0.500] for a perfect judge
  (cluster bootstrap, 83 clusters). The gain of the probabilities is therefore not clear. The log posteriors and accuracies are
  those of data_prep.md.
- **Service time alone in E6**: simulated against real median of a four-crop judgment, device 0 +9 % (4.94 / 4.52 s), device 1 −9 % (6.15 / 6.77 s),
  device 2 −6 % (3.56 / 3.81 s), device 3 +38 % (11.07 / 8.05 s). Queue waits amplify these differences.
- **Power**: the three E1 P4 sessions ran on battery on all devices (session notes). In every other session behind the paper
  (the other 24 Qwen3-VL E1 sessions and the 24 E6 sessions) all devices were on external power (run_log.csv, confirmed by the experimenter). For
  E1-LT-fastvlm-1, which the paper does not use, no change of power was reported after the last battery session.
- **Belief-model settings quoted in the paper**: score threshold τ_P = 150 on the 0–255 scale, cosine similarity 0.18, highest F1 (0.198) of the zone flags on
  train; smoothing weight η = 2; α grid 0.2–1.0 in steps of 0.05, so the fitted 0.2 is its lower end.
