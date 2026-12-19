# Pre-registration

Current version: **prereg-v2** (2026-12-16). Version 1 below stays as the record of what was frozen
at gate G1 (tags `prereg-v1`, `prereg-v1.1`, `prereg-v1.2`; their amendments are in deviations.md).
Where the two conflict, version 2 applies. Change values only through `deviations.md` and a new tag.

## Version 2 (tag `prereg-v2`)

- Commit of the analysis scripts: `88d60a7f5ebf09acb1c61a7cf40d0d07a2d75835` (prereg-v2 implementation; the tagged commit adds only this text, the deviation row and the removal of the draft)
- Date frozen: `2026-12-16`
- Test-split status at the freeze: the Evidence Bank, description and synth files hold test-split items
  (generated, never analysed). No replay bank (data/wildtrack/replay_bank.jsonl does not exist), Track C
  input, Replay run, report or statistic on the WildTrack or MultiviewX test split exists; data/results
  holds E1 and smoke runs on the synthetic testbed only. Every v2 check of the implementation used dev.

### 1 Why a v2

The pre-committed outcomes of 2026-12-16 (data_prep.md, all on train/dev only) say that the
registered main hypothesis H2a cannot be shown on this task with the current judges:

- screening of easier task variants L1–L4: no combination meets the rule; L5 not feasible;
- MultiviewX feasibility (Qwen3-VL-4B, dev): FPR 0.114 > 0.10 → no-go;
- λ-window check (MultiviewX and WildTrack, dev): window empty → reposition.

Report §12.4 applies: the work becomes a measurement and benchmark study. The venue named in §12.4
(KDD Applied Data Science track) requires deployed systems with post-launch metrics, so the target is
the KDD 2027 Datasets and Benchmarks track. v2 replaces the confirmatory part of the plan with
benchmark questions that can be answered on the test split, and registers them before the test split
is used.

Test-split status at drafting: the Evidence Bank, description and synth files contain test-split
items (generated, never analysed). No replay bank, replay run, report or statistic on the test split
exists. Re-checked at the freeze (header above).

### 2 Unchanged from v1 (prereg-v1, v1.1, v1.2)

- E1 and its results (H1a–H1d hold; gates.md G1); the E1 cost model in data/profiles and its κ.
- Task: WildTrack, T1 utility matrix, K = 8 zones, m = 4, k = 2, δ = 0.1, μ = 0, prompt `p1`,
  ground-truth-box candidates, episodes and splits (seed 0), probe threshold τ_P = 150.
- Observation model procedure (train counts, η = 2, α on dev, grid 0.2–1.0). For the real judges this
  is data/wildtrack/obs_model.json as fitted on 2026-12-16 (α = 0.20); it is not refitted.
- Statistics: paired comparisons on the same episodes and seeds; 95 % CI by cluster bootstrap over
  identity × time-block clusters, B = 10 000. Exclusion rules of `sanity.py`.
- Sensitivity analyses of v1 (m, δ, utility ±50 %, deadline-aware rules) where they apply below.

### 3 Withdrawn as confirmatory

H2a, H2b, H2c, H3, H4, H5a, H5b and H6, as worded in v1 for real judgments, are withdrawn as
confirmatory tests. Where the corresponding numbers are computed below, they are reported as
descriptive. E4 (online learning, devices) and E5 (transfer) are not run; MultiviewX appears only
with its annotations and the Qwen3-VL-4B dev result already recorded (descriptive). The second-family
replication of E2 is replaced by the judge leaderboard (§6); the device memory test (iii) for
LFM2.5-VL is not run, and its device timings are not measured.

### 4 Benchmark tracks

Both tracks use the same episodes, candidates, probes, synth and description answers, testbed, cost
model and policies. They differ only in the top-4 T/S judgments.

**Track R (real judges).** The judgments of the owners' models in the Evidence Bank (Mac
Qwen3-VL-8B, iPad Air and iPhone Air 4B, iPhone 13 mini 2B), observation model
data/wildtrack/obs_model.json.

**Track C (controlled evidence quality), q ∈ {0.5, 0.75, 0.9, 1.0}.** Each top-4 judgment of every
(episode, camera, rank, model) is replaced, with probability q, by a perfect identity judge (answer
yes ⇔ the crop is the episode's target; P(yes) 1 / 0), otherwise it keeps the model's real answer.
The draw is u = crc32("<episode>|<camera>|<rank>|<model>|frontier") / 2³² < q, as in
data/diag/frontier_20261216/sweep.py, so the replaced sets are nested in q and identical across
splits and runs. For each q the observation model is refitted by the registered procedure (train
counts, η = 2, α on dev, grid 0.2–1.0) and a replay bank is built for the test split. q = 0 is
Track R (must reproduce obs_model.json exactly; checked). Probes, text descriptions and synth answers
are not replaced, so the text policies (`text`, `text_dl`) run in Track R only.

Why these q: the dev frontier changed between q = 0.75 (no gain from asking) and q = 1.0 (gain);
0.9 is added to locate the change. Fixed before any test result.

### 5 Grids and policies

- λ (per s): 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8. The registered grid (0.05–0.8) is extended
  downwards because on dev, even with a perfect judge, a single 4-crop ask is marginal at λ = 0.05 and
  not worth it above; without smaller λ the benchmark has no regime in which asking pays. The utility
  matrix is not changed.
- T_max: Track R 3, 5, 8, 10 s (registered). Track C 5 s; at q = 1.0 also 3, 8, 10 s.
- Seeds 0–4; askers devices 0–3 in turn; isolated queries; test split.
- Policies: all of `configs/e2_main.json` (Track C without `text`, `text_dl`), plus **no-ask**:
  commit the prior-optimal action without asking (computed in the analysis; net = U of that action,
  no time cost).
- Concurrency (E3 structure): `configs/e3_concurrency.json` policies, info none / piggyback / oracle,
  its asker sets and rates; T_max 5 s; λ 0.05 (Track C q = 1.0, confirmatory B3) and λ 0.05 and 0.2
  (Track R, descriptive). Why λ 0.05 instead of the registered 0.2: on dev at q = 1.0 asking pays at
  λ ≤ 0.05; at 0.2 the gap between information conditions may vanish because nobody asks.

### 6 Questions and tests

#### Confirmatory (test split)

Family for Holm: B2a, B2b (the four one-sided comparisons). B1 is an intersection-union equivalence
test and needs no correction. B3 is a threshold criterion, as H3 in v1.

| Id | Question | Test | Holds if |
|---|---|---|---|
| B1 | With real judges, does any cost model matter? | Track R, T_max 5 s, every λ in the grid: caved − no-ask, caved − caved_bytes, caved − caved_tokens | every 95 % CI lies inside [−0.02, +0.02] (equivalence margin 0.02 per query, the smallest effect of interest used in the λ-window rule) |
| B2a | With perfect evidence, does the bytes cost model lose? | Track C q = 1.0, T_max 5 s, λ ∈ {0.005, 0.05}: caved − caved_bytes > 0 | Holm-adjusted one-sided p < 0.05 at both λ |
| B2b | Same for the tokens cost model | caved − caved_tokens > 0, same cells | as B2a |
| B3 | Under concurrency, how much of the none→oracle gap does piggybacked state recover? | Track C q = 1.0, E3 structure, 4 askers, rate 0.2 per s, λ 0.05, caved | point estimate ≥ 50 %; reported with its CI. If the none→oracle gap's CI includes 0, B3 is reported as not evaluable |

#### Descriptive (reported with CIs, no decision attached)

- **q\***: for λ = 0.005 and 0.05, the smallest q in the grid where caved − no-ask > 0 with its CI
  excluding 0 (Track R counts as q = 0). Also the reference policy and the best fixed rule per q.
- Per track and q: net value, regret against the reference, asks per query, completion time
  (median, p95), timeout rate, bytes; all policies; full λ and T_max grids.
- Decomposition of Track R (test): retrieval (target among a camera's top 4 where visible), judge
  error (TPR/FPR), and utility scale (perfect-judge single-ask gain vs its time cost), by the
  procedures of the 2026-12-16 dev diagnostics.
- E3 in Track R; v1 H2b (Spearman of regret on κ) and H2c (share of the reference) in Track C q = 1.0;
  scale-out (N = 4–7) in Track R and Track C q = 1.0; E7 decision overhead as registered.
- Sensitivity as in v1 (m ∈ {2, 4}, δ, utility ±50 %, deadline-aware rules) at Track C q = 1.0 and
  Track R, T_max 5 s.

### 7 Judge leaderboard

Every judge on the same crops and prompt `p1`, test split, top-4 candidates of every camera, identity
truth (yes ⇔ target):

- Models: Qwen3-VL-2B / 4B / 8B (banks complete); LFM2.5-VL-1.6B / 3B and FastVLM-0.5B / 1.5B (test
  banks to run, `scripts/run_bank.sh` as for their dev banks). FastVLM-7B only if its test bank
  finishes before the paper deadline (descriptive).
- Metrics: AUROC of P(yes); TPR and FPR of the plain answer; FPR at the smallest P(yes) threshold with
  TPR ≥ 0.80; "unsure" rate; median Mac time per judgment; per-crop device time where measured (E1
  profiles: Qwen3-VL; FastVLM from E1-LT-fastvlm-1). Main subset: unique-or-absent episodes
  (registered distractors = 0, or target absent); all episodes reported as well. CIs by episode-level
  bootstrap (B = 2 000, as in the MultiviewX check).
- Reference line: FPR 0.02, the false-positive rate at which a single T ask on a unique description
  pays at λ = 0.05 (synthetic-judge analysis, dev, 2026-12-16). Fixed now; the same analysis is
  recomputed on test and reported next to it.
- No model is admitted or excluded by the leaderboard; FastVLM's earlier non-admission concerns the
  second-family replication only.

### 8 E6 closed loop (simulator fidelity)

The registered E6 policies (caved, caved_bytes, always_think, text) are changed because in Track R
caved and caved_bytes do not ask, so their sessions would not exercise the queues. New set:
**always_think, always_show, fastest, text** (all ask in every query) × arrival rates 0.05, 0.15,
0.3 per s per asker, 20 min each, order randomised within the day, every device with a model asks,
T_max 5 s, Qwen3-VL device packs (data/device_pack_e1), Track R observation model. Two days
(day 1 and day 2, `schedules e6 --day`); if day 2 cannot run before 2027-01-10 this is recorded as a
deviation and day 1 alone is reported.

Acceptance (EXPERIMENTS.md, unchanged): per session, median relative error of the simulated query
completion time ≤ 10 %, simulated with the same schedule and seed. Reported: p95 error, and whether
the real and simulated policy rankings (mean completion time, timeout rate) agree. If a session fails,
all Replay timing results carry that caveat in the paper; no Replay setting is changed after E6.

### 9 Implementation before the tag

Items 1–5 are implemented in commit `88d60a7`; `make test` passes (Swift 31, Python 47). Item 6 is the commit tagged `prereg-v2`.

1. `cave_analysis track-c --dir data/wildtrack --out data/wildtrack/track_c` (default q 0.5 0.75 0.9 1;
   writes q<q>/obs_model.json and replay_bank.jsonl): `MixedBank` in bank.py, the draw rule of
   sweep.py (`replace_draw`); the observation model and replay bank read judgments through
   `Bank.episode_judgments`. Checked on dev: q = 0 reproduces obs_model.json exactly (built in when
   q = 0 is requested); q = 0.75 and 1 reproduce the frontier's α, tables and replay-bank cameras exactly.
2. `cave_analysis/v2.py`: no-ask rows, B1 (equivalence), B2 (one-sided, Holm over four), q\*, B3
   (seed-level bootstrap as H3, with the gap's CI). Checked on the dev frontier results: B2 differences
   +0.098 / +0.101 as recorded in data_prep.md. CLI: `cave_analysis v2-report --track-r … --track-c q=dir … --e3 … --episodes … --out …`.
3. `cave_analysis judges --dir … --tags … --split test --out …`: the leaderboard of §7. Checked on
   dev: Qwen3-VL-4B unique-or-absent AUROC 0.836, plain TPR/FPR 0.806 / 0.356, FPR at TPR ≥ 0.8
   0.347, as recorded for the MultiviewX check's WildTrack reference.
4. `schedules e6`: the policy set of §8 (the device app builds these policies from the spec; no
   Swift change).
5. `scripts/make_v2_configs.py` writes `configs/v2_trackR.json`, `v2_trackC_q{0.5,0.75,0.9,1}.json`,
   `v2_e3_trackC.json`, `v2_e3_trackR.json`, `v2_scale_trackC.json`; scale-out on Track R uses the
   registered `configs/e2_scale.json`. All pass `cave-replay inspect` on dev-only copies of the inputs,
   except the scale worlds, which `scale-worlds` has not written yet (same for e2_scale.json).
6. This text merged into prereg.md, deviation row added (deviations.md 2026-12-16), committed and tagged `prereg-v2`.

Inputs to build after the tag (assembly, not results): `replay-bank` (Track R), `track-c`,
`scale-worlds`.

Test-bank runs (§7) may start before the tag: they produce judgments, not results.

### 10 Order after the tag

1. Track R and Track C replay banks and runs (Mac); E3; scale-out; sensitivity.
2. E6 day 1 and day 2 (devices), from the tagged build (`scripts/install_app.sh`).
3. Leaderboard once the test banks are complete.
4. Reports; every exploratory dev result stays labelled "dev, exploratory" in the paper.


## Version 1 (frozen at gate G1, tag `prereg-v1`)


Fill in every value below after E1 and before any E2–E7 run. After that, change values only
through `deviations.md` and a new tag.

- Commit of the analysis scripts: `e97c25a18566aad77ee6d782f770b92a0ba593c6` (Scale-out implementation; the tagged commit adds only these two values and the G1 record)
- Date frozen: `2026-12-13`

### Hypothesis thresholds (report §6)

| Id | Threshold | Value |
|---|---|---|
| H1a | ordered pairs with reversed optimal mode | ≥ 3 of 12 |
| H1b | local utilisation | 0.6 |
| H1c | p95 ratio, 3 vs 1 askers | ≥ 2 |
| H1d | service-time drift after 10 min | ≥ 15 % |
| H2b | Spearman ρ(regret, κ) | > 0.7 |
| H2c | share of the reference's net value | ≥ 90 % |
| H3 | share of the none→oracle gap recovered | ≥ 50 % |
| H5a | transferred regret / in-domain regret | ≤ 1.5 |

### Task and grids

- Utility matrix: T1 (report §8.4); sensitivity: each entry ±50 %.
- T_max: 3, 5, 8, 10 s (report §8.4: 3, 5, 8 s; 10 s added 2026-11-24, see below). λ: 0.05, 0.1, 0.2, 0.4, 0.8 per s.
  μ = 0 (sensitivity separately). Experiments with a single deadline (E3, E5, α = 1, real-device sessions) use 5 s.
- Seeds: 0–4. Askers: devices 0–3 in turn.
- Policies and baselines: `configs/e2_main.json` at the frozen commit.
- Main analysis: `cave_analysis report e2` (paired cluster bootstrap, B = 10 000, Holm over H2a/H6 comparisons).

### Environment parameters (set 2026-11-24, from G0 timing only, before any experiment data)

- m = 4 crops per T ask, k = 2 crops per S ask, δ = 0.1 (z = Φ⁻¹(0.9)), T_max as above.
- Why: in session 20261124-G0-roundtrip-2, T completion was m × per-crop time + about 0.1 s (per crop:
  iPhone Air 0.51 s, iPad 1.05 s, Mac 1.16 s, iPhone 13 mini 1.40 s). With m = 4, a T ask meets the
  chance constraint for 2/7, 4/7 and 7/7 cameras at 3, 5 and 8 s (tight, medium, loose). With m = 2
  it is 4/7, 7/7 and 7/7, so 5 s and 8 s would not differ.
- Why 10 s was added: the deadline grid must give each model family a tight, a medium and a loose
  setting. From the G0 memory tests (data/g0/memtest/SUMMARY.md; cameras with a feasible 4-crop T ask
  at 3 / 5 / 8 / 10 s, first 40 jobs → all 200 jobs as the devices heat up): Qwen3-VL 2→0, 6→4, 6, 7
  of 7; FastVLM 0, 4→0, 5→4, 7 of 7. With 3/5/8 s FastVLM has no loose setting; with 5/8/10 s
  Qwen3-VL has no tight one. Both families use the same grid. Decided from timing only, before G2
  and before any Evidence Bank, observation model or E2 result.
- These are task parameters, not tuned method parameters; they are not changed after E1 or E2 results.

### Sensitivity analyses (Replay, appendix; never used to choose the main setting)

- m ∈ {2, 4}: same Evidence Bank (it holds the top 4 candidates), observation model refitted with `obs-model --m 2`.
- δ ∈ {0.05, 0.1, 0.2}.
- Utility matrix: each entry ±50 % (above).
- Deadline-aware fixed-rule baselines: each fixed rule (AlwaysThink, AlwaysShow, ProbeTopK, AskFastest,
  TextCollab) also runs in a variant that skips asks failing the same chance constraint CAVE-D uses
  (state cost model, same δ). Reported next to the plain variants; implemented before the freeze.
  Implementation (`DeadlineAware` in Sources/CaveCore/Baselines.swift, spec field `deadline_aware`): the
  rule decides as usual; its asks are taken in the rule's order and each is kept only if the group kept so
  far, including it, satisfies now + E[makespan] + z·sd ≤ deadline with the asker's state cost model and
  z = Φ⁻¹(1 − δ), exactly CAVE-D's group test; if none is kept the query commits the rule's fallback.
  Configs name them `<rule>_dl`; they run wherever the plain rule runs (e2_main, e3_concurrency,
  e5_unseen_load, e5_unseen_network). AskFastest also runs in e2_main and e5_unseen_network next to the
  other fixed rules. `report e2` lists each pair in `deadline_aware.csv`; caved − text_dl is reported as a
  secondary comparison outside the Holm family.

### Second model family (Replay replication of E2)

Purpose: show that the E2 conclusions do not depend on Qwen3-VL. The same episodes, crops, labels,
prompts and policies are used; only the models change.

- Family: FastVLM (Apple). Same device roles as Qwen3-VL (largest on the Mac, middle on iPad and
  iPhone Air, smallest on the mini): Mac: FastVLM-7B; iPad Air and iPhone Air: FastVLM-1.5B;
  iPhone 13 mini: FastVLM-0.5B. Every device runs a VLM, so the world, askers and ask types are
  exactly those of the Qwen run; only the models change.
- Weights: Apple's released checkpoints (`apple/FastVLM-{0.5B,1.5B,7B}`, revision recorded) converted
  with mlx-vlm (version recorded) and quantised to 4 bits, group size 64, the same precision as
  Qwen3-VL. Apple's own MLX builds hold only the language model (the vision encoder ships as a
  Core ML package), so mlx-swift-lm cannot load them.
- Why this family: it is the only family supported by the pinned MLX whose sizes fit all four devices
  with the same size ordering (Gemma 4 E2B needs 3.55 GB, Gemma 3 4B 3.0 GB, Ministral 3 3B 2.75 GB;
  the mini has about 2 GB for weights: Qwen3-VL-2B uses 1.73 GB with 0.33 GB left, G0 session 2;
  LFM2-VL and SmolVLM2 have no model larger than 3B for the Mac).
- Relation to Qwen: the FastVLM language models are Qwen2 (0.5B/1.5B/7B); the vision encoder
  (FastViTHD), the image tokens (crop padded to a square, 1024 × 1024, 256 tokens), the training data
  and the developer differ. Reported to address this: agreement of judgment errors between families on
  the same crops (Cohen's κ of correctness, dev and test), next to the agreement between sizes within
  each family.
- Data: Evidence Bank per FastVLM model on the Mac; per-device service times from a short timing
  session per device (E1 P1 protocol); observation model and α refitted on train/dev; E2 main grid in Replay.
- Reported: the H2a/H6 comparisons with the same tests; agreement in direction with the Qwen run is
  the replication criterion. No real-device E3–E7 runs with this family.
- Admission (dev split only, before any test-split result of either family), per model:
  (i) every judgment yields a first-token P(yes); (ii) AUROC of P(yes) on dev T judgments ≥ 0.70;
  (iii) 200/200 in the G0 memory test on its device.
- Fallback, decided now: if FastVLM-0.5B fails (ii) or (iii), the mini runs FastVLM-1.5B, the iPads'
  model (about 1.0 GB at 4 bits). If FastVLM-1.5B or 7B fails, the second family is LFM2-VL on all
  four devices (Mac, iPad, iPhone Air: 3B; mini: 1.6B).
- Licence: Apple Machine Learning Research Model licence (research use only); weights are not
  redistributed, only their names and SHA-256.
- Fixed before gate G2 (2026-12-20).

### Scale-out (Replay, appendix; registered 2026-11-26, before G1)

Purpose: show how CAVE-D behaves with more devices than the four of the testbed. Not a hypothesis
test, outside the Holm family, never used to choose the main setting.

- Bound: evidence comes from cameras, so at most one device per camera has real evidence. Run on
  WildTrack, the dataset of E2, with N = 4, 5, 6, 7 devices. No larger N is simulated: its evidence
  would have to be generated by the observation model.
- Added devices are copies of measured devices: N = 5 adds a second iPhone Air (Qwen3-VL-4B), N = 6 a
  second iPad Air (4B), N = 7 a second iPhone 13 mini (2B). A copy uses its original's E1 service and
  thermal profiles with its own random stream. A link involving a copy uses the original's measured
  link; the link between a device and its own copy draws from that device's measured links to all
  other devices, pooled.
- Cameras: N = 4 is the E2 world. Each added device takes the highest-numbered camera of the device
  that holds the most cameras (ties: a device of the new device's type, then the lowest id). WildTrack:
  N = 5 moves camera 5 (iPhone Air → its copy), N = 6 camera 3 (iPad Air → its copy), N = 7 camera 1
  (Mac → mini copy); at N = 7 every device holds one camera.
- Evidence: the existing Evidence Bank, which holds every model's judgments on every camera's crops.
  No new inference.
- Isolated queries (E2 structure): all `e2_main` policies; askers are all N devices in turn;
  T_max = 5 s, λ = 0.2 per s, seeds 0–4, test split.
- Concurrent queries (E3 structure): all N devices ask, 0.2 queries per s each, so the total load
  grows with N; info none / piggyback / oracle; `e3_concurrency` policies; same T_max, λ and seeds.
- Check: at N = 4 both parts reproduce the matching `e2_main` and `e3_concurrency` cells exactly.
- Reported per N: net value and regret of each policy; CAVE-D − best fixed rule with the paired
  cluster bootstrap CI; asks and devices contacted per query; timeout rate; share of the none→oracle
  gap recovered by piggybacked state (the H3 measure); load on the busiest device. Descriptive
  criterion: CAVE-D − best fixed rule has the same sign at every N as at N = 4.
- Family: Qwen3-VL only.
- Decision overhead (E7 appendix): `decide()` on synthetic worlds with C = 7, 16, 32, 64, 128
  cameras, one per device, devices cycling through the four measured profiles, with WildTrack's
  fitted observation and cost models (only the camera count is synthetic). 1 000 calls per C from
  beliefs of random test episodes; median and p95 time per call and peak memory, on the iPhone 13
  mini and the Mac, for `caved` and `caved_restricted`.
- Stated as limitations: four physical devices; copies share their original's profiles; Wi-Fi
  airtime contention with more devices on one access point is not measured (links measured with four).
- Implementation: after the last E1 session (nothing is compiled on the Mac and no app build is
  installed while E1 runs) and before the freeze tag; config `configs/e2_scale.json`.

### Exclusion rules

As implemented in `cave_analysis/sanity.py` at the frozen commit: crash or termination,
timeouts unrelated to the policy above 5 %, or a device not thermally nominal at the start.
