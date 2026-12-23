# Experiments

What the paper runs, where, from which config, and which report produces its tables. The plan was
pre-registered (docs/records/prereg.md; summary in docs/records/prereg_summary.md); every later change
is in docs/records/deviations.md. Results are summarised in docs/RESULTS.md.

## The task

An *episode* is a text query about a person ("blue upper body, backpack") at one WildTrack frame. Seven
cameras belong to four devices. The device that receives the query (the *asker*) must commit one action:
dispatch to one of K = 8 ground zones, escalate, or do nothing. Before committing it may ask other
devices about their cameras, in three modes:

- *think* (T): the camera's owner runs its own vision-language model on the top m = 4 candidate crops and
  replies with yes/no answers;
- *show* (S): the owner sends k = 2 crops and the asker judges them with its own model;
- *probe* (P): the owner returns per-zone relevance scores; no model runs.

Every query has a deadline T_max. A policy is scored by the net value of its query,

$$\text{net} = U(a, y) - \lambda \cdot t - \mu \cdot \text{bytes},$$

where $U(a, y)$ is the utility of action $a$ when the truth is $y$ (the T1 matrix: correct dispatch +1,
wrong zone −0.3, dispatch when the target is absent −0.3, escalate +0.3 if present and −0.2 if absent,
miss −1, correct no-action 0), $t$ is the query completion time in seconds, $\lambda$ the price of a
second and $\mu$ the price of a byte ($\mu = 0$ throughout). Regret is the reference policy's net value
minus the policy's.

## Overview

| Experiment | Where | Config or generator | Report |
|---|---|---|---|
| Track R, real judges | Replay | `configs/v2_trackR.json` | `cave_analysis v2-report`, `report e2` |
| Track C, controlled evidence quality q ∈ {0.5, 0.75, 0.9, 1} | Replay | `configs/v2_trackC_q{0.5,0.75,0.9,1}.json` | `v2-report`, `report e2` |
| Concurrency (Track C q = 1, Track R) | Replay | `configs/v2_e3_trackC.json`, `v2_e3_trackR.json` | `v2-report` (B3), `report e3` |
| Scale-out to 5–7 devices | Replay | `configs/e2_scale.json` (Track R), `v2_scale_trackC.json` | `report scale` |
| Judge leaderboard | Mac | `scripts/run_bank.sh` (test-split banks) | `cave_analysis judges` |
| Track R decomposition | analysis | | `scripts/v2_decomposition.py` |
| Sensitivity | Replay | `configs/v2_sens_{R,C1}_*.json` (30) | `scripts/v2_sensitivity.py` |
| Device 3 service-time what-if | Replay | `configs/v2_sens_{C1,E3C}_mini_fast_*.json` | `v2_sensitivity.py`, `v2.b3` |
| X1, threshold location (q 0.95, 0.99) | Replay | `configs/v2_trackC_q0.95.json`, `q0.99.json` | `scripts/v2_x1_threshold.py` |
| X2, scale-out at λ 0.005 / 0.05 (descriptive, added in v1.1) | Replay | `configs/x2_scale_trackC.json` | `report scale`, `scripts/paper_figures_appendix.py` |
| X3, perfect judge that knows only the description (exploratory) | Replay | `configs/x3_attr_q*.json` (6) | `scripts/x_report.py x3` |
| X4, true-positive and false-positive rate apart (exploratory) | Replay | `configs/x4_t*_f*.json` (15) | `scripts/x_report.py x4` |
| X5, the threshold under other utilities (exploratory) | Replay | `configs/x5_u_*.json` (36) | `scripts/x_report.py x5` |
| X6, live device state under load (exploratory) | Replay | `configs/x6_state_trackC.json` | `scripts/x_report.py x6` |
| X7, judges at other operating points (exploratory) | analysis | | `scripts/x_report.py x7` |
| Fusing probabilities instead of answers (exploratory, dev split) | analysis | | `scripts/x_fusion.py` |
| Follow-up numbers: intervals by person, λ 0.02, late answers, P(yes) on the devices (post hoc) | analysis | | `scripts/x_review.py` |
| Crop size assumed by the policies (post hoc) | Replay | written by the script | `scripts/x_crop_size.py` |
| E1, device measurements | devices | `cave_analysis schedules e1p1 … e1local` | `report e1` |
| E6, closed loop and simulator fidelity | devices + Replay | `schedules e6`, `validate-config` | `report e6`, `scripts/v2_e6_queue.py` |
| E7, decision overhead | devices, Mac | any E6 session; `cave-replay decide-beliefs`, `bench-decide` | `report e7` |

All Replay configs are written by `scripts/make_v2_configs.py` from `configs/e2_main.json`,
`e3_concurrency.json` and `e2_scale.json` (rerunning it reproduces them byte for byte). `make paper`
recomputes every report from the released data; `make replay-all` re-runs every simulation.

## Benchmark tracks

**Track R** uses each camera owner's real judgments from the Evidence Bank. **Track C** replaces each
top-4 judgment, with probability q, by a perfect identity judge (yes exactly when the crop shows the
target); the replaced sets are nested in q, and the observation model is refitted for each q. Probes,
descriptions and synthesis answers are the same in both tracks, so the two text policies run in Track R
only. Grids: λ ∈ {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8} per second; T_max 3, 5, 8, 10 s in Track R
and at q = 1, 5 s elsewhere; seeds 0–4; each device asks in turn; test split. Policies:
docs/BASELINES.md.

## Confirmatory questions

| Question | Cell | Holds if |
|---|---|---|
| B1 | Track R, T_max 5 s, every λ: CAVE-D minus no-ask, minus `caved_bytes`, minus `caved_tokens` | every 95 % interval inside [−0.02, +0.02] |
| B2a | Track C q = 1, T_max 5 s, λ ∈ {0.005, 0.05}: CAVE-D minus `caved_bytes` > 0 | Holm-adjusted one-sided p < 0.05 at both λ |
| B2b | as B2a with `caved_tokens` | as B2a |
| B3 | Track C q = 1, four askers, 0.2 queries per second each, λ 0.05: share of the none-to-oracle gap recovered by piggybacked state | at least 50 %; not evaluable if the gap's interval includes 0 |

Confidence intervals come from a paired cluster bootstrap (clusters are identity-by-time blocks;
10 000 resamples for the comparisons; seed-level bootstrap for B3).

## Concurrency and scale-out

In the concurrent runs one to four devices ask at once (Poisson arrivals at 0.1–0.5 queries per second
per asker over one simulated hour), under three information conditions: *none* (an asker sees only its
own completion times), *piggyback* (10 bytes of device state on every reply) and *oracle* (true queue
states). Scale-out adds copies of measured devices (N = 5: a second iPhone Air, N = 6: a second iPad
Air, N = 7: a second iPhone 13 mini) and moves cameras to them by a registered rule; the criterion is
that CAVE-D minus the best fixed rule keeps its N = 4 sign at every N.

## Device experiments

The four devices are 0 Mac with M1 Pro (Qwen3-VL-8B), 1 iPad Air (4B), 2 iPhone Air (4B) and 3 iPhone
13 mini (2B), on one home Wi-Fi network, at room temperature, with the phones and the iPad on wall
chargers except in the battery burn sessions.

**E1 (device measurements, 28 sessions).** Placement (think versus show on every device pair, also with
the responder's uplink shaped to 20 and 5 Mbit/s), local load (background load 0, 0.3, 0.6 on the iPad
and the iPhone Air), herding (one to three askers using "ask the fastest device" at per-asker loads
0.15, 0.3, 0.45), thermal drift (all devices on battery for 10 minutes, three repetitions) and local
service times per model family. These sessions also give the cost model (`cave_analysis cost-model`)
that drives the simulator.

| Hypothesis | Statement |
|---|---|
| H1a | In at least 3 of the 12 remote device pairs the faster mode is show, the opposite of a byte cost model |
| H1b | At local utilisation 0.6 a remote ask has a lower median completion time than a local one |
| H1c | With 3 askers using "ask the fastest device", the 95th-percentile completion time is at least twice the single-asker value |
| H1d | After 10 minutes of continuous inference, per-crop time is at least 1.15 times that of the first 2 minutes |

**E6 (closed loop, 24 sessions).** Four policies that ask in every query (`always_think`, `always_show`,
`fastest`, `text`), at 0.05, 0.15 and 0.3 queries per second per asker, 20 minutes each, on two days,
with T_max 5 s. Each session is then replayed in the simulator with the same schedule and seed
(`validate-config`). Acceptance: in every session the median relative error of the simulated query
completion time is at most 10 %. Also reported: the 95th-percentile error and whether the real and
simulated rankings by mean completion time and by timeout rate agree. E6 was re-run in full after two
device-side fixes; earlier attempts are excluded (docs/records/exclusions.md).

**E7 (decision overhead).** Time per decide() call on every device, from the E6 logs, and the share of
piggybacked state in reply bytes. In an appendix, decide() time and peak memory against the number of
cameras (7 to 128, synthetic worlds) on the Mac and on device 3.

## Session protocol on the devices

1. Name the session `YYYYMMDD-E<exp>-<condition>-<rep>` (done by `schedules`) and add a row to
   `docs/records/run_log.csv`.
2. Keep the devices in fixed positions about 3 m from the router; unplug every USB cable from the Mac
   (a cabled device talks to the Mac over USB instead of Wi-Fi; `sanity` warns when an RTT is below 2 ms).
3. Start only after every device has been thermally nominal for at least 10 minutes, and pause at least
   30 minutes after a session longer than an hour. `scripts/run_queue.py` enforces both.
4. Install the Release build of one clean commit on every device (`scripts/install_app.sh`, never
   Xcode's Debug Run, where the decision code is many times slower) and check with
   `cave-controller status` that all devices report the same build and model hashes.
5. After the session: `cave_analysis ingest`, `cave_analysis sanity`, back up the logs.

A session is excluded only under the registered rules in `analysis/cave_analysis/sanity.py` (crash or
termination, more than 5 % timeouts unrelated to the policy, not nominal at the start) and is then
re-run under the same condition.
