# Pre-registration version 2: summary

This is a reader's summary of `prereg.md`, version 2 (tag `prereg-v2`, frozen 2026-12-16). Where the
two differ, `prereg.md` applies. Section numbers in brackets refer to `prereg.md`.

## Why there is a version 2 (§1)

Version 1 (frozen 2026-12-13) asked whether a decision-aware policy, CAVE-D, beats policies that price
evidence by bytes or tokens. Checks on the train and dev splits, each with a decision rule fixed in
advance (data_prep.md), showed that this question cannot be answered with today's on-device judges:
with real vision-language judgments no cost model changes a decision, because the evidence is not worth
the time it takes to collect. Version 2 therefore turns the work into a benchmark and measurement study
and registers new questions before the test split was used. At the freeze no replay bank, Replay run,
report or statistic existed on the test split.

## What stays from version 1 (§2)

The E1 device measurements and their results; the E1 cost model; the task (WildTrack, the T1 utility
matrix, K = 8 zones, m = 4 crops per think ask, k = 2 crops per show ask, δ = 0.1, prompt `p1`,
ground-truth-box candidates, episodes and splits, probe threshold τ_P = 150); the observation-model
procedure.

Three ask modes recur below. In a *think* ask (T) the device that owns a camera runs its own model on
that camera's top m candidate crops and returns yes/no answers. In a *show* ask (S) the owner sends k
crops to the asker, which judges them itself. A *probe* (P) returns a cheap relevance score per zone
with no model inference.

## Two benchmark tracks (§4)

Both tracks share episodes, candidates, probes, text answers, the device testbed, the cost model and
the policies. They differ only in the top-4 judgments.

- **Track R (real judges).** The judgments of each camera owner's model from the Evidence Bank
  (Qwen3-VL-8B on the Mac, 4B on the iPad Air and iPhone Air, 2B on the iPhone 13 mini).
- **Track C (controlled evidence quality).** With probability q each top-4 judgment is replaced by a
  perfect identity judge (yes exactly when the crop shows the episode's target). The draw is fixed
  per episode, camera, rank and model, so the replaced sets are nested in q. For each q the observation
  model is refitted by the registered procedure. Registered grid: q ∈ {0.5, 0.75, 0.9, 1.0}; q = 0 is
  Track R.

## Grids and policies (§5)

- Cost of time λ (utility per second): 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8. The grid of
  version 1 started at 0.05; it was extended downwards because on dev even a perfect judge's single ask
  was marginal at 0.05.
- Deadline T_max: 3, 5, 8, 10 s in Track R; 5 s in Track C (also 3, 8, 10 s at q = 1).
- Seeds 0–4; each of the four devices asks in turn; test split.
- Policies: all policies of `configs/e2_main.json` (docs/BASELINES.md) plus *no-ask*, which commits
  the action that is best under the prior without asking.
- Concurrency: one to four askers (device sets {1}, {1, 2}, {1, 2, 3}, {0, 1, 2, 3}), Poisson arrivals at
  0.1, 0.2, 0.3 and 0.5 queries per second per asker over one simulated hour, with three information
  conditions (none, piggybacked state, oracle), at λ 0.05 in Track C q = 1 and at λ 0.05 and 0.2 in
  Track R.

The quantity compared everywhere is the net value of a query,

$$\text{net} = U - \lambda \cdot t - \mu \cdot \text{bytes},$$

where $U$ is the utility of the committed action under the T1 matrix, $t$ the query completion time in
seconds and $\mu$ a price per byte ($\mu = 0$ in all registered runs).

## Confirmatory questions (§6)

Differences are paired over identical episodes and seeds, with 95 % cluster-bootstrap confidence
intervals (clusters are identity-by-time blocks). B2a and B2b form one Holm family of four one-sided
tests.

| Question | Test | Holds if |
|---|---|---|
| B1: with real judges, does any cost model matter? | Track R, T_max 5 s, every λ: CAVE-D minus no-ask, minus the bytes cost model, minus the tokens cost model | every interval lies inside [−0.02, +0.02] |
| B2a: with perfect evidence, does the bytes cost model lose? | Track C q = 1, T_max 5 s, λ ∈ {0.005, 0.05}: CAVE-D minus the bytes cost model > 0 | Holm-adjusted one-sided p < 0.05 at both λ |
| B2b: the same for the tokens cost model | as B2a | as B2a |
| B3: under concurrency, how much of the gap between no state sharing and oracle state does piggybacked state recover? | Track C q = 1, four askers, 0.2 queries per second each, λ 0.05, CAVE-D | point estimate at least 50 %; not evaluable if the gap's interval includes 0 |

## Descriptive results (§6)

Reported with confidence intervals and no decision attached: the evidence-quality threshold q\* (the
smallest q at which CAVE-D gains over no-ask with an interval above 0, at λ 0.005 and 0.05); every
policy's net value, regret, asks, completion time, timeouts and bytes per track; a decomposition of
Track R into retrieval, judge error and utility scale; concurrency in Track R; scale-out to 5–7
devices; the decision overhead (E7); and sensitivity to m, δ, each utility entry (±50 %) and
deadline-aware fixed rules.

## Judge leaderboard (§7)

All judges see the same test crops and prompt: Qwen3-VL-2B/4B/8B, LFM2.5-VL-1.6B/3B, FastVLM-0.5B/1.5B,
and FastVLM-7B if its bank finished in time. Metrics: area under the ROC curve of P(yes), true- and
false-positive rates of the plain answer, the false-positive rate at the smallest threshold with
true-positive rate at least 0.80, the "unsure" rate and the time per judgment. Main subset:
unique-or-absent episodes. Reference line: a false-positive rate of 0.02, at which a single think ask
on a unique description pays at λ = 0.05 on dev.

## Closed loop on the devices, E6 (§8)

Four policies that ask in every query (always think, always show, ask the fastest device, free-text
collaboration) at 0.05, 0.15 and 0.3 queries per second per asker, 20 minutes each, on two days.
Acceptance: in every session the median relative error of the simulated query completion time is at
most 10 %. Also reported: the 95th-percentile error and whether the real and simulated policy
rankings (by mean completion time and by timeout rate) agree. No Replay setting may change after E6.

## What happened after the freeze

See v2_runs.md for every run and deviations.md for every change. Changes made after test-split
results existed: two device fixes before the E6 data with a full E6 re-run, the E6 ranking metric
brought back to the registered one, and three descriptive additions (sensitivity configs, the device 3
service-time what-if, and X1).
