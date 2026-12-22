# Exploratory analyses X3–X7: design

Written 2026-12-22, before any X3–X7 input was built or result computed. Reason: feedback on the
paper draft. **Every analysis here is post hoc and exploratory.** All of them use the WildTrack
test split after its confirmatory results were known.

## Rules

1. B1–B3, the registered q* and every existing config, input, result and number stay as they are.
   New work uses new names (`x3_*` … `x7_*`), new scripts and new folders.
2. The grids, criteria and contrasts below are fixed now. A later change is recorded here with its date
   and what had been seen.
3. Every run listed here is reported, whatever it shows. A result that contradicts the paper changes the paper.
4. No p-values and no multiplicity correction. Intervals are descriptive 95 % intervals.
5. In the paper these results are labelled exploratory and are never mixed with the confirmatory table.

## Common settings (X3–X5)

Track C machinery, isolated queries, 600 test episodes, 4 askers, seeds 0–4, T_max 5 s, μ = 0, λ 0.005 and
0.05 (the two λ of X1). Policies: `reference`, `caved`, `caved_bytes` and the nine other fixed rules and
deadline-aware variants of `v2_trackC_q0.95` (ablations and the tokens / homog / static variants are left out).
On the first 60 test episodes of the existing q 0.95 run this smaller grid reproduces the old rows exactly
(62 400 rows, checked 2026-12-22). Simulator binary: SHA-256 6d45fd007d83…, the one of E6 and X1, not rebuilt.
Observation model refitted per judge by the registered procedure (train counts, η = 2, α on dev, grid 0.2–1.0).
Intervals: paired cluster bootstrap, 84 clusters, B = 10 000 (`v2.compare`).

**Asking pays** for a policy in a cell if the 95 % interval of (policy − no-ask) lies above 0. It is reported
separately for `caved`, `reference` and the best fixed rule (highest mean net in that cell, as in X1).

## X3: a perfect judge that only knows the description

Question: does the threshold survive if the perfect judge says yes to everyone who matches the text?
Replaced answers are yes ⇔ the human labels of the crop's identity match every attribute of the query.
Same replacement draws as Track C. q ∈ {0.5, 0.75, 0.9, 0.95, 0.99, 1}. Six runs.
Reported: the X1 table, its smallest paying q per policy, and the difference to X1 in words.

## X4: true-positive and false-positive rate varied separately

Synthetic judge on the real top-4 crops, identity truth: yes with probability TPR on the target and FPR on
every other crop. One fixed uniform draw per (episode, camera, rank, model), so the yes sets are nested in
both rates. TPR ∈ {0.80, 0.90, 0.985} (0.80 is the leaderboard's operating point, 0.985 the rate at q 0.95);
FPR ∈ {0.005, 0.01, 0.02, 0.05, 0.10}. Fifteen runs.
Reported: per TPR and policy, the largest FPR at which asking pays. Limit: errors are independent across
crops, unlike those of a real model.

## X5: the threshold under other utilities

Each non-zero T1 entry ×1.5 and ×0.5 (the twelve registered sensitivity variants) at q ∈ {0.9, 0.95, 0.99}.
Thirty-six runs; q = 1 comes from the existing `v2_sens_C1_u_*` runs, the base case from X1. No-ask is the
prior-optimal action under the variant's own utilities. Observation models are those of Track C (they do not
depend on the utilities).
Reported: per variant and policy, the smallest q at which asking pays.

## X6: live device state under load

Track C q = 1, concurrent queries, the four registered asker sets, rates 0.02, 0.05, 0.1, 0.2, 0.3 and 0.5 per
second per asker (0.02 and 0.05 are new, for light load), λ 0.005 and 0.05, information none / piggyback /
oracle. Policies `caved` and `caved_static` (offline latency profile). Three contrasts per cell:
piggyback − none, oracle − none (`caved`), and `caved` piggyback − `caved_static` piggyback. Paired by seed and
query, clusters = the episode's cluster, B = 2 000. One run. The `caved` cells at λ 0.05 and rates 0.1–0.5 must
reproduce `v2_e3_trackC`.
Reported: the full table and the cells whose interval excludes 0, in either direction. 48 cells × 3 contrasts
are looked at, so single cells prove little.

## X7: the retrieval score as a judge

The MobileCLIP-S2 text–image similarity (`relevance.jsonl`) used as the score of a judge on the same top-4
crops, with the leaderboard's metrics and bootstrap (`judges.evaluate`). Caveat: this score also chose the
top-4 crops, so its rank within them is conditioned on selection. Also reported for every existing judge: FPR
at TPR ≥ 0.80, 0.90, 0.95 and 0.985, and TPR at FPR ≤ 0.02.
