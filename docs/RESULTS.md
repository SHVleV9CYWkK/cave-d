# Results summary

A readable summary of the results reported in the paper. Every number is copied from
`docs/records/v2_runs.md`, which also gives the commands, input hashes and run times. Differences are
"CAVE-D minus the named policy" in net value per query,

$$\text{net} = U - \lambda \cdot t - \mu \cdot \text{bytes} \quad (\mu = 0),$$

with paired 95 % cluster-bootstrap confidence intervals in brackets. All results use the WildTrack
test split (600 episodes, 84 clusters) unless stated otherwise.

## Device measurements (E1)

Twenty-seven sessions on the four devices (Mac with M1 Pro and Qwen3-VL-8B, iPad Air and iPhone Air
with 4B, iPhone 13 mini with 2B) tested four phenomena before the benchmark was built. All four held:

- **Placement reverses.** Sending crops to the asker (show, 2 crops) beat judging them on the owner
  (think, 4 crops) in 10 of the 12 remote device pairs on the unshaped network, the opposite of what a
  byte-based cost model predicts.
- **Load makes remote asks faster.** At local utilisation 0.6 the median local ask took 11.0 s on the
  iPad and 13.2 s on the iPhone Air, against 2.2 s and 4.3 s for the best remote device. Heat
  contributed: both askers reached thermal level 2 and their effective load reached about 1.0.
- **Herding.** With three askers using "ask the fastest device", the 95th-percentile completion time
  was 4.5, 2.9 and 1.2 times the single-asker value at per-asker loads 0.15, 0.3 and 0.45.
- **Thermal drift.** Per-crop time in the last two minutes of a 10-minute burn, relative to the first
  two: iPad 1.30, iPhone Air 1.33, iPhone 13 mini 2.11, Mac 1.01.

The E1 measurements also give the cost model that drives the simulator.

## Confirmatory questions (pre-registered)

| Question | Cell | Difference | 95 % CI | Holm p (one-sided) | Outcome |
|---|---|---|---|---|---|
| B1: real judges, any cost model matters? | Track R, T_max 5 s, every λ; minus no-ask, bytes, tokens | 0.000 (all 24) | [0.000, 0.000] | | holds (equivalence) |
| B2a: perfect evidence, bytes cost model loses? | Track C q = 1, λ 0.005 | +0.022 | [−0.022, +0.070] | 0.354 | does not hold |
| | Track C q = 1, λ 0.05 | +0.092 | [+0.075, +0.112] | < 0.001 | |
| B2b: same for tokens | same cells | identical to B2a | | | does not hold |
| B3: piggybacked state recovers ≥ 50 % of the none-to-oracle gap? | Track C q = 1, 4 askers, rate 0.2, λ 0.05 | share 1.027 | [0.31, 4.69] | | holds, weak evidence |

B1 holds because with real judges neither CAVE-D nor the reference ever asks in Track R: the evidence
is not worth the time. B2a and B2b fail only at λ 0.005; in the B2 cells the bytes and tokens cost
models make identical decisions. B3 is evaluable by its rule (the gap's interval excludes 0) but the gap
itself is tiny, 0.00056 per query, because CAVE-D asks about 0.27 rounds per query under concurrency.
B3 is also fragile: with device 3's faster service time measured in E6, the gap's interval crosses 0
and B3 becomes not evaluable (see "Sensitivity").

## Evidence-quality threshold

On the registered q grid, CAVE-D's gain over no-ask has an interval above 0 only at q = 1 for λ 0.005
(+0.158 [+0.078, +0.243]); at λ 0.05 no q qualifies. The descriptive extension X1 (added after the test
results) adds q 0.95 and 0.99:

| q | equivalent FPR / TPR | CAVE-D minus no-ask, λ 0.005 | CAVE-D minus no-ask, λ 0.05 |
|---|---|---|---|
| 0.9 | 0.048 / 0.978 | −0.007 [−0.018, +0.002] | 0 |
| 0.95 | 0.024 / 0.989 | +0.028 [−0.001, +0.062] | −0.006 [−0.010, −0.002] |
| 0.99 | 0.005 / 0.998 | +0.116 [+0.063, +0.172] | 0 |
| 1 | 0 / 1 | +0.158 [+0.078, +0.243] | +0.003 [−0.059, +0.071] |

The threshold at λ 0.005 therefore lies in (0.95, 0.99]: CAVE-D gains over not asking only once the
evidence is about as good as a judge with a false-positive rate of 0.02 or lower. The equivalent rates
assume a fraction q of perfect judgments mixed with each device model's plain answers. The curve is not
monotone in q; at q 0.95, λ 0.005, the bytes cost model beats CAVE-D (−0.052 [−0.106, −0.005]). It does
so again with a synthetic judge at a false-positive rate of 0.02 (X4 below). The fixed rule always_think beats CAVE-D at λ 0.005 from q 0.95 on
(−0.082, −0.070, −0.046).

## Judge leaderboard

Test split, top-4 crops of every camera, identity truth, unique-or-absent episodes (8 108 judgments
per model, none missing):

| Model | AUROC [CI] | Plain TPR / FPR | FPR at TPR ≥ 0.8 [CI] | Times the 0.02 line | Median ms (Mac) |
|---|---|---|---|---|---|
| Qwen3-VL-2B | 0.746 [0.698, 0.794] | 0.817 / 0.577 | 0.536 [0.366, 0.677] | 26.8 | 355 |
| Qwen3-VL-4B | 0.737 [0.686, 0.790] | 0.667 / 0.283 | 0.498 [0.374, 0.640] | 24.9 | 652 |
| Qwen3-VL-8B | 0.723 [0.674, 0.771] | 0.656 / 0.297 | 0.535 [0.389, 0.715] | 26.7 | 1130 |
| LFM2.5-VL-1.6B | 0.666 [0.622, 0.711] | 0.494 / 0.306 | 0.557 [0.480, 0.624] | 27.8 | 643 |
| LFM2.5-VL-3B | 0.744 [0.699, 0.787] | 0.717 / 0.391 | 0.527 [0.399, 0.656] | 26.3 | 1033 |
| FastVLM-0.5B | 0.612 [0.570, 0.654] | 0.056 / 0.075 | 0.625 [0.554, 0.679] | 31.2 | 550 |
| FastVLM-1.5B | 0.668 [0.622, 0.709] | 0.628 / 0.347 | 0.572 [0.463, 0.745] | 28.6 | 781 |
| FastVLM-7B (optional) | 0.739 [0.699, 0.776] | 0.861 / 0.581 | 0.419 [0.355, 0.568] | 20.9 | 2132 |

No judge comes near the reference line (false-positive rate 0.02): the best rate at true-positive rate
0.8 is 0.419 (FastVLM-7B), 21 times the line. Results on all episodes are in v2_runs.md §5.

## Track R decomposition

On the 450 present-target test episodes, the target is visible in 1 742 of 3 150 views and among the
top 4 candidates in 529 (30.4 % where visible). With real judges, all seven think asks obtained free
gain +0.000 over no-ask; a perfect identity judge would gain +0.345 [+0.258, +0.416].

## Simulator fidelity on the devices (E6)

E6 was re-run in full on build 8e94d1a after two device-side fixes; earlier attempts are excluded
(docs/records/deviations.md). In all 24 sessions the median relative error of the simulated query
completion time was 0.9–1.8 % (tolerance 10 %), so the registered acceptance criterion passed; the
95th-percentile error was 4.3–6.1 %.

The criterion tests less than it seems: nearly every query had a timed-out ask and ran to T_max = 5 s.
The simulator reproduces the number of timed-out asks per query (for example always_show 6.93 real /
6.94 simulated). Policy rankings by timeout rate agree; by mean completion time they do not, because
the devices commit 80–117 ms after T_max and the simulator omits this latency. (The ranking metric was
changed back to the registered one after the E6 data were seen.) In an exploratory per-ask comparison,
queue wait plus service on the owner had median 322 s real against 313 s simulated (Spearman 0.96), but
the error per device follows the cost profile: device 3 ran about 1.4 times faster than its E1 profile.

## Decision overhead (E7)

decide() per call of the four fixed rules that ran in the E6 sessions, median / 95th percentile: device 0 0.004 / 0.027 ms, device 1
0.005 / 0.021 ms, device 2 0.008 / 0.014 ms, device 3 0.014 / 0.204 ms. Piggybacked state is 0.04 % of
reply bytes overall. On the Mac with synthetic worlds, CAVE-D's decide() takes 0.399 ms (median) at 7
cameras and 1.391 ms at 128 cameras, with peak memory 4.5–6.4 MB.

## Sensitivity

Across m = 2, δ ∈ {0.05, 0.2} and each utility entry scaled by 0.5 or 1.5, the sign pattern of the main
Track C q = 1 run holds except where the variant removes or doubles the incentive to ask (hit ×0.5 or
escalate-present ×1.5 at λ 0.05). In Track R, CAVE-D asks nothing in every variant. With device 3's
service time scaled to its E6 measurement, CAVE-D's own results do not change when only the simulated
devices are faster; when its prior is also faster, B2a at λ 0.05 widens to +0.109 [+0.094, +0.126]; the
B2a verdicts hold in both variants, and B3 becomes not evaluable in both.

## Scale-out

With 5, 6 and 7 devices (copies of measured devices), CAVE-D minus the best fixed rule has the same
sign at every N as at N = 4, in both tracks and in every information condition of the concurrent part.

## Exploratory analyses X3 to X7

Added after all other results; the design was written down first (docs/records/exploratory_x3_x7.md). They change no
confirmatory result. "Pays" means that the 95 % interval of the gain over no-ask lies above 0. Full tables:
docs/records/v2_runs.md §11.

- **What the perfect judge knows (X3).** A perfect judge that accepts everyone who matches the description makes asking
  pay for no policy at any q (best fixed rule at q = 1: +0.044 [−0.025, +0.130]). The threshold above is that of a judge
  that recognises the target person.
- **The two error rates apart (X4).** At λ 0.005 asking pays up to a false-positive rate between 0.005 and 0.05, depending on
  the policy and the true-positive rate.
- **Other utilities (X5).** With each utility entry scaled by 0.5 or 1.5, the smallest q that pays stays between 0.9 and 1.
- **Live state under load (X6).** CAVE-D beats the offline latency profile in 42 of 48 cells. State shared in replies helps in 6
  and hurts in 12. One cause is that CAVE-D's uncertainty about an old queue report grows without a cap.
- **Operating points (X7).** At a true-positive rate of 0.985 the lowest false-positive rate of the eight judges is 0.856.
- **Registered check of the 0.02 line on test.** One free think ask at a false-positive rate of 0.02 gains +0.007
  [−0.006, +0.027] on unique-or-absent episodes and +0.048 [+0.011, +0.085] on all episodes.

## Follow-up numbers

Added last, from existing runs and logs (docs/records/v2_runs.md §13). They change no confirmatory result.

- **An intermediate price.** With a perfect judge at λ 0.02, CAVE-D gains +0.103 [+0.032, +0.176] over no-ask and +0.042
  [+0.013, +0.076] over the bytes cost model. `always_think` still leads by 0.025 [0.001, 0.046].
- **Why `always_think` leads when time is cheap.** It also asks devices that CAVE-D skips as likely to be late; 29 % of the Mac's
  answers still arrive in time. With CAVE-D's deadline check the rule earns 0.336, CAVE-D 0.333.
- **Intervals by person.** Resampling the 49 people behind the 84 test clusters changes the verdict of none of 60 comparisons.
- **Crop size.** A two-crop reply is about 25 KB. The policies plan with 30 000 bytes per crop. With the measured mean the bytes cost
  model behaves exactly as before.
- **Fusing probabilities (dev split).** Gain over no-ask +0.012 [−0.025, +0.053], against +0.431 [+0.322, +0.500] for a perfect judge.
