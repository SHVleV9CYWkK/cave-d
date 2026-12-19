# Dataset preparation

What was built from the raw datasets, with the checks that were run on it. Commands are in
docs/PIPELINE.md. Only WildTrack-derived files are released; the MultiviewX rows are given because the
MultiviewX feasibility check is one of the reasons for pre-registration version 2.

## Calibration, zones, images

| | WildTrack | MultiviewX |
|---|---|---|
| Cameras / frames | 7 / 400 | 6 / 400 |
| Median reprojection error per camera (px, 1920 × 1080) | 6.9, 5.3, 8.8, 11.1, 9.5, 2.4, 11.9 | 14.3, 8.5, 8.6, 7.2, 6.3, 5.9 |
| Ground zones (K searched in 6–8) | K = 8; every zone seen by 2–6 cameras | K = 8; every zone seen by 3–6 cameras |
| Images | 2 800 | 2 400 |

## Candidates

All experiments use ground-truth person boxes as candidates (deviations.md, 2026-12-13). Apple Vision
detection on the full frame found too few people to serve as the main candidate source:

| | WildTrack | MultiviewX |
|---|---|---|
| Apple Vision, full frame: candidates | 9 716 (3.5 per view) | 1 360 (0.6 per view) |
| Recall against ground-truth boxes (IoU ≥ 0.5) | 17.8 % (per camera 4.6–36.2 %) | 1.3 % (per camera 0.4–3.0 %) |
| Tiled detection, best tiling tried (20 frames) | 55.9 % | 49.3 % |
| Ground-truth boxes: candidates | 41 499 (median 14 per view), 313 identities | 75 531 (median 33 per view), 350 identities |
| Mean crop size (224 × 448 JPEG, quality 85, ground-truth boxes) | 11.8 kB | 14.2 kB |

A crop is the box enlarged by 10 %, letterboxed to 224 × 448 pixels. Ground-truth boxes include
occluded and truncated people, so the recalls are lower bounds.

## Identity labels

Two annotators labelled four attributes (upper-body colour, lower-body colour, bag, hat) once per
identity, independently, from contact sheets of up to 8 crops (docs/ANNOTATION.md). Disagreements were
decided by both annotators together on a page that hides who chose which value.

WildTrack agreement (313 identities):

| Attribute | Cohen's κ | Raw agreement | `unknown` A / B |
|---|---|---|---|
| upper | 0.70 | 78.3 % | 19 / 35 |
| lower | 0.77 | 84.0 % | 16 / 31 |
| bag | 0.71 | 81.8 % | 21 / 27 |
| hat | 0.40 | 94.2 % | 7 / 11 |

Cohen's κ for hat is low because almost nobody wears a hat, so chance agreement is high. There were
193 disagreements over 150 identities, 77 of them between a value and `unknown`. In adjudication the
final value was annotator A's in 114 cases and annotator B's in 79; 26 ended as `unknown`. Merged
labels, `unknown` counts: upper 26, lower 21, bag 19, hat 5.

| Attribute | Merged WildTrack label counts |
|---|---|
| upper | black 160, blue 42, gray 32, brown 17, green 16, red 9, white 5, beige 3, purple 3 |
| lower | blue 157, black 71, gray 25, beige 24, brown 6, white 5, green 1, purple 1, red 1, yellow 1 |
| bag | backpack 179, shoulder bag 74, none 29, handbag 12 |
| hat | no 297, yes 11 |

MultiviewX agreement (350 identities): Cohen's κ / raw agreement upper 0.68 / 71.7 %, lower
0.63 / 67.7 %, bag 0.71 / 98.3 %, hat 0.86 / 96.3 %.

## Episodes

WildTrack (seed 0): train 1 400 episodes in 472 clusters, dev 400 in 83, test 600 in 84. A cluster is an
identity within a time block; it is the resampling unit of every bootstrap. In every split a quarter of
the episodes have an absent target, and the share of episodes with 0, 1 and 2 or more distractors
(other people in the frame who match the description) is equal.

## Embeddings, relevance, world

- Embeddings: MobileCLIP-S2 (datacompdr), 41 499 crops and 165 query texts. Not released; the
  relevance scores computed from them are (recompute with `cave_analysis embed`).
- Relevance: probe threshold τ_P = 150 (quantised score), probe F1 on train 0.198.
- World: Mac (Qwen3-VL-8B) cameras 0 and 1; iPad Air (4B) 2 and 3; iPhone Air (4B) 4 and 5;
  iPhone 13 mini (2B) 6; m = 4 crops per T ask, k = 2 per S ask, K = 8 zones.
- Device packs: 16 258 / 8 881 / 12 730 / 3 630 candidates on devices 0 / 1 / 2 / 3.

## Evidence Banks

Every model judged the same items with prompt `p1`. The Qwen3-VL banks cover all splits (62 220
judgments: train 36 007, dev 10 688, test 15 525); the other families cover dev and test.

| Bank | Model | Judgments | Model identity | Median per judgment (Mac) | Unsure |
|---|---|---|---|---|---|
| bank_2 | Qwen3-VL-2B | 62 220 | 1f45c1454703 | 354 ms | 0 |
| bank_4 | Qwen3-VL-4B | 62 220 | 0127e81265ac | 650 ms | 146 |
| bank_8 | Qwen3-VL-8B | 62 220 | 3ccd239acb7e | 1 135 ms | 67 |

The test-split banks of LFM2.5-VL-1.6B / 3B and FastVLM-0.5B / 1.5B / 7B, used for the judge
leaderboard, are described in v2_runs.md §5.

Text baseline: `descriptions_{2,4,8}` hold 4 678 descriptions each (test crops, one set for all three
models; 31 / 45 / 0 reach the 40-token cap); `synth_{2,4,8}` hold 600 synthesised answers each (all test
episodes). The 2B gives 38 unparseable synthesis answers, the 4B and 8B none.

## Second-family admission (dev split only)

| Model | AUROC of P(yes) (threshold 0.70) | "yes" for matching / non-matching crops | Admitted |
|---|---|---|---|
| FastVLM-0.5B | 0.686 | 40 % / 17 % | no |
| FastVLM-1.5B | 0.693 | 79 % / 51 % | no |
| LFM2.5-VL-1.6B | 0.780 | 86 % / 46 % | yes (criteria i, ii) |
| LFM2.5-VL-3B | 0.846 | 92 % / 50 % | yes (criteria i, ii) |
| Qwen3-VL-2B (reference) | 0.808 | 96 % / 68 % | |

Truth here is attribute based: a crop matches when its identity has every queried attribute. The
second-family replication was later withdrawn (pre-registration version 2), so this admission result
is reported but not used.

## Observation model (WildTrack, Qwen3-VL)

49 keys (7 cameras × probe, and T and S for each model), minimum train count 1 400, "unsure" rates
0 / 0.23 % / 0.11 %. The fusion temperature α was fitted at 0.20, the lowest value of the registered
grid (0.2–1.0): the dev mean log posterior of the truth falls from −2.194 at α = 0.2 to −2.591 at
α = 1.0, and the prior alone gives −2.210. The evidence carries little zone information: probes flag
several zones in 97–98 % of episodes, T asks in 60–75 %, and the target is among a camera's top 4
candidates in 43 % of the dev views where it is visible.

## Dev-split checks behind pre-registration version 2

These checks used train and dev only; their decision rules were written down before each was run.
Their scripts were exploratory and are not released; the outcomes are summarised here and in
prereg.md §1.

- Decision value: with the T1 utility matrix, all seven T asks obtained free of time cost gain
  +0.000 per query over not asking with the real judges, against +0.431 for a perfect identity judge.
  One remote 4-crop T ask costs about 0.10–0.15 in time at λ = 0.05.
- Fusing probabilities instead of answers (dev only, exploratory, 2026-12-16; not adopted). The
  registered observation model turns each T judgment into a yes/no answer before fusion. A variant
  kept the judge's probability of "yes", P(yes), and used a structured soft likelihood per camera:

  $$L(z) = (1 - q_c) + q_c \cdot \frac{1}{|C_z|} \sum_{i \in C_z} \frac{f_1(p_i)}{f_0(p_i)}, \qquad L(\text{absent}) = 1,$$

  where $C_z$ is the set of the camera's candidates in zone $z$, $p_i$ is the P(yes) of candidate $i$,
  $f_1$ and $f_0$ are the densities of P(yes) for target and non-target crops (logit histograms fitted
  on train, per model), and $q_c$ is the train rate at which the target is among the camera's
  candidates. Its fitted tempering exponent $\alpha$ was 1.15, so the model is roughly calibrated.
  With all seven T asks obtained free of time cost (T1 utility matrix):

  | Evidence | Gain per query over not asking | Dev log posterior of the truth | Zone accuracy |
  |---|---|---|---|
  | Registered model (yes/no answers, $\alpha$ = 0.2) | +0.000 | −2.180 | 27.8 % |
  | Structured soft likelihood (P(yes), $\alpha$ = 1.15) | +0.012 | −1.982 | 35.5 % |
  | Perfect identity judge, same retrieval (ceiling) | +0.431 | −0.620 | 88.5 % |

  The prior alone gives a log posterior of −2.210 and a zone accuracy of 25.0 %. (The log-posterior
  and accuracy columns come from a comparison with the tempering exponent cross-fitted over two halves
  of the dev clusters, so the registered row's exponent there is 0.15.) Using probabilities helps a
  little, but the gain stays far below the ceiling and below the time cost of a single remote ask, so
  the conclusion that asking does not pay with the real judges does not depend on fusing answers
  rather than probabilities. The Evidence Banks store P(yes) for every judgment, so probability-based
  fusion can be evaluated on the benchmark directly.
- Judge quality needed (synthetic judge, unique-or-absent episodes): a single T ask pays at λ = 0.05
  only if the false-positive rate is about 0.02 or less; the best real judges had 0.27 (plain answer).
- Screening of easier task variants (unique descriptions, coarser zones, two candidates per ask, a
  soft observation model, and their 16 combinations): no combination met the rule (best single T ask
  gains more than its time cost at λ = 0.05). A fifth variant (merged colour classes) was ruled out
  from the annotations alone.
- MultiviewX feasibility (Qwen3-VL-4B, unique-or-absent dev episodes): false-positive rate 0.114 at
  the smallest P(yes) threshold with true-positive rate at least 0.80; the rule said no-go above 0.10.
- λ window (MultiviewX and WildTrack dev): no λ where CAVE-D beats both not asking and the best fixed
  rule; the rule said reposition. A defect found afterwards (an over-confident cross-fitted observation
  model) does not change this outcome: even a calibrated model with every ask free adds at most about
  +0.02 per query on MultiviewX.
- Evidence-quality frontier (dev, Replay): replacing a share q of the top-4 judgments by a perfect
  identity judge, asking pays only at q = 1 (CAVE-D − bytes cost model +0.098 at λ 0.005 and +0.101 at
  λ 0.05). This motivated Track C and its q grid.
