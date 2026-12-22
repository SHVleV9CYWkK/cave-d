# Pipeline: from the raw dataset to the paper's tables

Run every command from the repository root. Shorthands: the Makefile exports `PYTHONPATH=analysis`;
`CA=".venv/bin/python -m cave_analysis"`; `BANK` is the Release binary of `cave-bank` (built with
Xcode, see README); `D=data/wildtrack`.

There are three entry points, from cheapest to most expensive:

1. **Reproduce the tables from the released results** (`make data paper`): about 30 minutes.
2. **Re-run every simulation from the released inputs** (`make data replay-all paper`): about 20 hours.
3. **Rebuild the inputs from the raw dataset and re-run everything**, including the Evidence Banks
   (several days of Mac time) and, for the device experiments, the four Apple devices. The sections
   below describe this path.

## 0. Environment

```bash
make venv build        # analysis dependencies; cave-replay and cave-controller
make test              # Swift and Python tests
make smoke             # synthetic end-to-end run, no datasets or devices (about 4 min)
scripts/download_models.sh            # Qwen3-VL 2B / 4B / 8B, 4-bit MLX, pinned revisions (≈ 10.7 GB)
scripts/convert_lfm.sh                # LFM2.5-VL 1.6B / 3B → 4-bit MLX, pinned revisions
scripts/convert_fastvlm.sh            # FastVLM 0.5B / 1.5B / 7B → 4-bit MLX, pinned revisions
```

## 1. Dataset preparation (WildTrack)

Download WildTrack from the EPFL CVLab page and unpack it into `$D/raw/Wildtrack`. If you start from
the released data, `make crops WILDTRACK=$D/raw/Wildtrack` rebuilds the crops and checks them against
the released checksums; skip to step 2. To rebuild everything:

```bash
$CA check-calib --dataset wildtrack --root $D/raw/Wildtrack            # median reprojection error per camera
$CA zones       --dataset wildtrack --root $D/raw/Wildtrack --out $D/zones.json
$CA candidates  --dataset wildtrack --root $D/raw/Wildtrack --zones $D/zones.json --gt-boxes --out-dir $D
```

Identity labels (protocol and vocabulary in docs/ANNOTATION.md): two annotators work independently on
contact sheets built from the candidates.

```bash
$CA labels packet     --candidates $D/candidates.jsonl --out $D/labels --dataset wildtrack
$CA labels agree      --a $D/labels/identity_attrs_A.csv --b $D/labels/identity_attrs_B.csv --out $D/labels
$CA labels adjudicate --disagreements $D/labels/disagreements.csv --out $D/labels/adjudication
#   decide every disagreement in adjudication/adjudicate_tool.html, export disagreements_adjudicated.csv
$CA labels merge      --a $D/labels/identity_attrs_A.csv --b $D/labels/identity_attrs_B.csv \
                      --adjudicated $D/labels/disagreements_adjudicated.csv --out $D/labels/identity_attrs.csv
```

Episodes, embeddings, relevance, world and data packs:

```bash
$CA episodes  --dataset wildtrack --root $D/raw/Wildtrack --zones $D/zones.json \
              --labels $D/labels/identity_attrs.csv --out-dir $D
$CA embed     --dir $D           # MobileCLIP-S2; needs analysis/requirements-embed.txt
$CA relevance --dir $D           # relevance.jsonl, probe_threshold.json (τ_P fitted on train)
$CA world     --zones $D/zones.json --n-cams 7 --out $D/world.json   # devices 0-3: Qwen3-VL 8/4/4/2
$CA pack      --dir $D           # pack_all/ (read by cave-bank) and data/device_pack/dev<d>/
```

## 2. Evidence Banks (Mac)

`caffeinate -dims scripts/run_bank.sh $D 2 4 8` runs, for each model tag, the yes/no judgments
(`bank`), the free-text descriptions (`describe`) and the synthesis answers (`synth`), with logs in
`$D/logs/`; it resumes where it stopped. The leaderboard banks of the other families were run on the
test split with `STEPS=bank SPLIT=test scripts/run_bank.sh $D 216 230 115 105` (and 170 for FastVLM-7B).
The underlying commands are:

```bash
$BANK bank     --episodes $D/episodes.jsonl --pack $D/pack_all --model data/models/qwen3vl-8b-4bit --model-tag 8 --out $D/bank_8.jsonl
$BANK describe --episodes $D/episodes.jsonl --pack $D/pack_all --model data/models/qwen3vl-8b-4bit --model-tag 8 --out $D/descriptions_8.jsonl
$BANK synth    --episodes $D/episodes.jsonl --pack $D/pack_all --world $D/world.json --descriptions $D \
               --model data/models/qwen3vl-8b-4bit --model-tag 8 --out $D/synth_8.jsonl
```

Model tags: Qwen3-VL 2 / 4 / 8, FastVLM 105 / 115 / 170, LFM2.5-VL 216 / 230 (`ModelRegistry` in
Sources/CaveCore/Models.swift, mirrored in `cave_analysis/models.py`). The tag must match the model
folder; `cave-bank` and the app refuse a mismatch. The second-family admission check on dev is
`$CA admission --dir $D --tags 216`.

## 3. Calibration from the E1 device sessions

```bash
Q=$(ls -d data/runs/*-E1-* | grep -v fastvlm)          # Qwen3-VL sessions
N=$(echo "$Q" | grep -v -e -ul5- -e -ul20-)            # unshaped network only
$CA cost-model $Q --pack data/wildtrack_e1/pack_all --out data/profiles --network-from $N
#   → cost_init.json, testbed.json, kappa.json; links and κ from $N, heat model from the burn sessions
$CA cost-model data/runs/*-E1-LT-fastvlm-1 --pack data/wildtrack_e1_fastvlm/pack_all \
               --out data/profiles_fastvlm --links-from data/profiles
$CA report e1 --sessions data/runs/*-E1-* --out data/results/e1
```

The E1 sessions ran on a timing-only pack (real crops, queries tied to no identity), built with
`$CA timing-pack --candidates $D/candidates.jsonl --zones $D/zones.json --n-cams 7 --dataset wildtrack
--out-dir data/wildtrack_e1`.

## 4. Observation models and Replay inputs

```bash
$CA obs-model    --dir $D                         # obs_model.json (+ .diag.json, .meta.json), Track R
$CA replay-bank  --dir $D                         # replay_bank.jsonl, Track R
$CA track-c      --dir $D --out $D/track_c --q 0 0.5 0.75 0.9 1      # Track C (q = 0 must equal Track R)
$CA track-c      --dir $D --out $D/track_c --q 0.95 0.99             # X1
PYTHONPATH=analysis .venv/bin/python scripts/x_inputs.py x3 x4        # X3 and X4 (exploratory)
$CA scale-worlds --world $D/world.json --out-dir $D/scale            # N = 5, 6, 7
.build/release/cave-replay decide-beliefs --config configs/e2_main.json --out $D/decide_beliefs.json   # E7
$CA pack --dir $D --cost-init data/profiles/cost_init.json           # re-pack with obs model, costs, beliefs
```

Sensitivity inputs (m = 2, device 3 faster):

```bash
$CA obs-model --dir $D --m 2 --out sens/obs_model_m2.json            # world_m2.json = world.json with m 2
$CA track-c   --dir $D --out $D/track_c_m2 --q 1 --m 2
.venv/bin/python scripts/v2_mini_fast_profiles.py                    # data/profiles/sens/*_mini_fast.json
```

## 5. Replay runs

```bash
.venv/bin/python scripts/make_v2_configs.py         # rewrites every configs/v2_*.json (byte for byte)
.build/release/cave-replay inspect --config configs/v2_trackR.json
.build/release/cave-replay check-scale --config configs/e2_scale.json \
    --ref configs/e2_main.json --ref configs/e3_concurrency.json --max-episodes 50   # N = 4 reproduces the reference
scripts/run_paper_replay.sh                         # all 104 runs → data/results/<config>/
```

## 6. Reports

`scripts/reproduce_paper.sh` lists every report command of the paper: the registered report
(`v2-report`), the per-track reports (`report e2`, `report e3`, `report scale`), the leaderboard
(`judges`), the sensitivity, decomposition and X1 scripts, and the device reports (`report e1`,
`report e6`, `report e7`, `scripts/v2_e6_queue.py`). With `REPRODUCE_FROM=data/results` it reads your
own runs instead of the released archives.

## 7. Devices

Copy each device's data pack, `device.json` and model with `scripts/push_device.sh <id> --packs
data/device_pack` (see scripts/README.md for the one-time setup, including the local bundle id). Then
for each session:

```bash
$CA schedules e6 --date 20261218 --pack $D/pack_all --rep 1 --out data/sessions      # 12 sessions per day
.build/release/cave-controller status
.build/release/cave-controller run --session-config data/sessions/<session>.json --out data/runs
$CA ingest data/runs/<session>
$CA sanity data/runs/<session>
```

`scripts/run_queue.py <configs…>` runs a list of sessions unattended and enforces the thermal rule
(docs/EXPERIMENTS.md, "Session protocol"). E1 schedules come from `schedules e1p1`, `e1p2`, `e1p3`,
`e1p4` and `e1local`.

Simulator validation (E6): each real session is replayed with the same schedule and seed.

```bash
for s in data/runs/*-E6-*; do
  n=$(basename $s)
  $CA validate-config --session $s --base configs/e2_main.json --out data/results/validate_configs/$n.json
  .build/release/cave-replay run --config data/results/validate_configs/$n.json --out data/results/validate/validate_$n
done
$CA report e6 --sessions data/runs/*-E6-* --sim-root data/results/validate --out data/results/e6
$CA report e7 --sessions data/runs/*-E6-* --out data/results/e7
```

The decide() benchmark on device 3: push the pack (it contains `decide_beliefs.json`), install the
Release build, launch the app fresh, press "E7 decide() benchmark" before loading the model, and collect
the JSON report with `scripts/pull_diagnostics.sh 3`. On the Mac:
`.build/release/cave-replay bench-decide --config configs/e2_main.json --beliefs $D/decide_beliefs.json --out data/results/e7_decide/mac.json`.
