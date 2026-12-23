# CAVE-D

CAVE-D (Cost-Aware Value of Evidence for Decentralised Agents) is a benchmark for cost-aware evidence
acquisition by agents on heterogeneous personal devices. Each agent runs a vision-language model on its
own Apple device and sees part of a multi-camera scene. To answer a query ("where is the person in a
blue jacket with a backpack?") an agent decides whom to ask, where the inference runs (the camera's
owner judges its own crops, or sends them to the asker), and when to stop. The cost of evidence is not
fixed: it depends on which device computes, on its queue and on its heat.

The benchmark has two parts. A simulator (Replay) re-enacts acquisition policies from the recorded
answers of eight on-device vision-language models and from device behaviour measured on a four-device
testbed (Mac with M1 Pro, iPad Air, iPhone Air, iPhone 13 mini). A device stack runs the same policies on
the real devices; 24 closed-loop sessions validate the simulator against them.

This repository holds the code, the experiment configs and the experiment records. The data are
released separately (Hugging Face: <https://huggingface.co/datasets/Huey-Bai/cave-d>; Zenodo, all versions: <https://doi.org/10.5281/zenodo.25407813>). The paper:
Jiahui Bai, Hai Dong, A. K. Qin and Pengkun Ren, *CAVE-D: A Benchmark for Cost-Aware Evidence
Acquisition by Decentralised Agents on Heterogeneous Personal Devices*.

## Quick start

Requirements: macOS 15 or later with Xcode 26 or later (Swift 6.1) and Python 3.11 or later. The decision
core and the simulator also build on Linux with Swift 6.1. No devices or datasets are needed for the
first three commands.

```bash
make venv          # .venv with the pinned analysis dependencies
make test          # Swift and Python tests
make smoke         # synthetic end-to-end run: data → Replay → reports (about 4 min; numbers are meaningless)
```

## Reproduce the paper's tables and figures from the released data

```bash
make data          # download the released data into data/ and verify every checksum (≈ 1.7 GB)
make paper         # recompute every table and figure into data/reproduced/ (about 30 min)
```

`make paper` unpacks the released Replay results, deletes their report folders, recomputes every report
(the registered confirmatory report, per-track reports, the judge leaderboard, sensitivity, the Track R
decomposition, the X1 extension, the exploratory analyses X3 to X7, the probability-fusion table and the follow-up numbers, and the E1, E6 and E7 device reports), redraws the data figures of
the paper and its appendix into `data/reproduced/figures/` (`scripts/paper_figures.py`,
`scripts/paper_figures_appendix.py`; Figures 1 and 2 are drawn by hand), and then compares every
reproduced table with the released one (`scripts/compare_results.py`). The released summaries in
`data/results/` are not modified. The MultiviewX ROC figure of the appendix needs MultiviewX data,
which is not released; it is skipped.

## Re-run Replay from scratch

```bash
make data          # the inputs are enough: scripts/fetch_data.sh --no-archives (≈ 0.4 GB)
make replay-all    # all 104 simulator runs → data/results/<config>/
REPRODUCE_FROM=data/results scripts/reproduce_paper.sh
```

Machine time on the authors' Mac (M1 Pro, 10 cores, 9 threads): about 5.5 h for the pre-registered
runs, 12 h for the sensitivity runs, 1 h for the device 3 what-if, 45 min for X1, 35 min for X2 and 5 h for X3 to X6, so roughly 26 hours
in all, with about 26 GB of output. Every run is deterministic given its seed and independent of the
thread count, so the output must equal the released archives.

Going back further (rebuilding crops, embeddings, Evidence Banks and device measurements from the raw
dataset) is described in [docs/PIPELINE.md](docs/PIPELINE.md). The crops are rebuilt from WildTrack, which
you download yourself from the EPFL CVLab page:

```bash
make crops WILDTRACK=/path/to/Wildtrack   # rebuilds 41 499 crops and checks each one by SHA-256 (about 2 min)
```

## Plug in your own policy

A policy implements one protocol (`AcquisitionPolicy` in Sources/CaveCore/Policy.swift): given the
asker's state (posterior belief, round, deadline), return either a group of asks to issue in parallel or
a commit. This example asks the owners of the asker's own cameras and of `n` more cameras to judge
their crops, then commits the best action under the fused posterior.

1. Add `Sources/CaveCore/ThinkNearest.swift`:

   ```swift
   public struct ThinkNearest: AcquisitionPolicy {
       public let name = "think_nearest"
       let base: BaselineBase
       let n: Int
       public init(world: World, voi: VoIEngine, n: Int) { base = BaselineBase(world: world, voi: voi); self.n = n }
       public func fallback(_ s: AskerState) -> Int { s.b.best(base.voi.U).action }
       public mutating func decide(_ s: AskerState, nowMs: Double) -> Decision {
           if s.round > 0 || nowMs >= s.deadlineMs { return base.commit(s) }
           let own = base.world.cameras.filter { base.world.owner[$0] == s.asker }
           let others = base.world.cameras.filter { base.world.owner[$0] != s.asker }.prefix(n)
           return .ask((own + others).map { base.thinkOrFallback($0, s) })
       }
   }
   ```

2. Register it in Sources/CaveCore/PolicyFactory.swift: add `case thinkNearest = "think_nearest"` to
   `PolicyKind`, and `case .thinkNearest: return ThinkNearest(world: world, voi: voi, n: spec.topCams)`
   to `makeRule`.
3. Add `{"name": "think_nearest", "kind": "think_nearest", "top_cams": 2}` to the `policies` of a config,
   for example a copy of `configs/v2_trackC_q1.json`, then run it and compare it with CAVE-D:

   ```bash
   make build
   .build/release/cave-replay run --config configs/my_trackC_q1.json --out data/results/my_trackC_q1
   .venv/bin/python -m cave_analysis report e2 --results data/results/my_trackC_q1 --episodes data/wildtrack/episodes.jsonl
   ```

The same policy runs unchanged on the devices, because the app builds policies through the same
factory. To add a judge instead of a policy, generate an Evidence Bank for the same crops and prompt
with `cave-bank bank` and refit the observation model (docs/PIPELINE.md, steps 2 and 4).

## Baselines

Each baseline stands for a family of prior work. The cost-model variants keep CAVE-D's decision rule
and change only how an ask's cost is predicted.

| Policy | Stands for |
|---|---|
| `caved_bytes` | collaborative perception, which prices communication by bytes |
| `caved_tokens` | multi-agent LLM systems that budget by tokens |
| `caved_homog` | schedulers that assume all devices are alike |
| `caved_static` | offloading from offline latency profiles, ignoring queues and heat |
| `fastest` | greedy "send to the fastest device" offloading |
| `always_think`, `always_show` | fixed placement: compute where the data are, or move the data to the requester |
| `local_only` | no collaboration |
| `threshold` | confidence-triggered communication (When2com / Where2comm style) |
| `probe_topk` | retrieve-then-verify cascades |
| `text` | free-text collaboration among language-model agents |
| `*_dl` | the fixed rules above with CAVE-D's deadline check, so deadline handling alone cannot explain a difference |
| `reference` | Bayes-optimal planner with true queue states within a restricted class (simulator only) |
| CAVE-D ablations | `caved_restricted`, `caved_no_lookahead`, `caved_no_probe`; under concurrency `caved_softmax_off`, `caved_ext`, `caved_softmax_ext`, `caved_oracle_ext` |

Details: [docs/BASELINES.md](docs/BASELINES.md).

## Results in brief

With real on-device judges, no cost model changes a decision: the evidence is not worth the time it
takes (confirmatory B1). With perfect evidence, CAVE-D beats the byte and token cost models at
λ = 0.05 per second but not at λ = 0.005 (B2a and B2b fail as registered). CAVE-D gains over not asking
only once the evidence is about as good as a judge with a false-positive rate of 0.02, while the best
on-device judge has 0.42 at a true-positive rate of 0.8. This threshold assumes a judge that recognises the target person
(exploratory analysis X3). The simulator matches the devices within 0.9–1.8 %
median error on all 24 closed-loop sessions. Numbers and caveats: [docs/RESULTS.md](docs/RESULTS.md).

## Repository layout

```text
Package.swift          root Swift package (no MLX): CaveCore, CaveSim, CaveNet, cave-replay, cave-controller
Sources/ Tests/        Swift sources and tests
device/                MLX-dependent package: CaveDevice, cave-bank, App/ (Xcode project, iOS / iPadOS / macOS)
analysis/              Python package cave_analysis and its tests (pinned requirements.txt)
configs/               Replay experiment configs (the paper's runs and the smoke tests)
scripts/               reproduction, data, model and device scripts (scripts/README.md)
docs/                  documentation and experiment records (below)
data/                  not versioned: released data and local builds (data/README.md)
```

## Documentation

| Document | Content |
|---|---|
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | the task, the benchmark tracks, the questions, device experiments and protocol |
| [docs/RESULTS.md](docs/RESULTS.md) | results summary |
| [docs/BASELINES.md](docs/BASELINES.md) | every policy and the prior work it stands for |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | components, design principles, key mechanisms |
| [docs/PIPELINE.md](docs/PIPELINE.md) | every command from the raw dataset to the tables |
| [docs/DATA_FORMATS.md](docs/DATA_FORMATS.md) | layout of the released data and every file format |
| [docs/DATA_CARD.md](docs/DATA_CARD.md) | datasheet of the data release |
| [docs/ANNOTATION.md](docs/ANNOTATION.md) | identity attribute annotation protocol |
| [docs/ETHICS.md](docs/ETHICS.md) | real pedestrians, what is and is not released, misuse risk |
| [docs/MAINTENANCE.md](docs/MAINTENANCE.md) | maintenance plan |
| [docs/records/](docs/records/README.md) | frozen pre-registration and its summary, run records, deviations, exclusions, run log |

## Devices

Building and running the device app needs Xcode, a signing team and four Apple devices (iOS / iPadOS 18
or later; the iPhone 13 mini needs the Increased Memory Limit capability, which the project requests).

```bash
cp device/App/Signing.xcconfig.local.example device/App/Signing.xcconfig.local   # your bundle id and team
cd device && swift build                    # type-check CaveDevice and cave-bank (fetches MLX)
xcodebuild -scheme cave-bank -configuration Release -destination 'platform=macOS' build
open device/App/CaveApp.xcodeproj
```

The committed project carries only the placeholder bundle identifier `org.example.cave.device` and no
team; `Signing.xcconfig` includes your git-ignored `Signing.xcconfig.local`. MLX compiles Metal shaders,
so runnable binaries must be built with Xcode or xcodebuild, never as Debug builds for experiments.
Device setup and scripts: [scripts/README.md](scripts/README.md).

## Reproducibility

- Dependencies are pinned (`Package.resolved`, `device/Package.resolved`, `analysis/requirements.txt`,
  `analysis/requirements-embed.txt`); model weights are fetched at pinned Hugging Face revisions.
- Simulations are deterministic given their seeds and independent of the thread count.
- Every derived file has a `.meta.json` sidecar (producing step, commit, input SHA-256, parameters); every
  Replay run writes `run_meta.json`; every device log starts with the build, library versions, prompt
  version, model hash, OS and hardware model.
- The plan was pre-registered; docs/records/ ships the frozen file byte for byte with its hash, and
  records every deviation, including those made after results were seen.

## Ethics

WildTrack shows real pedestrians. No WildTrack or MultiviewX pixels are redistributed: the release holds
boxes, anonymous identity numbers, appearance labels and model answers keyed by those ids. The task is
close to cross-camera person search; please do not use the data or code to identify or track people.
See [docs/ETHICS.md](docs/ETHICS.md).

## Citation and licence

Cite the paper (`CITATION.cff`, `preferred-citation`). Code: MIT (`LICENSE`, copyright Jiahui Bai). Data: CC BY
4.0, except the FastVLM answer files (research use only, Apple's model licence) and with a copy of the LFM
Open License v1.0 for the LFM2.5-VL answers; see `LICENSE_MAP.csv` in the data release. WildTrack,
MultiviewX and the model weights are subject to their own licences and are not redistributed.
