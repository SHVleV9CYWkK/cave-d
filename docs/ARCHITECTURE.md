# Architecture

CAVE-D has one decision core used in two places: on the devices, where agents ask each other for
evidence over the local network, and in the Replay simulator, which re-enacts the same decisions from
recorded model answers and measured device behaviour. A Python package prepares the data and analyses
the results.

```text
                    ┌─────────────────────────── CaveCore (pure Swift, no Apple frameworks) ──────────────────────────┐
                    │ Types · Wire/Messages · ObsModel · Belief · VoI · CostModel(+baselines) · Policy(CAVE-D) ·      │
                    │ Baselines · PolicyFactory · Session · Config · Random · SHA256                                   │
                    └───────────────▲───────────────────────────────▲───────────────────────────────▲────────────────┘
                                    │ same decision code             │                               │
   ┌────────────────────────────────┴───────┐      ┌───────────────┴──────────────┐     ┌──────────┴───────────┐
   │ CaveSim + cave-replay (Mac/Linux)       │      │ CaveDevice (iOS/iPadOS/macOS) │     │ cave-controller (Mac) │
   │ discrete-event Replay, reference π*,     │      │ VLMWorker (FIFO) · Responder · │     │ configs, start, logs  │
   │ experiment grids → CSV                   │      │ AgentNode · PackStore · Telemetry │  │ no decisions           │
   └──────────────▲──────────────────────────┘      └───────────────▲──────────────┘     └──────────▲───────────┘
                  │ replay_bank, obs_model, testbed                  │ device packs, sessions          │ CaveNet (Bonjour+TCP)
   ┌──────────────┴──────────────────────────────────────────────────┴──────────────────────────────────┴───────────┐
   │ analysis/cave_analysis (Python): prep · bank · obs_model · replay_bank · cost_model · schedules · ingest ·      │
   │ sanity · stats · reports · synthetic                                                                         │
   └───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Components

- **CaveCore** (pure Swift, no Apple frameworks; also builds on Linux): the vocabulary of the task, the
  wire format, the observation model and tempered Bayesian fusion, exact value of information, the
  state-dependent cost model and the baseline cost models, CAVE-D, the fixed-rule baselines and
  `PolicyFactory`, which builds any policy from a JSON spec.
- **CaveSim** and the `cave-replay` command: a discrete-event simulator driven by measured device
  profiles (`testbed.json`) and by the recorded answers of the models (`replay_bank.jsonl`), the
  Bayes-optimal reference policy, experiment grids and CSV output.
- **CaveDevice** (`device/`, needs MLX): the serial inference worker, prompts, data packs, telemetry and
  the agent node (responder and asker) linked into the iOS, iPadOS and macOS app; `cave-bank` generates
  the Evidence Banks on the Mac.
- **CaveNet** and `cave-controller`: a Bonjour and TCP mesh between devices, and an experiment
  controller that configures, starts and stops sessions and collects logs. The controller never takes
  part in decisions.
- **analysis/cave_analysis** (Python): dataset preparation, observation models, replay banks, cost-model
  calibration, session schedules, log ingestion, session checks, statistics and reports.

## Design principles

1. **The inference library is used as is.** mlx-swift-lm (3.32.3, pinned) is called only through its
   public API; fusion, value of information and cost models live in CAVE-D's own code.
2. **One decision core.** The app and the simulator build every policy through the same
   `PolicyFactory`, so a simulated policy is the policy that runs on the devices.
3. **What a model said is recorded separately from how long it took.** Answers come from the Evidence
   Bank, generated once on the Mac; timing comes from the devices.
4. **Timing uses only the asker's monotonic clock.** Devices need no clock synchronisation.
5. **Everything is traceable.** Every log, result and derived file records the commit, the model hash
   and the hashes of its inputs. Metadata never contains absolute paths or personal information.

## Key mechanisms

- **Serial inference.** Swift actors are re-entrant at `await`, so an actor-based worker could
  interleave two inferences. `VLMWorker` instead enqueues synchronously into a stream consumed by a
  single task, which keeps the queue strictly first in, first out. The worker runs on an executor that
  drains its autorelease pool after every job, which keeps memory flat when a backlog builds up.
- **Piggybacked state.** Every reply carries 10 bytes: queued work, thermal level, per-crop time, the
  sender's clock and its model. The asker time-stamps the state with its own clock (receive time minus
  half the round-trip time) and extrapolates the remote queue as
  $\hat W = \max(0, W - \text{age}) + \hat\Lambda \cdot \text{age} \cdot \bar s$, plus its own work not yet
  reported, where $W$ is the reported queue, $\hat\Lambda$ the estimated arrival rate at that device and
  $\bar s$ its mean service time.
- **Deadlines.** A local inference job is raced against the deadline; the asker commits at the deadline
  and lets the job finish in the background (`raceWithin`, Sources/CaveCore/DeadlineRace.swift).
- **Model tags.** One byte identifies a model everywhere (state, handshake, observation keys, world
  file, Evidence Bank); 0 means no model. `ModelRegistry` lists Qwen3-VL (2, 4, 8), FastVLM (105, 115,
  170) and LFM2.5-VL (216, 230).
- **Cost-model variants** (`CostKind`): `state` (CAVE-D), `static`, `homog`, `bytes`, `tokens`, `oracle`
  (simulator only), and `state_frozen` (online learning switched off; an ablation not used in the
  paper). The byte count in the objective is the same for every policy, whatever cost model it uses.
- **Information conditions** (simulator): `none`, `piggyback` and `oracle`; staleness can be injected
  by delaying state delivery.
- **Reference policy.** Expectimax over discrete outcomes within a restricted class (at most 3 asks,
  groups of at most 2, candidate limit 6), with true queue states; it re-plans after every round and is
  scored on the real Evidence Bank outcomes.
- **Determinism.** Seeds are derived with SplitMix64 from (seed, episode, asker, T_max); service and
  link randomness use separate streams per device and link; arrivals depend only on (seed, asker,
  rate), so they are identical across policies. Output is written in work-item order, so it does not
  depend on the thread count.

## Implementation choices worth knowing

- Image input is resized to the crop size (224 × 448) in a token loop rather than through a chat
  session, which would resize to 512 × 512 and distort the crops. The loop also records first-token
  probabilities, token counts and prefill and decode times.
- MLX errors are caught; a failed job is retried once and a failed ask is never answered, so the asker
  sees a timeout instead of an empty observation.
- The MLX buffer cache is not cleared during a generation (the library's default clear on the first
  token made device 3 fail most jobs).
- The fusion temperature α is fitted on all-probe and all-show sets as well as the all-think set and
  random subsets, because large correlated sets are what policies issue.
- The free-text baseline uses describe asks (C) and an explicit local synthesis step, so it shares the
  code path and timing model of the other asks.

## Known modelling limitation

Product fusion with a single global α can stay over-confident for large sets of correlated asks (for
example probes of every camera). A policy may then issue many cheap probes and decide worse than with
fewer. Check `obs_model.diag.json` and compare expected with realised utility; if the gap persists, an α
that depends on the number of fused asks is the natural next step.
