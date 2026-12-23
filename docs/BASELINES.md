# Policies and baselines

Every policy decides, for one query, whom to ask, in which mode and when to stop, and then commits an
action. All of them run through the same code on the devices and in the simulator
(`Sources/CaveCore/PolicyFactory.swift`); a config names a policy by a short spec such as
`{"name": "caved_bytes", "kind": "caved", "cost": "bytes"}`.

Three ask modes appear below. In a *think* ask (T) the device that owns a camera runs its own
vision-language model on the camera's top m = 4 candidate crops and returns yes/no answers. In a *show*
ask (S) the owner sends k = 2 crops and the asker judges them itself. A *probe* (P) returns a relevance
score per zone and uses no model.

## CAVE-D

CAVE-D (Cost-Aware Value of Evidence for Decentralised Agents) fuses answers with a tempered Bayesian update,
computes the exact value of information of every candidate ask, and predicts each ask's completion
time with a state-dependent cost model learned online from 10 bytes of device state piggybacked on
every reply (queue, thermal level, per-crop time). It issues the group of asks with the highest
expected net value, subject to a chance constraint on the deadline, and commits when no ask is worth
its time.

## Baselines and the prior work they stand for

The cost-model variants keep CAVE-D's decision rule and change only how the cost of an ask is
predicted, so a difference isolates the cost model. The fixed rules decide without weighing value
against time.

| Policy | What it does | Family of prior work it stands for |
|---|---|---|
| `caved_bytes` | CAVE-D with ask cost = γ · bytes sent between devices, planned with 30 000 bytes per crop (`crop_bytes` in `world.json`) | Collaborative perception, which prices communication by bandwidth or message size (for example When2com and Where2comm) |
| `caved_tokens` | CAVE-D with ask cost = γ · tokens sent between devices, not tokens a model processes: 1 for a probe, 1 per crop for a think ask, 98 per crop for a show ask | Multi-agent LLM systems that budget by token count |
| `caved_homog` | CAVE-D assuming every device is as fast as device 0, with no queues or heat | Schedulers that ignore device heterogeneity |
| `caved_static` | CAVE-D with the device profiles measured offline (E1), ignoring queues and heat | Offloading based on offline latency profiles |
| `fastest` | Think ask on every camera of the device with the lowest calibrated per-crop time | Greedy "send to the fastest device" offloading, which herds under load |
| `always_think` | Think ask on every camera, then commit | Fixed placement: compute where the data are |
| `always_show` | Show ask on every remote camera (think on local ones), then commit | Fixed placement: move the data to the requester |
| `local_only` | Think ask on the asker's own cameras only | No collaboration (single agent) |
| `threshold` | Look locally first; while the belief's top probability is below θ = 0.7, ask the camera with the highest probe score | Confidence-triggered communication (adapted from When2com and Where2comm) |
| `probe_topk` | Probe every camera, then think on the 2 cameras with the highest probe scores | Two-stage retrieve-then-verify cascades |
| `text` | Every owner describes its top candidates in free text; the asker's model synthesises a zone or "none"; no Bayesian fusion | Free-text collaboration among language-model agents (LangCoop-style) |
| `*_dl` (`always_think_dl`, `always_show_dl`, `probe_topk_dl`, `fastest_dl`, `text_dl`) | The fixed rule, but asks that fail CAVE-D's deadline chance constraint are skipped | The same families, given CAVE-D's deadline awareness, so that deadline handling alone cannot explain a difference |
| no-ask | Commit the best action under the prior without asking (computed in the analysis) | Not asking at all; the floor every policy must beat |
| `reference` | Expectimax over discrete outcomes with true queue states, within a restricted class (at most 3 asks, groups of at most 2, candidate limit L = 6); simulator only | Bayes-optimal reference within that class (an upper bound for the class) |

## CAVE-D variants and ablations

| Policy | Change | Used in |
|---|---|---|
| `caved_restricted` | CAVE-D restricted to the reference's class (3 asks, groups of 2, L = 6, no softmax) with true queue states | Share of the reference's net value reached by CAVE-D |
| `caved_no_lookahead` | No two-step lookahead when every single ask has non-positive net value | Isolated queries |
| `caved_no_probe` | Only T and S asks, no probes | Isolated queries |
| `caved_softmax_off` | No randomised choice among near-optimal first asks (the softmax breaks synchronisation between askers) | Concurrency |
| `caved_ext` | Adds a price for the delay an ask imposes on other queries (externality price λ_ext = 1), softmax off | Concurrency |
| `caved_softmax_ext` | Externality price with softmax on | Concurrency |
| `caved_oracle_ext` | Externality price with true queue states: an approximation of a central scheduler | Concurrency |

## Where each policy runs

Isolated queries (Track R and Track C): every policy of `configs/e2_main.json`, except the two text
policies in Track C (their description and synthesis answers are not replaced). Concurrency:
`caved`, the four concurrency variants, `fastest`, `always_think` and their `_dl` forms. Device closed
loop (E6): `always_think`, `always_show`, `fastest` and `text`, because they ask in every query and
therefore load the queues the simulator is validated on.
