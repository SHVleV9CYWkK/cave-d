# Experiment records

These files record what was run, in what order and why, so that every number in the paper can be
traced to a configuration, an input hash and a run.

| File | Content |
|---|---|
| `prereg.md` | The pre-registration, byte for byte as frozen (see below). Version 2 is the plan this release reports; version 1 is kept below it as the earlier record. |
| `prereg_summary.md` | A readable summary of version 2. It does not replace prereg.md. |
| `v2_runs.md` | Every run under version 2, in order: inputs and their hashes, Replay runs, leaderboard banks, reports, sensitivity analyses, E6 and E7 on the devices, the X1 and X2 extensions, the exploratory analyses X3 to X7 (§11), the facts quoted in the paper (§12) and the follow-up numbers (§13). |
| `exploratory_x3_x7.md` | The design of the exploratory analyses X3 to X7, written before their inputs were built. |
| `deviations.md` | Every change to the plan, with its reason and what had been seen when it was decided. |
| `exclusions.md` | Excluded device sessions. |
| `run_log.csv` | One row per device session that is part of the results (G0, E1, E6): date, OS versions, room temperature, power, network, build, model hashes, anomalies. |
| `data_prep.md` | Dataset preparation and the dev-split checks that led to version 2. |

## The frozen pre-registration

`prereg.md` was frozen on 2026-12-16 at tag `prereg-v2` (annotated tag object `e95b550`, commit
`46297f3cd13cff88d09c1e9ab36bb578ac48c627`) of the development repository. The file shipped here is
identical to the file at that tag:

- SHA-256 `aa264a35002566652decf9b683fcaaf37d2a8745fff0ad6854c9624312396d51`
- git blob `99cae7ea0812e6939151d0738cf1f3be976e7631`

The earlier tags are `prereg-v1` (2026-12-13), `prereg-v1.1` (2026-12-13) and `prereg-v1.2`
(2026-12-14); their amendments are rows of deviations.md. The development repository's history is not
part of this release, so the hashes cannot be checked out here; this repository is one snapshot of its
last commit (`36d9922`, 2026-12-19), cleaned for release.

## Anonymity rule

Records name devices by id (0–3) and model class only: 0 Mac with M1 Pro (Qwen3-VL-8B), 1 iPad Air
(4B), 2 iPhone Air (4B), 3 iPhone 13 mini (2B). They contain no names, e-mail addresses, device names,
serial numbers or locations.

## Vocabulary used in the records

E1 to E7 are the experiment numbers of the original plan. In this release E1 (device measurements),
E6 (closed loop on the devices, simulator fidelity) and E7 (decision overhead) are reported; E2 and E3
became the benchmark tracks of version 2; E4 and E5 were not run. G0 to G2 were internal readiness gates.
B1, B2a, B2b and B3 are the confirmatory questions of version 2, q\* is the evidence-quality threshold,
X1 is the descriptive extension of the q grid (v2_runs.md §10.2), X2 the scale-out at lower time prices (§10.3), and X3 to X7
are exploratory analyses added after all other results (§11).
