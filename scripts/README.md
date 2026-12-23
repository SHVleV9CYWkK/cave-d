# Scripts

Device and model scripts:

| Script | Purpose |
|---|---|
| `install_app.sh [--allow-dirty] [--build-only] [ids…]` | build the app once in **Release** from the current commit and install it on every device (same traceable binary everywhere) |
| `start_mac_app.sh` | quit any running CaveApp on the Mac and start the Release build (device 0) |
| `download_models.sh [2B 4B 8B]` | MLX Qwen3-VL weights → `data/models/`, with `SHA256SUMS` (resumable) |
| `convert_fastvlm.sh [0.5B 1.5B 7B]` | second model family: Apple's FastVLM checkpoints at pinned revisions → 4-bit MLX in `data/models/fastvlm-<size>-4bit`, adapted for mlx-swift-lm, with `SOURCE.json` and `SHA256SUMS` (uses its own `.venv-convert` with mlx-vlm 0.8.1) |
| `convert_lfm.sh [1.6B 3B]` | second family: LiquidAI's LFM2.5-VL checkpoints at pinned revisions → 4-bit MLX in `data/models/lfm2.5-vl-<size>-4bit` |
| `push_device.sh <id> --packs DIR [--no-model] [--check DIR] [--dry-run]` | pack + `device.json` + model → device (iOS / iPadOS via `xcrun devicectl`, macOS into `MAC_ROOT`) |
| `set_mlx_options.sh <id> [--ops N] [--mb N] [--cache-mb N] [--reset]` | per-device MLX overrides (command-buffer size, cache limit) in `device.json`; pushes only that file |
| `pull_diagnostics.sh <id>` | collect captured stderr, memory-test logs, crash / jetsam reports and the app buttons' E7 reports (`e7/`) into `data/diagnostics/dev<id>/` |
| `pull_logs.sh <session> [ids…]` | fallback: fetch session logs from the devices when the controller could not |
| `run_queue.py <configs…> [--after RUN] [--min-gap-min M]` | run sessions one after another unattended: waits until every device has been thermally nominal for 10 min (and M min have passed), then `ingest` + `sanity` after each; stops at the first failure (run with `.venv/bin/python` from the repository root) |

One-time setup:

1. Signing: copy `device/App/Signing.xcconfig.local.example` to `device/App/Signing.xcconfig.local` and
   set your own bundle identifier and development team. The committed `Signing.xcconfig` holds only the
   placeholder `org.example.cave.device`.
2. Devices: copy `devices.example.env` to `devices.local.env` and fill in the same bundle id and each
   device's UDID (`xcrun devicectl list devices`).

Both local files are git-ignored; they identify the developer and must never be committed.

Reproduction scripts (no devices needed):

| Script | Purpose |
|---|---|
| `fetch_data.sh [--no-archives]` | download the released data into `data/` and verify `SHA256SUMS` |
| `rebuild_crops.py --wildtrack DIR` | rebuild the WildTrack crops from the original dataset and verify them by checksum |
| `reproduce_paper.sh` | recompute every table and figure from the released data and compare with the released summaries |
| `run_paper_replay.sh [THREADS]` | re-run all 104 Replay simulations of the paper (about 26 h) |
| `compare_results.py` | compare two result trees table by table (used by `reproduce_paper.sh`) |
| `make_v2_configs.py` | write every `configs/v2_*.json` from the three base configs |
| `v2_sensitivity.py`, `v2_decomposition.py`, `v2_x1_threshold.py`, `v2_e6_queue.py`, `v2_mini_fast_profiles.py` | appendix analyses (docs/records/v2_runs.md §9–§10) |
| `x_inputs.py`, `make_x_configs.py`, `x_report.py` | inputs, configs and reports of the exploratory analyses X3 to X7 (§11) |
| `x_facts.py`, `x_dev_test.py`, `x_retrieval.py` | small facts quoted in the paper (§12) |
| `x_fusion.py`, `x_review.py` | the table on fusing probabilities, and follow-up numbers such as intervals by person and the price λ 0.02 (§13) |
| `x_crop_size.py` | reruns three policies with the measured crop size (§13; needs the simulator, about 5 min; not part of `reproduce_paper.sh`) |
| `paper_figures.py`, `paper_figures_appendix.py` | data figures of the paper and its appendix (used by `reproduce_paper.sh`; a figure whose inputs are missing, such as the MultiviewX ROC or the X2 scale-out, is skipped) |

Typical preparation (testbed ids: 0 Mac, 1 iPad Air, 2 iPhone Air, 3 iPhone 13 mini):

```bash
scripts/download_models.sh                  # ≈ 10.7 GB
for d in 0 1 2 3; do scripts/push_device.sh $d --packs data/device_pack; done
git commit …                                # experiment builds must come from a clean commit
scripts/install_app.sh                      # Release build → all devices (data is kept)
```

Do not run experiments from Xcode's Run button: it installs a Debug build, in which the Swift
decision code is many times slower, and a dirty or unstamped build is not traceable. The app
shows its build commit; `cave-controller status` lists it for every device.

First-run permissions on every device: allow **Local Network** access (iOS / iPadOS / macOS:
Settings → Privacy & Security → Local Network → CAVE-D). Without it a device still advertises
itself but cannot connect to the others or to the controller.

Requirements: the app is installed on the device and has been opened once, and the device is
connected (cable, or paired over the network) and unlocked. Quit the app while pushing. Later
pushes with `--no-model` copy only the pack and `device.json`; pushes of the same model copy only changed files. Nothing on an iOS device is deleted (other models and logs stay); the verify step warns about files an earlier pack left in `Documents/pack`.
On the Mac, the first launch of the app asks for access to the Documents folder; allow it (or
set `CAVE_DEVICE_ROOT` to another folder and `MAC_ROOT` accordingly).
