#!/usr/bin/env bash
# Downloads the released CAVE-D data into data/ and verifies every file against SHA256SUMS.
#
#   scripts/fetch_data.sh            # everything (≈ 1.5 GB, of which 1.1 GB are Replay result archives)
#   scripts/fetch_data.sh --no-archives   # inputs, logs and summaries only (≈ 0.4 GB)
#
# Dataset: https://huggingface.co/datasets/Huey-Bai/cave-d (override with HF_REPO=<id> for a mirror).
set -euo pipefail
cd "$(dirname "$0")/.."
HF_REPO=${HF_REPO:-Huey-Bai/cave-d}
[[ -x .venv/bin/python ]] || { echo ".venv missing; run 'make venv' first" >&2; exit 1; }
[[ -x .venv/bin/hf ]] || .venv/bin/pip install -q "huggingface_hub[cli]"
args=()
[[ "${1:-}" == "--no-archives" ]] && args+=(--exclude "archives/*")
.venv/bin/hf download "$HF_REPO" --repo-type dataset --local-dir data ${args[@]+"${args[@]}"}
echo "verifying checksums"
(cd data && if [[ ${#args[@]} -gt 0 ]]; then grep -v '  archives/' SHA256SUMS; else cat SHA256SUMS; fi | shasum -a 256 -c --quiet -) \
  && echo "all files verified"
