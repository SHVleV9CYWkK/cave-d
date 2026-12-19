#!/usr/bin/env bash
# Downloads the MLX 4-bit Qwen3-VL weights into data/models/qwen3vl-<size>-4bit, at the Hugging Face
# revisions used in the paper, and records their SHA-256 in SHA256SUMS (the app's model identity is the
# hash of that file). Expected identities: 2B 1f45c145, 4B 0127e812, 8B 3ccd239a.
# Resumable: re-running continues interrupted downloads and re-verifies.
#
#   scripts/download_models.sh            # 2B, 4B and 8B (≈ 10.7 GB)
#   scripts/download_models.sh 4B         # only the 4B model
source "$(dirname "$0")/lib.sh"
cd "$REPO"
[[ $# -gt 0 ]] || set -- 2B 4B 8B

[[ -x .venv/bin/python ]] || die ".venv missing; run 'make venv' first"
if [[ ! -x .venv/bin/hf ]]; then
  info "installing the Hugging Face CLI into .venv"
  .venv/bin/pip install -q "huggingface_hub[cli]"
fi

revision_of() {
  case "$1" in
    2B) echo 9c4f5209e57b31f4b9dfba735de3fb983739c9cc ;;
    4B) echo 2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b ;;
    8B) echo defcdea7cc7a4b0858fea563cbbce171d328e457 ;;
    *)  die "unknown size '$1' (2B, 4B, 8B)" ;;
  esac
}

for s in "$@"; do
  rev=$(revision_of "$s")
  repo="mlx-community/Qwen3-VL-${s}-Instruct-4bit"
  dir="data/models/qwen3vl-$(echo "$s" | tr '[:upper:]' '[:lower:]')-4bit"
  info "$repo@${rev:0:12} → $dir"
  .venv/bin/hf download "$repo" --revision "$rev" --local-dir "$dir"
  (cd "$dir" && shasum -a 256 ./*.safetensors | sed 's#  \./#  #' > SHA256SUMS)
  du -sh "$dir" | awk '{print "    size " $1}'
  echo "    model identity (sha256 of SHA256SUMS): $(shasum -a 256 "$dir/SHA256SUMS" | cut -c1-16)…"
done
info "done; the app shows the same identity prefix after loading a model"
