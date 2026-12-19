#!/usr/bin/env bash
# Copies a device's data pack, device.json and model onto that device.
#   iOS / iPadOS: into the app's Documents via `xcrun devicectl` (cable or paired network);
#                 unchanged files are skipped, so re-running after an interruption is cheap.
#   macOS (mac):  into MAC_ROOT (default ~/Documents/cave-device).
#
#   scripts/push_device.sh <device id> [--packs DIR] [--models DIR] [--no-model] [--check DIR] [--dry-run]
#     --dry-run print what would be copied, copy nothing
#     --packs   per-device packs, required (e.g. data/device_pack_e1; G0: data/device_pack_g0)
#     --models  model directory (default data/models)
#     --no-model  skip the weights (e.g. after the first push)
#     --check   also copy consistency-check inputs, e.g. data/check
#
# The app must be installed on the device (and run once). Quit the app before pushing.
source "$(dirname "$0")/lib.sh"
cd "$REPO"
[[ $# -ge 1 ]] || die "usage: scripts/push_device.sh <device id> [--packs DIR] [--models DIR] [--no-model] [--check DIR]"
ID="$1"; shift
PACKS=""; MODELS=data/models; WITH_MODEL=1; CHECK=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --packs) PACKS="$2"; shift 2 ;;
    --models) MODELS="$2"; shift 2 ;;
    --no-model) WITH_MODEL=0; shift ;;
    --check) CHECK="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) die "unknown option $1" ;;
  esac
done
[[ -n "$PACKS" ]] || die "--packs is required (the pack the sessions were generated from, e.g. --packs data/device_pack_e1)"
load_env
SRC="$PACKS/dev$ID"
[[ -f "$SRC/device.json" && -d "$SRC/pack" ]] || die "$SRC/{device.json,pack} not found (run 'cave_analysis pack' first)"
MODEL_DIR="$(json_get "$SRC/device.json" model_dir)"           # e.g. models/qwen3vl-4b-4bit, empty if none
MODEL_NAME="${MODEL_DIR#models/}"
if [[ $WITH_MODEL -eq 1 && -n "$MODEL_DIR" ]]; then
  if [[ ! -f "$MODELS/$MODEL_NAME/config.json" || ! -f "$MODELS/$MODEL_NAME/SHA256SUMS" ]]; then
    [[ "$DRY_RUN" == 1 ]] && echo "    (dry-run: $MODELS/$MODEL_NAME not downloaded yet)" \
      || die "$MODELS/$MODEL_NAME incomplete (run scripts/download_models.sh)"
  fi
fi
TARGET="$(target_of "$ID")"
info "device $ID → $TARGET  (pack $(json_get "$SRC/pack/pack_meta.json" count) candidates, model ${MODEL_NAME:-none})"

# a clean copy of the weights without the downloader's .cache (APFS clones: no extra space)
stage_model() {
  local stage="$REPO/data/.stage/$MODEL_NAME"
  rm -rf "$stage"; mkdir -p "$stage"
  # -p keeps modification times so devicectl recognises unchanged files on a re-push
  for f in "$MODELS/$MODEL_NAME"/*; do cp -cp "$f" "$stage/" 2>/dev/null || cp -p "$f" "$stage/"; done
  echo "$stage"
}

if [[ "$TARGET" == "mac" ]]; then
  run mkdir -p "$MAC_ROOT/models"
  run rsync -a --delete "$SRC/pack/" "$MAC_ROOT/pack/"
  run cp "$SRC/device.json" "$MAC_ROOT/device.json"
  if [[ $WITH_MODEL -eq 1 && -n "$MODEL_DIR" ]]; then
    run rsync -a --delete --exclude '.cache' "$MODELS/$MODEL_NAME/" "$MAC_ROOT/models/$MODEL_NAME/"
  fi
  if [[ -n "$CHECK" ]]; then run rsync -a "$CHECK/" "$MAC_ROOT/check/"; fi
  info "device $ID ready in $MAC_ROOT: open the macOS app, 'Load model and warm up', then 'Start node'"
  exit 0
fi

info "pack (overwrites files of the same name; nothing on the device is deleted)"
ios_put "$TARGET" "$SRC/pack" "Documents/pack"
ios_put "$TARGET" "$SRC/device.json" "Documents/device.json"
if [[ $WITH_MODEL -eq 1 && -n "$MODEL_DIR" ]]; then
  info "model $MODEL_NAME ($(du -sh "$MODELS/$MODEL_NAME" 2>/dev/null | cut -f1 || true)); first copy takes a while over USB"
  # no replace: unchanged weight files are skipped on later pushes
  if [[ "$DRY_RUN" == 1 ]]; then ios_put "$TARGET" "$MODELS/$MODEL_NAME (without .cache)" "Documents/models/$MODEL_NAME"
  else ios_put "$TARGET" "$(stage_model)" "Documents/models/$MODEL_NAME"; rm -rf "$REPO/data/.stage"; fi
fi
if [[ -n "$CHECK" ]]; then
  ios_put "$TARGET" "$CHECK" "Documents/check"
fi

[[ "$DRY_RUN" == 1 ]] && { info "dry run: nothing copied"; exit 0; }
info "verifying"
for p in Documents/device.json Documents/pack/pack_meta.json Documents/pack/obs_model.json; do
  ios_has "$TARGET" "$p" && echo "    ok  $p" || die "missing $p on device $ID"
done
# files left in Documents/pack by an earlier, different pack (crops/ aside, they would be read)
extra=$(comm -13 <(ls "$SRC/pack" | sort) <(ios_ls "$TARGET" Documents/pack | sort) | tr '\n' ' ')
[[ -z "$extra" ]] || echo "    WARNING: Documents/pack also holds files this pack does not have: $extra(left from an earlier pack; check they are wanted)"
if [[ $WITH_MODEL -eq 1 && -n "$MODEL_DIR" ]]; then
  for p in config.json SHA256SUMS; do
    ios_has "$TARGET" "Documents/models/$MODEL_NAME/$p" && echo "    ok  Documents/models/$MODEL_NAME/$p" \
      || die "missing model file $p on device $ID"
  done
fi
info "device $ID ready: open the app, 'Load model and warm up', then 'Start node'"
