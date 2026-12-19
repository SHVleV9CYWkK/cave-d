#!/usr/bin/env bash
# Sets (or resets) a device's MLX overrides in its device.json and pushes only that file.
# Takes effect the next time the app is launched (MLX reads the values once at start-up).
#
#   scripts/set_mlx_options.sh <device id> [--ops N] [--mb N] [--cache-mb N] [--mem-limit-mb N] [--reset] [--packs DIR]
#     --ops           MLX_MAX_OPS_PER_BUFFER (iPhone/iPad default 20)
#     --mb            MLX_MAX_MB_PER_BUFFER  (default 40)
#     --cache-mb      MLX buffer-cache limit (app default 256)
#     --mem-limit-mb  MLX allocation limit (MLX default 1.5 × Metal recommended working set)
#     --reset     remove all overrides (MLX defaults)
source "$(dirname "$0")/lib.sh"
cd "$REPO"
[[ $# -ge 1 ]] || die "usage: scripts/set_mlx_options.sh <device id> [--ops N] [--mb N] [--cache-mb N] [--mem-limit-mb N] [--reset] [--packs DIR]"
ID="$1"; shift
PACKS=data/device_pack_g0; OPS=""; MB=""; CACHE=""; MEM=""; RESET=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ops) OPS="$2"; shift 2 ;;
    --mb) MB="$2"; shift 2 ;;
    --cache-mb) CACHE="$2"; shift 2 ;;
    --mem-limit-mb) MEM="$2"; shift 2 ;;
    --reset) RESET=1; shift ;;
    --packs) PACKS="$2"; shift 2 ;;
    *) die "unknown option $1" ;;
  esac
done
load_env
F="$PACKS/dev$ID/device.json"
[[ -f "$F" ]] || die "$F not found"
python3 - "$F" "$OPS" "$MB" "$CACHE" "$MEM" "$RESET" <<'PY'
import json, sys
f, ops, mb, cache, mem, reset = sys.argv[1:]
d = json.load(open(f))
keys = {"mlx_max_ops_per_buffer": ops, "mlx_max_mb_per_buffer": mb, "mlx_cache_limit_mb": cache, "mlx_memory_limit_mb": mem}
for k, v in keys.items():
    if reset == "1":
        d.pop(k, None)
    elif v:
        d[k] = int(v)
json.dump(d, open(f, "w"), indent=1, sort_keys=True)
print("    " + json.dumps({k: d.get(k) for k in keys}))
PY
T="$(target_of "$ID")"
if [[ "$T" == mac ]]; then cp "$F" "$MAC_ROOT/device.json"; else ios_put "$T" "$F" "Documents/device.json"; fi
info "device $ID: device.json updated; relaunch the app for it to take effect (the app shows 'MLX buffers')"
