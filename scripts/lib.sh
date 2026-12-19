# Shared helpers for the device scripts (sourced, not executed).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$REPO/scripts/devices.local.env"

die() { echo "error: $*" >&2; exit 1; }
info() { echo "==> $*"; }

load_env() {
  [[ -f "$ENV_FILE" ]] || die "missing $ENV_FILE (copy scripts/devices.example.env and fill it in)"
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  : "${BUNDLE_ID:?BUNDLE_ID not set in devices.local.env}"
  MAC_ROOT="${MAC_ROOT:-$HOME/Documents/cave-device}"
}

# target_of <device id> → "mac" or a UDID
target_of() {
  local var="DEVICE_$1"
  [[ -n "${!var:-}" ]] || die "DEVICE_$1 not set in devices.local.env"
  echo "${!var}"
}

DRY_RUN="${DRY_RUN:-0}"
# run <cmd…>: executes, or only prints with --dry-run
run() { if [[ "$DRY_RUN" == 1 ]]; then echo "    [dry-run] $*"; else "$@"; fi; }

devctl() { xcrun devicectl "$@"; }

# ios_put <udid> <local source> <container path>: copies (and overwrites) without deleting anything.
# Never pass devicectl's --remove-existing-content: copying a directory to Documents/pack with it
# emptied all of Documents (other models and the session logs), not just Documents/pack.
ios_put() {
  if [[ "$DRY_RUN" == 1 ]]; then echo "    [dry-run] devicectl copy $2 → $3"; return; fi
  devctl device copy to --device "$1" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source "$2" --destination "$3" >/dev/null
}

# ios_ls <udid> <container folder>: names in that folder (not recursive; a recursive listing of a
# container that holds several GB of weights is slow and was sometimes incomplete after a copy)
ios_ls() {
  devctl device info files --device "$1" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --subdirectory "$2" --no-recurse 2>/dev/null | awk 'NR > 3 {print $1}'
}

# ios_has <udid> <container path>: 0 if the path exists in the app container (retried before a miss counts)
ios_has() {
  local i
  for i in 1 2 3; do
    ios_ls "$1" "$(dirname "$2")" | grep -qxF "$(basename "$2")" && return 0
    sleep 3
  done
  return 1
}

json_get() { python3 -c "import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2]); print('' if v is None else v)" "$1" "$2"; }
