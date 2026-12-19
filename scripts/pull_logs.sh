#!/usr/bin/env bash
# Fallback log retrieval when cave-controller could not collect a device's log (e.g. the app
# was killed). Normal sessions are collected by `cave-controller run`.
#
#   scripts/pull_logs.sh <session id> [device id …]       (default: all devices in devices.local.env)
source "$(dirname "$0")/lib.sh"
cd "$REPO"
[[ $# -ge 1 ]] || die "usage: scripts/pull_logs.sh <session id> [device id ...]"
SESSION="$1"; shift
load_env
[[ $# -gt 0 ]] || set -- $(compgen -A variable DEVICE_ | sed 's/DEVICE_//' | sort -n)
OUT="data/runs/$SESSION"
mkdir -p "$OUT"
for ID in "$@"; do
  TARGET="$(target_of "$ID")"
  if [[ "$TARGET" == "mac" ]]; then
    src="$MAC_ROOT/logs/$SESSION/dev$ID.jsonl"
    [[ -f "$src" ]] && cp "$src" "$OUT/" && info "device $ID: copied" || echo "device $ID: no log at $src"
  else
    if devctl device copy from --device "$TARGET" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
         --source "Documents/logs/$SESSION/dev$ID.jsonl" --destination "$OUT/dev$ID.jsonl" >/dev/null 2>&1; then
      info "device $ID: copied"
    else
      echo "device $ID: no log for $SESSION"
    fi
  fi
done
[[ -f "$OUT/session.json" ]] || [[ ! -f "data/sessions/$SESSION.json" ]] || cp "data/sessions/$SESSION.json" "$OUT/session.json"
ls -la "$OUT"
