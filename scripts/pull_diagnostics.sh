#!/usr/bin/env bash
# Collects everything needed to diagnose an app failure on a device into
# data/diagnostics/dev<id>/: captured stderr files, memory-test logs, and the device's
# CaveApp crash and jetsam reports; also the E7 benchmark reports of the app buttons
# (logs/e7-*.json → e7/). Files already collected are skipped.
#
#   scripts/pull_diagnostics.sh <device id>
source "$(dirname "$0")/lib.sh"
cd "$REPO"
[[ $# -eq 1 ]] || die "usage: scripts/pull_diagnostics.sh <device id>"
ID="$1"; load_env
T="$(target_of "$ID")"
OUT="data/diagnostics/dev$ID"; mkdir -p "$OUT/stderr" "$OUT/memtest" "$OUT/reports" "$OUT/e7"
if [[ "$T" == mac ]]; then
  cp -n "$MAC_ROOT"/logs/stderr/*.log "$OUT/stderr/" 2>/dev/null || true
  for s in "$MAC_ROOT"/logs/g0-memtest-*; do [[ -d "$s" ]] && cp -Rn "$s" "$OUT/memtest/" 2>/dev/null || true; done
  cp -n ~/Library/Logs/DiagnosticReports/CaveApp-*.ips "$OUT/reports/" 2>/dev/null || true
  cp -n "$MAC_ROOT"/logs/e7-*.json "$OUT/e7/" 2>/dev/null || true
else
  files=$(devctl device info files --device "$T" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" 2>/dev/null)
  for p in $(echo "$files" | grep -oE "Documents/logs/stderr/stderr-[0-9]+\.log"); do
    f="$OUT/stderr/$(basename "$p")"; [[ -f "$f" ]] && continue
    devctl device copy from --device "$T" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
      --source "$p" --destination "$f" >/dev/null 2>&1 && echo "    $p"
  done
  for p in $(echo "$files" | grep -oE "Documents/logs/g0-memtest-[^/]+/dev[0-9]+\.jsonl"); do
    s=$(echo "$p" | cut -d/ -f3); [[ -f "$OUT/memtest/$s/$(basename "$p")" ]] && continue
    mkdir -p "$OUT/memtest/$s"
    devctl device copy from --device "$T" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
      --source "$p" --destination "$OUT/memtest/$s/$(basename "$p")" >/dev/null 2>&1 && echo "    $p"
  done
  for p in $(echo "$files" | grep -oE "Documents/logs/e7-[A-Za-z0-9-]+\.json"); do
    f="$OUT/e7/$(basename "$p")"; [[ -f "$f" ]] && continue
    devctl device copy from --device "$T" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
      --source "$p" --destination "$f" >/dev/null 2>&1 && echo "    $p"
  done
  for f in $(devctl device info files --device "$T" --domain-type systemCrashLogs 2>/dev/null | grep -oE "(CaveApp|JetsamEvent)-[0-9-]+\.ips" | sort -u); do
    [[ -f "$OUT/reports/$f" ]] && continue
    devctl device copy from --device "$T" --domain-type systemCrashLogs --source "$f" --destination "$OUT/reports/$f" >/dev/null 2>&1 && echo "    $f"
  done
fi
info "collected into $OUT"
echo "    stderr files: $(ls "$OUT/stderr" | wc -l | tr -d ' '), memory-test runs: $(ls "$OUT/memtest" | wc -l | tr -d ' '), reports: $(ls "$OUT/reports" | wc -l | tr -d ' '), E7 reports: $(ls "$OUT/e7" | wc -l | tr -d ' ')"
grep -h "Command buffer execution failed\|terminating due to" "$OUT"/stderr/*.log 2>/dev/null | sort | uniq -c || true
