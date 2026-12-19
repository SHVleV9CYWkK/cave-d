#!/usr/bin/env bash
# Builds the CAVE-D app ONCE in Release from the current commit and installs that build on the
# devices, so every device runs the same traceable binary (the commit is stamped into the app
# and written into every session log). App data (packs, models, logs) is kept.
#
#   scripts/install_app.sh [--allow-dirty] [--build-only] [device ids…]   (default: all devices)
#
# iOS / iPadOS devices: installed with `xcrun devicectl` (connected, unlocked).
# Mac (device "mac"): built into data/.build-app; quit any running CaveApp and start this one
# (the script prints the command). Release, not Debug: Debug Swift code inflates decision times.
source "$(dirname "$0")/lib.sh"
cd "$REPO"
ALLOW_DIRTY=0; BUILD_ONLY=0; IDS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    --build-only) BUILD_ONLY=1; shift ;;
    *) IDS+=("$1"); shift ;;
  esac
done
load_env
[[ ${#IDS[@]} -gt 0 ]] || IDS=($(compgen -A variable DEVICE_ | sed 's/DEVICE_//' | sort -n))
if [[ -n "$(git status --porcelain --untracked-files=no)" && $ALLOW_DIRTY -ne 1 ]]; then
  die "uncommitted changes: commit first so the build is traceable (or pass --allow-dirty for a test build)"
fi
EXPECT="$(git describe --always --dirty --abbrev=40)"
DD="$REPO/data/.build-app"
PROJECT=device/App/CaveApp.xcodeproj

need_ios=0; need_mac=0
for id in "${IDS[@]}"; do [[ "$(target_of "$id")" == mac ]] && need_mac=1 || need_ios=1; done

build() {   # build <destination> <products subdir>
  info "building Release for $1 (first build compiles MLX; later builds are incremental)"
  xcodebuild -project "$PROJECT" -scheme CaveApp -configuration Release -destination "$1" \
    -derivedDataPath "$DD" -allowProvisioningUpdates build -quiet
  local app="$DD/Build/Products/$2/CaveApp.app"
  local plist="$app/Info.plist"; [[ -f "$plist" ]] || plist="$app/Contents/Info.plist"
  local stamp; stamp="$(/usr/libexec/PlistBuddy -c 'Print :CaveGitCommit' "$plist")"
  [[ "$stamp" == "$EXPECT" ]] || die "build stamp '$stamp' != expected '$EXPECT'"
  echo "    build $stamp"
  APP="$app"
}

if [[ $need_ios -eq 1 ]]; then
  build 'generic/platform=iOS' Release-iphoneos
  IOS_APP="$APP"
fi
if [[ $need_mac -eq 1 ]]; then
  build 'platform=macOS' Release
  MAC_APP="$APP"
fi
[[ $BUILD_ONLY -eq 1 ]] && { info "build only: nothing installed"; exit 0; }

FAILED=()
for id in "${IDS[@]}"; do
  t="$(target_of "$id")"
  if [[ "$t" == mac ]]; then
    info "device $id (Mac): built; start it with scripts/start_mac_app.sh"
  else
    info "device $id: installing"
    if devctl device install app --device "$t" "$IOS_APP" >/dev/null 2>&1; then echo "    ok"
    else echo "    FAILED (unlock the device / check the cable or network pairing, then: scripts/install_app.sh $id)"; FAILED+=("$id"); fi
  fi
done
[[ ${#FAILED[@]} -eq 0 ]] || { echo "not installed on: ${FAILED[*]}"; exit 1; }
info "on every device: open the app → 'Load model and warm up' → 'Start node'; then cave-controller status"
