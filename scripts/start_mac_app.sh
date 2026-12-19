#!/usr/bin/env bash
# Starts the Release build of the macOS app (device 0) produced by scripts/install_app.sh,
# after quitting any running instance (including a Debug build started from Xcode).
#
#   scripts/start_mac_app.sh
source "$(dirname "$0")/lib.sh"
cd "$REPO"
load_env
APP="$REPO/data/.build-app/Build/Products/Release/CaveApp.app"
[[ -d "$APP" ]] || die "no Release build at $APP; run scripts/install_app.sh first"
info "build $(/usr/libexec/PlistBuddy -c 'Print :CaveGitCommit' "$APP/Contents/Info.plist")"
if pgrep -f "CaveApp.app/Contents/MacOS/CaveApp" >/dev/null; then
  info "quitting the running CaveApp"
  osascript -e "tell application id \"$BUNDLE_ID\" to quit" >/dev/null 2>&1 || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do pgrep -f "CaveApp.app/Contents/MacOS/CaveApp" >/dev/null || break; sleep 1; done
fi
open -n "$APP"
info "started; in the app: 'Load model and warm up' → 'Start node'"
