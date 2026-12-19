#!/bin/bash
# Evidence Bank and text-baseline files for one dataset, in the order of docs/PIPELINE.md §2:
# `cave-bank bank` for every tag, then `describe` for every tag, then `synth` for every tag.
# Every step resumes where it stopped, so the script can simply be started again after a stop.
#
#   caffeinate -dims scripts/run_bank.sh data/wildtrack 2 4 8
#   caffeinate -dims scripts/run_bank.sh data/wildtrack 105 115 170     # second family (prereg.md)
#
# Quit CaveApp on this Mac first: it keeps its own model in memory. Logs: <dataset dir>/logs/.
# synth reads the camera → model map from WORLD (default <dataset dir>/world.json; second family: its own world.json).
# STEPS limits the steps (default "bank describe synth"); SPLIT limits bank to one split (default all),
# e.g. the second-family admission banks on dev:  STEPS=bank SPLIT=dev scripts/run_bank.sh data/wildtrack 216 230
set -euo pipefail

[ $# -ge 2 ] || { echo "usage: $0 <dataset dir> <model tag>..." >&2; exit 2; }
D=$1; shift
BANK=${BANK:-data/.build-bank/Build/Products/Release/cave-bank}
[ -x "$BANK" ] || { echo "cave-bank not found at $BANK (set BANK=...)" >&2; exit 1; }
WORLD=${WORLD:-$D/world.json}
STEPS=${STEPS:-bank describe synth}
SPLIT=${SPLIT:-all}
mkdir -p "$D/logs"

folder() {
  case $1 in
    2) echo qwen3vl-2b-4bit ;; 4) echo qwen3vl-4b-4bit ;; 8) echo qwen3vl-8b-4bit ;;
    105) echo fastvlm-0.5b-4bit ;; 115) echo fastvlm-1.5b-4bit ;; 170) echo fastvlm-7b-4bit ;;
    216) echo lfm2.5-vl-1.6b-4bit ;; 230) echo lfm2.5-vl-3b-4bit ;;
    *) echo "unknown model tag $1" >&2; exit 2 ;;
  esac
}
for g in "$@"; do folder "$g" > /dev/null; done   # unknown tags stop here, before any run
for s in $STEPS; do
  case $s in bank|describe|synth) ;; *) echo "unknown step $s (bank, describe, synth)" >&2; exit 2 ;; esac
done

has() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

step() {  # step <name> <tag> <cave-bank arguments...>
  name=$1; g=$2; shift 2
  echo "== $(date '+%Y-%m-%d %H:%M:%S') $name $g"
  "$BANK" "$name" --model "data/models/$(folder "$g")" --model-tag "$g" "$@" 2>&1 | tee -a "$D/logs/${name}_$g.log"
}

if has bank; then
  for g in "$@"; do
    step bank "$g" --episodes "$D/episodes.jsonl" --pack "$D/pack_all" --split "$SPLIT" --out "$D/bank_$g.jsonl"
  done
fi
if has describe; then
  for g in "$@"; do
    step describe "$g" --episodes "$D/episodes.jsonl" --pack "$D/pack_all" --out "$D/descriptions_$g.jsonl"
  done
fi
if has synth; then
  for g in "$@"; do
    step synth "$g" --episodes "$D/episodes.jsonl" --pack "$D/pack_all" --world "$WORLD" \
         --descriptions "$D" --out "$D/synth_$g.jsonl"
  done
fi
echo "== $(date '+%Y-%m-%d %H:%M:%S') done: $STEPS (bank split $SPLIT) $*"
