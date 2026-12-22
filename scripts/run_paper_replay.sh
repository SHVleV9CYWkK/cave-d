#!/usr/bin/env bash
# Re-runs every Replay simulation of the paper from the released inputs, in the original order.
#
#   make build                          # release build of cave-replay
#   scripts/fetch_data.sh               # released inputs → data/ (no archives needed)
#   scripts/run_paper_replay.sh [THREADS]
#
# Writes data/results/<config>/ for the 104 configs below; scripts/reproduce_paper.sh then reads them
# when called as REPRODUCE_FROM=data/results scripts/reproduce_paper.sh. Every run is deterministic given its seed and
# independent of the thread count, so the CSV files must equal the released archives byte for byte.
#
# Machine time on the authors' Mac (M1 Pro, 10 cores, 9 threads, partly alongside other jobs):
# main runs ≈ 5.5 h, sensitivity ≈ 12 h, device 3 what-if ≈ 1 h, X1 ≈ 0.75 h, X2 ≈ 0.6 h, X3–X6 ≈ 5 h;
# about 26 h in all, and about 26 GB of CSV output.
set -euo pipefail
cd "$(dirname "$0")/.."
T=${1:-$(( $(sysctl -n hw.ncpu 2>/dev/null || nproc) - 1 ))}
REPLAY=.build/release/cave-replay
[[ -x $REPLAY ]] || { echo "build first: make build" >&2; exit 1; }
mkdir -p data/results/logs

run() {
  local c=$1
  [[ -f data/results/$c/run_meta.json ]] && { echo "skip $c (done)"; return; }
  echo "== $(date '+%F %T') start $c"
  local s=$(date +%s)
  $REPLAY run --config configs/$c.json --out data/results/$c --threads "$T" > data/results/logs/run_$c.log 2>&1
  echo "== $(date '+%F %T') done $c ($(( $(date +%s) - s )) s)"
}

# Pre-registered runs (docs/records/v2_runs.md §4)
for c in v2_trackC_q1 v2_e3_trackC v2_trackR v2_trackC_q0.5 v2_trackC_q0.75 v2_trackC_q0.9 \
         v2_e3_trackR e2_scale v2_scale_trackC; do run $c; done
# Sensitivity (§9): Track C q = 1 first, then Track R
for c in $(cd configs && ls v2_sens_C1_*.json v2_sens_R_*.json | grep -v mini_fast | sed 's/\.json$//'); do run $c; done
# Device 3 service-time what-if (§10.1)
for c in v2_sens_C1_mini_fast_truth v2_sens_C1_mini_fast_both v2_sens_E3C_mini_fast_truth v2_sens_E3C_mini_fast_both; do run $c; done
# X1 (§10.2)
for c in v2_trackC_q0.95 v2_trackC_q0.99; do run $c; done
# X2, scale-out at λ 0.005 / 0.05 (§10.3, added in v1.1)
run x2_scale_trackC
# X3–X6, exploratory (§11). The inputs of X3 and X4 are built from the released data (about 1 min).
if [[ ! -f data/wildtrack/x4_rates/t0.985_f0.1/judge.json || ! -f data/wildtrack/x3_attr/q1/judge.json ]]; then
  PYTHONPATH=analysis "${PY:-.venv/bin/python}" scripts/x_inputs.py x3 x4
fi
for c in $(cd configs && ls x3_*.json x4_*.json x6_*.json x5_*.json | sed 's/\.json$//'); do run $c; done
echo "== all done"
