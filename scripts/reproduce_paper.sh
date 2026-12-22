#!/usr/bin/env bash
# Recomputes every table and figure of the paper from the released data, without re-running Replay.
#
#   scripts/fetch_data.sh                # once: released data → data/
#   scripts/reproduce_paper.sh           # ≈ 15–30 min on a laptop; writes data/reproduced/
#
# Inputs: data/ as released (Hugging Face dataset; see README.md). The Replay result archives in
# data/archives/replay_results/ are unpacked into data/reproduced/ and their report/ folders are
# deleted first, so every report below is computed afresh. Released summaries in data/results/ are
# never modified. At the end scripts/compare_results.py compares every reproduced table with the
# released one.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=analysis
PY=${PY:-.venv/bin/python}
CA="$PY -m cave_analysis"
# REPRODUCE_FROM=<dir>: use your own Replay runs (scripts/run_paper_replay.sh writes data/results/; copy
# or point there) instead of the released archives. Per-run reports are written into the run folders;
# summaries always go to data/reproduced/ and are compared with the released ones.
R=${REPRODUCE_FROM:-data/reproduced}     # Replay run folders
O=data/reproduced                         # summaries
mkdir -p "$R" "$O"

step() { echo; echo "== $(date '+%F %T') $*"; }

step "unpack Replay results"
[[ -n "${REPRODUCE_FROM:-}" ]] || for a in data/archives/replay_results/*.tar.zst; do
  n=$(basename "$a" .tar.zst)
  [[ -d "$R/$n" ]] || zstd -dc "$a" | tar -x -C "$R"
  rm -rf "$R/$n/report" "$R/$n"/*/*/report
done

step "confirmatory questions B1-B3 and q* (registered report)"
$CA v2-report --track-r $R/v2_trackR \
  --track-c 0.5=$R/v2_trackC_q0.5 0.75=$R/v2_trackC_q0.75 0.9=$R/v2_trackC_q0.9 1=$R/v2_trackC_q1 \
  --e3 $R/v2_e3_trackC --episodes data/wildtrack/episodes.jsonl --out $O/v2_report

step "descriptive reports per track"
for r in v2_trackR v2_trackC_q1 v2_trackC_q0.9 v2_trackC_q0.75 v2_trackC_q0.5; do
  $CA report e2 --results $R/$r --episodes data/wildtrack/episodes.jsonl --kappa data/profiles/kappa.json
done
for r in v2_e3_trackC v2_e3_trackR; do $CA report e3 --results $R/$r; done
$CA report scale --results $R/e2_scale --e2 $R/v2_trackR --e3 $R/v2_e3_trackR
$CA report scale --results $R/v2_scale_trackC --e2 $R/v2_trackC_q1
$CA report scale --results $R/x2_scale_trackC --e2 $R/v2_trackC_q1

step "judge leaderboard"
$CA judges --dir data/wildtrack --tags 2 4 8 216 230 105 115 --split test --out $O/v2_judges
$CA judges --dir data/wildtrack --tags 170 --split test --out $O/v2_judges_170

step "sensitivity, device 3 what-if, decomposition, X1"
SENS=$(ls -d $R/v2_sens_C1_* $R/v2_sens_R_* | grep -v mini_fast)     # the 30 runs of v2_runs.md §9
$PY scripts/v2_sensitivity.py --out $O/v2_sensitivity $SENS
$PY scripts/v2_sensitivity.py --out $O/v2_sens_mini $R/v2_trackC_q1 $R/v2_sens_C1_mini_fast_truth $R/v2_sens_C1_mini_fast_both
$PY - "$R" <<'PYEOF'
import json, pathlib, sys
from cave_analysis import v2
R = pathlib.Path(sys.argv[1])
out = {r: v2.b3(R / r) for r in ("v2_e3_trackC", "v2_sens_E3C_mini_fast_truth", "v2_sens_E3C_mini_fast_both")}
(pathlib.Path("data/reproduced") / "v2_sens_mini" / "b3.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
print(json.dumps(out, indent=1, default=float))
PYEOF
$PY scripts/v2_decomposition.py --out $O/v2_decomposition
$PY scripts/v2_x1_threshold.py --out $O/v2_x1 --judges $O/v2_judges/judges.json \
  0.5=$R/v2_trackC_q0.5 0.75=$R/v2_trackC_q0.75 0.9=$R/v2_trackC_q0.9 \
  0.95=$R/v2_trackC_q0.95 0.99=$R/v2_trackC_q0.99 1=$R/v2_trackC_q1

step "exploratory analyses X3-X7 and facts quoted in the paper"
$PY scripts/x_report.py x7 --runs $R --out $O/x_report
if [[ -d $R/x6_state_trackC ]]; then
  $PY scripts/x_report.py x3 x4 x5 x6 --runs $R --out $O/x_report
else
  echo "X3-X6: no runs in $R (not in this data release); scripts/run_paper_replay.sh creates them"
fi
for s in x_facts x_dev_test x_retrieval; do $PY scripts/$s.py $O/x_report > /dev/null; done

step "device experiments: E1, E6, E7"
$CA report e1 --sessions data/runs/*-E1-* --out $O/e1
$CA report e6 --sessions data/runs/*-E6-* --sim-root data/results/validate --out $O/e6
$CA report e7 --sessions data/runs/*-E6-* --out $O/e7
$PY scripts/v2_e6_queue.py --runs data/runs --sim data/results/validate --configs data/results/validate_configs --out $O/e6_queue

step "paper figures 3-7 and appendix figures (written to data/reproduced/figures)"
export CAVE_FIG_ROOTS=data/reproduced:data/results
$PY scripts/paper_figures.py --out $O/figures
$PY scripts/paper_figures_appendix.py --out $O/figures/appendix

step "compare with the released tables"
$PY scripts/compare_results.py --released data/results --reproduced $O
