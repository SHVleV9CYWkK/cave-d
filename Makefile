# Common tasks. Run from the repository root.
PY      ?= .venv/bin/python
REPLAY  := .build/release/cave-replay
export PYTHONPATH := analysis

.PHONY: help venv build test test-swift test-python smoke data crops paper replay-all device clean-smoke

help:
	@echo "venv         create .venv with the pinned analysis dependencies"
	@echo "build        release build of cave-replay and cave-controller"
	@echo "test         Swift and Python tests"
	@echo "smoke        synthetic end-to-end run (no datasets, no devices; about 4 min)"
	@echo "data         download the released data into data/ and verify checksums"
	@echo "crops        rebuild WildTrack crops from the original dataset (WILDTRACK=/path/to/Wildtrack)"
	@echo "paper        recompute every table and figure of the paper from the released data"
	@echo "replay-all   re-run every Replay simulation of the paper from scratch (about 26 h)"
	@echo "device       build CaveDevice and cave-bank (fetches MLX)"

venv:
	python3 -m venv .venv
	.venv/bin/pip install -r analysis/requirements.txt

build:
	swift build -c release --product cave-replay
	swift build -c release --product cave-controller

test-swift:
	swift test

test-python:
	cd analysis && ../$(PY) -m pytest -q

test: build test-swift test-python

smoke: build
	$(PY) -m cave_analysis synthetic --out data/synthetic
	$(PY) -m cave_analysis scale-worlds --world data/synthetic/world.json --out-dir data/synthetic/scale
	$(REPLAY) run --config configs/smoke_e2.json --out data/results/smoke_e2
	$(REPLAY) run --config configs/smoke_e3.json --out data/results/smoke_e3
	$(REPLAY) run --config configs/smoke_scale.json --out data/results/smoke_scale
	$(PY) -m cave_analysis report e2 --results data/results/smoke_e2 --episodes data/synthetic/episodes.jsonl
	$(PY) -m cave_analysis report e3 --results data/results/smoke_e3
	$(PY) -m cave_analysis scale-check --scale data/results/smoke_scale --e2 data/results/smoke_e2 --e3 data/results/smoke_e3
	$(PY) -m cave_analysis report scale --results data/results/smoke_scale
	$(REPLAY) decide-beliefs --config configs/smoke_e2.json --count 100 --out data/synthetic/decide_beliefs.json
	$(REPLAY) bench-decide --config configs/smoke_e2.json --beliefs data/synthetic/decide_beliefs.json --cameras 7,16 --calls 50 \
	    --out data/results/smoke_decide.json

data:
	scripts/fetch_data.sh

crops:
	@test -n "$(WILDTRACK)" || (echo "usage: make crops WILDTRACK=/path/to/Wildtrack"; exit 1)
	$(PY) scripts/rebuild_crops.py --wildtrack "$(WILDTRACK)"

paper:
	scripts/reproduce_paper.sh

replay-all: build
	scripts/run_paper_replay.sh

device:
	cd device && swift build

clean-smoke:
	rm -rf data/synthetic data/results/smoke_e2 data/results/smoke_e3 data/results/smoke_scale data/results/smoke_decide.json
