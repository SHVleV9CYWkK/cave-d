"""scripts/run_queue.py: status parsing and the nominal time carried over from a session."""

import importlib.util

import pandas as pd

from cave_analysis.common import REPO

spec = importlib.util.spec_from_file_location("run_queue", REPO / "scripts" / "run_queue.py")
rq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq)


def test_parse_status():
    out = ("device 0  model Qwen3-VL-8B  cameras [0, 1]  build 904b5bca72  thermal 0  state idle  model_sha 3ccd239acb7e\n"
           "device 3  model Qwen3-VL-2B  cameras [6]  build 904b5bca72  thermal 2  state idle  model_sha 1f45c1454703\n"
           "device 2  model Qwen3-VL-4B  cameras [4, 5]  build 904b5bca72  thermal ?  state ?  model_sha ?\n"
           "no devices found\n")
    assert rq.parse_status(out) == {0: 0, 3: 2, 2: None}


def test_trailing_nominal_min():
    m = 60_000
    s = pd.DataFrame({"dev": [0, 0, 0, 1, 1, 1], "t": [0, 5 * m, 20 * m, 100, 4 * m + 100, 20 * m + 100],
                      "thermal": [0, 0, 0, 1, 2, 0]})
    assert rq.trailing_nominal_min(s) == 16.0          # dev1 last hot 16 min before its end
    s["thermal"] = 0
    assert rq.trailing_nominal_min(s) == 20.0
    assert rq.trailing_nominal_min(s.iloc[0:0]) == 0.0
