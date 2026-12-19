"""Vision-language models of the testbed (mirror of Sources/CaveCore/Models.swift).

A model is identified by a one-byte tag; 0 means the device runs no VLM. Qwen3-VL keeps its
parameter scale as the tag (2 / 4 / 8); FastVLM, the registered second family (docs/records/prereg.md;
not admitted, 2026-12-14), uses 100 + 10 × billions (105 / 115 / 170); LFM2.5-VL, its fallback
(deviations 2026-12-14), uses 200 + 10 × billions (216 / 230).
"""

from __future__ import annotations

import re

# tag → (family, name, folder under data/models/ and the devices' models/)
REGISTRY: dict[int, tuple[str, str, str]] = {
    2: ("qwen3-vl", "Qwen3-VL-2B", "qwen3vl-2b-4bit"),
    4: ("qwen3-vl", "Qwen3-VL-4B", "qwen3vl-4b-4bit"),
    8: ("qwen3-vl", "Qwen3-VL-8B", "qwen3vl-8b-4bit"),
    105: ("fastvlm", "FastVLM-0.5B", "fastvlm-0.5b-4bit"),
    115: ("fastvlm", "FastVLM-1.5B", "fastvlm-1.5b-4bit"),
    170: ("fastvlm", "FastVLM-7B", "fastvlm-7b-4bit"),
    216: ("lfm2.5-vl", "LFM2.5-VL-1.6B", "lfm2.5-vl-1.6b-4bit"),
    230: ("lfm2.5-vl", "LFM2.5-VL-3B", "lfm2.5-vl-3b-4bit"),
}

# device → model tag (0 Mac, 1 iPad Air, 2 iPhone Air, 3 iPhone 13 mini); same roles in every family
# (LFM2.5-VL has no model larger than 3B: the Mac runs the iPads' 3B, as registered for the fallback)
FAMILIES: dict[str, dict[int, int]] = {
    "qwen3-vl": {0: 8, 1: 4, 2: 4, 3: 2},
    "fastvlm": {0: 170, 1: 115, 2: 115, 3: 105},
    "lfm2.5-vl": {0: 230, 1: 230, 2: 230, 3: 216},
}


def name(tag: int) -> str:
    if tag == 0:
        return "none"
    return REGISTRY[tag][1] if tag in REGISTRY else f"model{tag}"


def folder(tag: int) -> str:
    return REGISTRY[tag][2]


def tag_of(model: object, model_tag: object = None) -> int:
    """Model tag from a log's meta: the numeric `model_tag` if present, otherwise the `model`
    string, either a registry name ("Qwen3-VL-8B") or the older "<n>B" form ("8B", before
    the second family was added); "none" or anything unknown gives 0."""
    try:
        if model_tag is not None and model_tag == model_tag:          # not NaN
            return int(model_tag)
    except (TypeError, ValueError):
        pass
    s = str(model)
    for tag, (_, n, _) in REGISTRY.items():
        if s == n:
            return tag
    m = re.fullmatch(r"(\d+)B", s)
    return int(m.group(1)) if m else 0


def world_models(world: dict) -> list[int]:
    """Distinct model tags that run in a world.json (0 excluded), ascending."""
    return sorted({int(d["model"]) for d in world["devices"] if int(d["model"]) != 0})
