"""MobileCLIP embeddings. Image embeddings do not depend on the query, so they are
computed once per crop; text embeddings once per query text. Both are stored as float16 —
the exact values the devices use. The open_clip variant must match the Core ML image encoder
used on the devices (E7 timing only), otherwise the spaces differ.

Requires the optional dependencies in ``requirements-embed.txt`` (torch, open_clip_torch).
"""

from __future__ import annotations

import pathlib

import numpy as np

MODEL = "MobileCLIP-S2"
PRETRAINED = "datacompdr"


def _model(device: str | None = None):
    import open_clip
    import torch

    dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    return model.to(dev).eval(), preprocess, open_clip.get_tokenizer(MODEL), dev


def image_embeddings(paths: list[pathlib.Path], batch: int = 64) -> np.ndarray:
    import torch
    from PIL import Image

    model, preprocess, _, dev = _model()
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(dev)
            out.append(torch.nn.functional.normalize(model.encode_image(x), dim=-1).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def text_embeddings(texts: list[str]) -> np.ndarray:
    import torch

    model, _, tok, dev = _model()
    with torch.no_grad():
        e = model.encode_text(tok(texts).to(dev))
        return torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy().astype(np.float16)


def save(arr: np.ndarray, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.astype("<f2").tofile(path)


def load(path: pathlib.Path, dim: int) -> np.ndarray:
    return np.fromfile(path, dtype="<f2").reshape(-1, dim)
