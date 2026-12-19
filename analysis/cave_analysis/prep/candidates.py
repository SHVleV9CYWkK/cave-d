"""Candidates and crops.

For every (frame, camera): person boxes (Apple Vision detections from ``cave-bank detect``, or
ground-truth boxes for the detector ablation) → foot point (bottom centre, undistorted) →
ground (z = 0) → zone. Each box is matched to ground truth by Hungarian IoU ≥ 0.5 to obtain an
identity (pid = −1 otherwise); the pid is used only for fitting and evaluation and never
reaches the devices. Crops are expanded by 10 %, letterboxed to 224 × 448 and saved as JPEG
(quality 85).
"""

from __future__ import annotations

import pathlib

import numpy as np

from ..common import iter_jsonl, write_jsonl
from .datasets import Dataset
from .geometry import foot_to_ground, match_boxes, zone_of

CROP_W, CROP_H = 224, 448


def letterbox_crop(img: np.ndarray, box_px, expand: float = 0.10) -> np.ndarray:
    import cv2

    H, W = img.shape[:2]
    x, y, w, h = box_px
    cx, cy = x + w / 2, y + h / 2
    w2, h2 = w * (1 + expand), h * (1 + expand)
    x0, y0 = int(max(0, round(cx - w2 / 2))), int(max(0, round(cy - h2 / 2)))
    x1, y1 = int(min(W, round(cx + w2 / 2))), int(min(H, round(cy + h2 / 2)))
    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        patch = np.zeros((2, 1, 3), np.uint8)
    s = min(CROP_W / patch.shape[1], CROP_H / patch.shape[0])
    nw, nh = max(1, int(round(patch.shape[1] * s))), max(1, int(round(patch.shape[0] * s)))
    resized = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((CROP_H, CROP_W, 3), np.uint8)
    ox, oy = (CROP_W - nw) // 2, (CROP_H - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def build(ds: Dataset, zones: list[dict], out_dir: pathlib.Path, detections: pathlib.Path | None,
          min_conf: float = 0.3, min_height: float = 0.04, write_crops: bool = True) -> int:
    """Writes ``candidates.jsonl`` and ``crops/``; returns the number of candidates."""
    import cv2

    calibs = [ds.calibration(c) for c in range(ds.n_cams)]
    W, H = ds.image_size
    dets: dict[tuple[int, int], list] = {}
    if detections is not None:
        for r in iter_jsonl(detections):
            dets[(int(r["frame"]), int(r["camera"]))] = [b for b in r["boxes"] if b[4] >= min_conf and b[3] >= min_height]
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in ds.frames:
        ann = ds.annotations(f)
        for c in range(ds.n_cams):
            gts = [(p["pid"], p["boxes"][c]) for p in ann if c in p["boxes"]]
            if detections is None:
                boxes = [(b[0], b[1], b[2], b[3], 1.0) for _, b in gts]                 # GT-box ablation
            else:
                boxes = [(b[0] * W, b[1] * H, b[2] * W, b[3] * H, b[4]) for b in dets.get((f, c), [])]
            boxes.sort(key=lambda b: (b[0], b[1]))                                      # stable candidate ids
            match = match_boxes([b[:4] for b in boxes], [g for _, g in gts])
            img = None
            for i, b in enumerate(boxes):
                x, y, w, h, conf = b
                cal = calibs[c]
                g = foot_to_ground(x + w / 2, y + h, cal.K, cal.dist, cal.rvec, cal.tvec, cal.depth_sign)
                z = zone_of(g[0], g[1], zones) if g else -1
                crop_rel = f"crops/{f}_{c}_{i}.jpg"
                nbytes = None
                if write_crops:
                    if img is None:
                        img = cv2.imread(str(ds.image_path(f, c)))
                    ok, enc = cv2.imencode(".jpg", letterbox_crop(img, (x, y, w, h)), [cv2.IMWRITE_JPEG_QUALITY, 85])
                    (out_dir / crop_rel).write_bytes(enc.tobytes())
                    nbytes = int(len(enc))
                rows.append({"frame": f, "camera": c, "cand": i, "zone": z,
                             "bbox": [x / W, y / H, w / W, h / H], "conf": float(conf),
                             "pid": gts[match[i]][0] if match[i] >= 0 else -1,
                             "ground": list(g) if g else None, "crop": crop_rel, "bytes": nbytes})
    return write_jsonl(out_dir / "candidates.jsonl", rows)
