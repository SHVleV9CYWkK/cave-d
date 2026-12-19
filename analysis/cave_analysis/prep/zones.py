"""Ground-zone partition.

The ground area is split into K axis-aligned rectangles (K ∈ 6..8) such that every zone is
covered by at least two cameras: a camera covers a zone when more than half of 25 points
sampled uniformly inside the zone project into its image (in front of the camera). Among
valid partitions, the one with the most balanced pedestrian occupancy (highest entropy) is
chosen. The result is frozen in zones.json and never changed afterwards.
"""

from __future__ import annotations

import itertools

import numpy as np

from .geometry import ground_to_image, zone_of


def _splits(lo: float, hi: float, n: int, values: np.ndarray | None) -> list[list[float]]:
    """Candidate cut lists: uniform, and occupancy quantiles."""
    out = [list(np.linspace(lo, hi, n + 1))]
    if values is not None and len(values) > n * 5:
        q = list(np.quantile(values, np.linspace(0, 1, n + 1)))
        q[0], q[-1] = lo, hi
        out.append(q)
    return out


def coverage(zone: dict, calibs, image_size, min_frac: float = 0.5, grid: int = 5) -> list[int]:
    xs = np.linspace(zone["xmin"], zone["xmax"], grid + 2)[1:-1]
    ys = np.linspace(zone["ymin"], zone["ymax"], grid + 2)[1:-1]
    pts = np.array(list(itertools.product(xs, ys)))
    W, H = image_size
    cams = []
    for c, cal in enumerate(calibs):
        uv, front = ground_to_image(pts, cal.K, cal.dist, cal.rvec, cal.tvec, cal.depth_sign)
        inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if inside.mean() > min_frac:
            cams.append(c)
    return cams


def search(bounds, calibs, image_size, positions: np.ndarray, Ks=(6, 7, 8), min_cams: int = 2) -> dict:
    """Returns the best valid partition: {"zones": [...], "coverage": {...}, "entropy": h}."""
    xmin, xmax, ymin, ymax = bounds
    best = None
    for K in Ks:
        for rows in range(1, K + 1):
            if K % rows:
                continue
            cols = K // rows
            for xc in _splits(xmin, xmax, cols, positions[:, 0] if len(positions) else None):
                for yc in _splits(ymin, ymax, rows, positions[:, 1] if len(positions) else None):
                    zones = [{"id": r * cols + c, "xmin": float(xc[c]), "xmax": float(xc[c + 1]),
                              "ymin": float(yc[r]), "ymax": float(yc[r + 1])}
                             for r in range(rows) for c in range(cols)]
                    cov = {z["id"]: coverage(z, calibs, image_size) for z in zones}
                    if any(len(v) < min_cams for v in cov.values()):
                        continue
                    occ = np.bincount([zone_of(x, y, zones) for x, y in positions if zone_of(x, y, zones) >= 0],
                                      minlength=K).astype(float)
                    p = occ / max(occ.sum(), 1)
                    h = float(-(p[p > 0] * np.log(p[p > 0])).sum())
                    if best is None or h > best["entropy"]:
                        best = {"K": K, "zones": zones, "coverage": {str(k): v for k, v in cov.items()},
                                "entropy": h, "occupancy": occ.tolist()}
    if best is None:
        raise RuntimeError("no partition gives every zone two covering cameras; relax Ks or bounds")
    return best
