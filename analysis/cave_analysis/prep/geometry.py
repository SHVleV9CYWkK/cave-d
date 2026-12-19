"""Camera geometry: foot point → ground plane, zone lookup, IoU matching."""

from __future__ import annotations

import numpy as np


def foot_to_ground(u: float, v: float, K: np.ndarray, dist: np.ndarray, rvec: np.ndarray,
                   tvec: np.ndarray, depth_sign: int = 1) -> tuple[float, float] | None:
    """Image pixel (u, v) → ground coordinates (x, y) on z = 0, in calibration units.

    Returns None if the viewing ray does not hit the ground in front of the camera.
    ``depth_sign`` = −1 for calibrations whose scene lies at negative camera depth
    (MultiviewX); perspective projection is unchanged by that flip.
    """
    import cv2

    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    t = np.asarray(tvec, np.float64).reshape(3)
    p = cv2.undistortPoints(np.array([[[u, v]]], np.float64), np.asarray(K, np.float64),
                            np.asarray(dist, np.float64)).reshape(2)
    d = R.T @ np.array([p[0], p[1], 1.0])       # ray direction (world)
    c = -R.T @ t                                # camera centre (world)
    if abs(d[2]) < 1e-12:
        return None
    s = -c[2] / d[2]
    if s * depth_sign <= 0:
        return None
    X = c + s * d
    return float(X[0]), float(X[1])


def ground_to_image(points_xy: np.ndarray, K: np.ndarray, dist: np.ndarray, rvec: np.ndarray,
                    tvec: np.ndarray, depth_sign: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Projects ground points (n, 2) → pixels (n, 2); also returns a mask of points in front
    (see ``foot_to_ground`` for ``depth_sign``)."""
    import cv2

    pts = np.c_[np.asarray(points_xy, np.float64), np.zeros(len(points_xy))]
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    cam = (R @ pts.T).T + np.asarray(tvec, np.float64).reshape(1, 3)
    front = cam[:, 2] * depth_sign > 0
    img, _ = cv2.projectPoints(pts, np.asarray(rvec, np.float64), np.asarray(tvec, np.float64),
                               np.asarray(K, np.float64), np.asarray(dist, np.float64))
    return img.reshape(-1, 2), front


def zone_of(x: float, y: float, zones: list[dict]) -> int:
    for z in zones:
        if z["xmin"] <= x < z["xmax"] and z["ymin"] <= y < z["ymax"]:
            return int(z["id"])
    return -1


def iou(a, b) -> float:
    """Boxes as (x, y, w, h)."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def match_boxes(dets: list, gts: list, thr: float = 0.5) -> list[int]:
    """Hungarian matching by IoU; returns, for every detection, the index of its matched
    ground-truth box or -1."""
    from scipy.optimize import linear_sum_assignment

    out = [-1] * len(dets)
    if not dets or not gts:
        return out
    M = np.array([[iou(d, g) for g in gts] for d in dets])
    r, c = linear_sum_assignment(-M)
    for i, j in zip(r, c):
        if M[i, j] >= thr:
            out[i] = int(j)
    return out
