"""WildTrack and MultiviewX loaders.

Layouts and ground-grid conventions follow the public releases (and the MVDet reference
loaders). ``check_calibration`` projects every annotated ground position into the images and
compares it with the bottom centre of the annotated box; run it once per dataset before any
experiment, since every zone and candidate depends on these conventions.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import xml.etree.ElementTree as ET

import numpy as np


@dataclasses.dataclass(frozen=True)
class Calib:
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    depth_sign: int = 1     # −1: scene at negative camera depth (MultiviewX extrinsics)


@dataclasses.dataclass
class Dataset:
    name: str
    root: pathlib.Path
    n_cams: int
    frames: list[int]
    image_size: tuple[int, int]            # (width, height)
    cam_names: list[str]
    units: str

    # ------------------------------------------------------------ files
    def image_path(self, frame: int, cam: int) -> pathlib.Path:
        if self.name == "wildtrack":
            return self.root / "Image_subsets" / f"C{cam + 1}" / f"{frame:08d}.png"
        return self.root / "Image_subsets" / f"C{cam + 1}" / f"{frame:04d}.png"

    def annotation_path(self, frame: int) -> pathlib.Path:
        if self.name == "wildtrack":
            return self.root / "annotations_positions" / f"{frame:08d}.json"
        return self.root / "annotations_positions" / f"{frame:05d}.json"

    # ------------------------------------------------------------ ground grid
    def pos_to_ground(self, pos: int) -> tuple[float, float]:
        if self.name == "wildtrack":        # 480 x 1440 grid, 2.5 cm cells, origin (-300, -900) cm
            gx, gy = pos % 480, pos // 480
            return -300.0 + 2.5 * gx, -900.0 + 2.5 * gy
        gx, gy = pos % 1000, pos // 1000    # MultiviewX: 1000 x 640 grid, 2.5 cm cells, metres
        return gx / 40.0, gy / 40.0

    def ground_bounds(self) -> tuple[float, float, float, float]:
        if self.name == "wildtrack":
            return -300.0, -300.0 + 2.5 * 480, -900.0, -900.0 + 2.5 * 1440
        return 0.0, 1000 / 40.0, 0.0, 640 / 40.0

    # ------------------------------------------------------------ calibration
    def calibration(self, cam: int) -> Calib:
        import cv2

        name = self.cam_names[cam]
        if self.name == "wildtrack":
            fs = cv2.FileStorage(str(self.root / "calibrations" / "intrinsic_zero" / f"intr_{name}.xml"),
                                 cv2.FILE_STORAGE_READ)
            K = fs.getNode("camera_matrix").mat()
            dist = fs.getNode("distortion_coefficients").mat()
            fs.release()
            tree = ET.parse(self.root / "calibrations" / "extrinsic" / f"extr_{name}.xml").getroot()
            rvec = np.array([float(x) for x in tree.find("rvec").text.split()], np.float64)
            tvec = np.array([float(x) for x in tree.find("tvec").text.split()], np.float64)
        else:
            fs = cv2.FileStorage(str(self.root / "calibrations" / "intrinsic" / f"intr_{name}.xml"),
                                 cv2.FILE_STORAGE_READ)
            K = fs.getNode("camera_matrix").mat()
            dist = fs.getNode("distortion_coefficients").mat()
            fs.release()
            fs = cv2.FileStorage(str(self.root / "calibrations" / "extrinsic" / f"extr_{name}.xml"),
                                 cv2.FILE_STORAGE_READ)
            rvec = fs.getNode("rvec").mat().reshape(3)
            tvec = fs.getNode("tvec").mat().reshape(3)
            fs.release()
        # MultiviewX (synthetic, Unity) extrinsics place the scene at negative camera depth;
        # verified with check_calibration: feet back-projected from different cameras agree
        # with the annotated ground positions only with this sign
        return Calib(np.asarray(K, np.float64), np.asarray(dist, np.float64).reshape(-1),
                     np.asarray(rvec, np.float64).reshape(3), np.asarray(tvec, np.float64).reshape(3),
                     depth_sign=-1 if self.name == "multiviewx" else 1)

    # ------------------------------------------------------------ annotations
    def annotations(self, frame: int) -> list[dict]:
        """[{pid, ground: (x, y), boxes: {cam: (x, y, w, h) in pixels}}]"""
        with open(self.annotation_path(frame), encoding="utf-8") as f:
            raw = json.load(f)
        out = []
        for p in raw:
            boxes = {}
            for v in p.get("views", []):
                if v.get("xmin", -1) < 0 or v.get("xmax", -1) <= v.get("xmin", 0):
                    continue
                boxes[int(v["viewNum"])] = (float(v["xmin"]), float(v["ymin"]),
                                            float(v["xmax"] - v["xmin"]), float(v["ymax"] - v["ymin"]))
            out.append({"pid": int(p["personID"]), "pos": int(p["positionID"]),
                        "ground": self.pos_to_ground(int(p["positionID"])), "boxes": boxes})
        return out


def load(name: str, root: str | pathlib.Path) -> Dataset:
    root = pathlib.Path(root)
    if name == "wildtrack":
        return Dataset("wildtrack", root, 7, list(range(0, 2000, 5)), (1920, 1080),
                       ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"], "cm")
    if name == "multiviewx":
        return Dataset("multiviewx", root, 6, list(range(400)), (1920, 1080),
                       [f"Camera{i}" for i in range(1, 7)], "m")
    raise ValueError(f"unknown dataset {name}")


def check_calibration(ds: Dataset, frames: list[int] | None = None) -> dict:
    """Median pixel distance between projected ground positions and box bottom centres."""
    from .geometry import ground_to_image

    frames = frames or ds.frames[:: max(1, len(ds.frames) // 20)]
    calibs = [ds.calibration(c) for c in range(ds.n_cams)]
    errs: dict[int, list[float]] = {c: [] for c in range(ds.n_cams)}
    for f in frames:
        for p in ds.annotations(f):
            for c, (x, y, w, h) in p["boxes"].items():
                cal = calibs[c]
                uv, front = ground_to_image(np.array([p["ground"]]), cal.K, cal.dist, cal.rvec, cal.tvec, cal.depth_sign)
                if front[0]:
                    errs[c].append(float(np.hypot(uv[0, 0] - (x + w / 2), uv[0, 1] - (y + h))))
    return {c: {"median_px": float(np.median(e)) if e else None, "n": len(e)} for c, e in errs.items()}


def list_images(ds: Dataset, out: str | pathlib.Path) -> int:
    """images.jsonl for ``cave-bank detect`` (absolute paths stay local; the file is not published)."""
    from ..common import write_jsonl

    rows = [{"frame": f, "camera": c, "path": str(ds.image_path(f, c))}
            for f in ds.frames for c in range(ds.n_cams) if ds.image_path(f, c).exists()]
    return write_jsonl(out, rows)
