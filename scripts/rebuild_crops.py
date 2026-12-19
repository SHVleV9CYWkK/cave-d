"""Rebuilds the WildTrack candidate crops from the original dataset and checks them against the release.

The release contains no WildTrack pixels. Download WildTrack yourself from the EPFL CVLab page
(https://www.epfl.ch/labs/cvlab/data/data-wildtrack/), accept its terms, unpack it, then run from the
repository root:

  .venv/bin/python scripts/rebuild_crops.py --wildtrack /path/to/Wildtrack

Steps:
1. Checks the 3 214 dataset files the pipeline reads (2 800 frames, 400 annotation files, 14
   calibration files) against data/wildtrack/checksums/wildtrack_raw.sha256. A mismatch means a
   different dataset version; the script stops unless --force is given.
2. Re-runs the candidate step exactly as in the paper (`cave_analysis candidates --gt-boxes`: boxes
   from the annotations, enlarged by 10 %, letterboxed to 224 × 448, JPEG quality 85) into a scratch
   folder, and checks that its candidates.jsonl matches the released data/wildtrack/candidates.jsonl
   record for record.
3. Checks every crop against data/wildtrack/checksums/crops.sha256 and moves the crops to
   data/wildtrack/crops/. JPEG bytes depend on the OpenCV build; with the pinned requirements.txt they
   matched on the authors' Mac. If some differ, the crops are still written and the script exits with
   status 2; the candidate records of step 2 (boxes, zones, identities) were already confirmed.

After this, `cave_analysis embed --dir data/wildtrack` recomputes the image embeddings (optional
requirements-embed.txt) and `cave_analysis pack --dir data/wildtrack` builds the data packs that the
Evidence Bank tool and the device app read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "analysis"))

from cave_analysis.common import read_json  # noqa: E402
from cave_analysis.prep import candidates, datasets  # noqa: E402


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_sums(p: pathlib.Path) -> dict[str, str]:
    out = {}
    for line in p.read_text().splitlines():
        h, name = line.split("  ", 1)
        out[name] = h
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--wildtrack", required=True, help="unpacked WildTrack folder (contains Image_subsets/)")
    ap.add_argument("--data", default="data/wildtrack", help="released WildTrack data folder")
    ap.add_argument("--force", action="store_true", help="continue after raw-file checksum mismatches")
    a = ap.parse_args()
    root, data = pathlib.Path(a.wildtrack), pathlib.Path(a.data)

    raw = read_sums(data / "checksums" / "wildtrack_raw.sha256")
    bad = [n for n, h in raw.items() if not (root / n).exists() or sha256(root / n) != h]
    print(f"[1/3] dataset files: {len(raw) - len(bad)} of {len(raw)} match")
    for n in bad[:10]:
        print("      mismatch or missing:", n)
    if bad and not a.force:
        print("stopping: the dataset differs from the one used in the paper (use --force to continue)")
        return 1

    ds = datasets.load("wildtrack", root)
    zones = read_json(data / "zones.json")["zones"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        n = candidates.build(ds, zones, tmp, detections=None)
        mine = [json.loads(line) for line in open(tmp / "candidates.jsonl")]
        ref = [json.loads(line) for line in open(data / "candidates.jsonl")]
        diff = sum(1 for x, y in zip(mine, ref) if {k: v for k, v in x.items() if k != "bytes"}
                   != {k: v for k, v in y.items() if k != "bytes"})
        same_len = len(mine) == len(ref)
        print(f"[2/3] candidates: {n} rebuilt, {len(ref)} released, {diff} records differ"
              f"{'' if same_len else ' (counts differ)'}")
        if diff or not same_len:
            print("stopping: candidate records differ from the release")
            return 1

        sums = read_sums(data / "checksums" / "crops.sha256")
        mismatched = [r["crop"] for r in mine if sha256(tmp / r["crop"]) != sums[r["crop"]]]
        print(f"[3/3] crops: {len(sums) - len(mismatched)} of {len(sums)} byte-identical")
        if mismatched:
            print(f"      {len(mismatched)} crops differ in JPEG bytes (OpenCV / libjpeg version). "
                  "Byte-level checksums cannot confirm them; pixel differences cannot be checked "
                  "without the original crops. Install the pinned analysis/requirements.txt to match.")
        dest = data / "crops"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(tmp / "crops"), dest)
    print(f"crops written to {dest}")
    return 0 if not mismatched else 2


if __name__ == "__main__":
    sys.exit(main())
