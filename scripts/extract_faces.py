#!/usr/bin/env python3
"""Extract aligned face crops from deepfake-dataset videos.

The public benchmarks (FaceForensics++, Celeb-DF, DFDC, ...) ship as *videos*.
Detectors in this repo consume *face crops* laid out as::

    <out_root>/<split>/real/*.png
    <out_root>/<split>/fake/*.png

This script samples frames from every video, detects the largest face with
OpenCV's Haar cascade (no heavyweight dependency; swap in MTCNN/RetinaFace if
you have them), crops with margin, resizes, and writes PNGs in that layout so
that :class:`dfbench.datasets.real.FolderDeepfakeDataset` can read them.

Examples
--------
FaceForensics++ (real originals vs. all manipulation methods)::

    python scripts/extract_faces.py \
        --real  data/ff++/original_sequences/youtube/c23/videos \
        --fake  data/ff++/manipulated_sequences/*/c23/videos \
        --out   data/ff++_faces --split train --frames 16 --size 256

Celeb-DF v2::

    python scripts/extract_faces.py \
        --real data/celebdf/Celeb-real --fake data/celebdf/Celeb-synthesis \
        --out data/celebdf_faces --split test --frames 16

Notes
-----
* This is deliberately dependency-light and CPU-only. For research-grade
  alignment use a landmark detector; the loaders here only assume a centered
  face crop.
* Frames are sampled uniformly across the clip to avoid temporal redundancy.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import cv2


def _cascade() -> cv2.CascadeClassifier:
    path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    clf = cv2.CascadeClassifier(path)
    if clf.empty():
        raise RuntimeError(f"could not load Haar cascade from {path}")
    return clf


def _largest_face(gray, clf, margin: float = 0.30):
    faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                 minSize=(64, 64))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    mx, my = int(w * margin), int(h * margin)
    H, W = gray.shape[:2]
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(W, x + w + mx), min(H, y + h + my)
    return x0, y0, x1, y1


def _iter_videos(patterns: list[str]):
    for pat in patterns:
        for p in glob.glob(pat):
            if Path(p).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
                yield p


def extract(video_paths, out_dir: Path, label: str, clf, frames: int, size: int):
    dst = out_dir / label
    dst.mkdir(parents=True, exist_ok=True)
    n_written = 0
    for vp in video_paths:
        cap = cv2.VideoCapture(vp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        idxs = {int(i) for i in
                (total * (k + 0.5) / frames for k in range(frames))}
        stem = Path(vp).stem
        f = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if f in idxs:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                box = _largest_face(gray, clf)
                if box is not None:
                    x0, y0, x1, y1 = box
                    crop = cv2.resize(frame[y0:y1, x0:x1], (size, size))
                    cv2.imwrite(str(dst / f"{stem}_{f:05d}.png"), crop)
                    n_written += 1
            f += 1
        cap.release()
    print(f"  [{label}] wrote {n_written} crops to {dst}")
    return n_written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", nargs="+", required=True,
                    help="glob(s) for genuine videos")
    ap.add_argument("--fake", nargs="+", required=True,
                    help="glob(s) for manipulated videos")
    ap.add_argument("--out", required=True, help="output root")
    ap.add_argument("--split", default="train",
                    choices=["train", "val", "test"])
    ap.add_argument("--frames", type=int, default=16,
                    help="frames sampled per video")
    ap.add_argument("--size", type=int, default=256, help="output crop size")
    args = ap.parse_args()

    clf = _cascade()
    out_dir = Path(args.out) / args.split
    print(f"Extracting into {out_dir} ...")
    nr = extract(_iter_videos(args.real), out_dir, "real", clf,
                 args.frames, args.size)
    nf = extract(_iter_videos(args.fake), out_dir, "fake", clf,
                 args.frames, args.size)
    print(f"done: {nr} real + {nf} fake crops")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
