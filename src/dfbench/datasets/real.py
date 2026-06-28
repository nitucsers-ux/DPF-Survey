"""Loaders for the public benchmark datasets.

These read **pre-extracted face crops** laid out on disk as::

    <root>/<split>/real/*.png
    <root>/<split>/fake/*.png

Use ``scripts/extract_faces.py`` to turn the official video releases into this
layout (it wraps OpenCV/dlib face detection). We deliberately do *not* bundle
any dataset: each is gated behind its own licence/EULA. The table below records
where to request access; the loaders are intentionally identical because, once
faces are extracted, the only thing that differs is the directory.

================  ===================================================
Dataset           Access
================  ===================================================
FaceForensics++   https://github.com/ondyari/FaceForensics  (EULA)
Celeb-DF (v2)     https://github.com/yuezunli/celeb-deepfakeforensics
DFDC              https://ai.meta.com/datasets/dfdc/
DeeperForensics   https://github.com/EndlessSora/DeeperForensics-1.0
WildDeepfake      https://github.com/OpenTAI/wild-deepfake
================  ===================================================
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import cv2

from .base import FAKE, REAL, DeepfakeDataset, Sample
from ..utils import DATASETS, get_logger

LOG = get_logger()
_IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class FolderDeepfakeDataset(DeepfakeDataset):
    """Generic image-folder loader shared by all real datasets."""

    name = "folder"

    def __init__(self, root: str, image_size: int = 128,
                 max_per_class: int | None = None) -> None:
        super().__init__(image_size=image_size)
        self.root = Path(root)
        self.max_per_class = max_per_class

    def _load_dir(self, d: Path, label: int, split: str) -> List[Sample]:
        if not d.exists():
            return []
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in _IMG_EXT)
        if self.max_per_class:
            files = files[: self.max_per_class]
        out: List[Sample] = []
        for p in files:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                LOG.warning("could not read %s; skipping", p)
                continue
            bgr = cv2.resize(bgr, (self.image_size, self.image_size))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            out.append(Sample(image=rgb, label=label, source=d.parent.name,
                              sample_id=f"{split}_{p.stem}"))
        return out

    def _load_split(self, split: str) -> List[Sample]:
        base = self.root / split
        samples = (self._load_dir(base / "real", REAL, split)
                   + self._load_dir(base / "fake", FAKE, split))
        return samples


@DATASETS.register("faceforensics")
class FaceForensicsPP(FolderDeepfakeDataset):
    name = "faceforensics++"


@DATASETS.register("celebdf")
class CelebDF(FolderDeepfakeDataset):
    name = "celeb-df"


@DATASETS.register("dfdc")
class DFDC(FolderDeepfakeDataset):
    name = "dfdc"


@DATASETS.register("folder")
class GenericFolder(FolderDeepfakeDataset):
    name = "folder"
