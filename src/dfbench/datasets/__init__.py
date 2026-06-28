"""Dataset registry and builder."""
from __future__ import annotations

from typing import Any

from ..utils import DATASETS
from .base import FAKE, LABEL_NAMES, REAL, DeepfakeDataset, Sample, stratified_indices
from .real import CelebDF, DFDC, FaceForensicsPP, GenericFolder  # noqa: F401
from .synthetic import SyntheticFaces  # noqa: F401

__all__ = [
    "build_dataset", "DeepfakeDataset", "Sample",
    "REAL", "FAKE", "LABEL_NAMES", "stratified_indices",
]


def build_dataset(name: str, **kwargs: Any) -> DeepfakeDataset:
    return DATASETS.build(name, **kwargs)
