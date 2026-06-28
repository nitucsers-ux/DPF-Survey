"""Dataset abstractions shared by every loader.

A detector never sees a raw dataset directory; it sees a stream of
``Sample`` objects (an image plus a binary label, ``0`` = real, ``1`` = fake)
and a ``split`` tag. This indirection is what lets the *same* training and
evaluation code run on a synthetic toy set and on FaceForensics++ alike.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Sequence, Tuple

import numpy as np

REAL, FAKE = 0, 1
LABEL_NAMES = {REAL: "real", FAKE: "fake"}


@dataclass
class Sample:
    image: np.ndarray            # HxWx3 uint8 RGB
    label: int                   # 0 real, 1 fake
    source: str = ""             # manipulation method / provenance tag
    sample_id: str = ""

    def __post_init__(self) -> None:
        if self.image.dtype != np.uint8:
            self.image = np.clip(self.image, 0, 255).astype(np.uint8)
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError(f"expected HxWx3 image, got shape {self.image.shape}")
        if self.label not in (REAL, FAKE):
            raise ValueError(f"label must be 0 or 1, got {self.label}")


class DeepfakeDataset:
    """Base class. Subclasses implement :meth:`_load_split`."""

    name: str = "base"

    def __init__(self, image_size: int = 128) -> None:
        self.image_size = image_size

    # -- to be implemented by subclasses ----------------------------------- #
    def _load_split(self, split: str) -> List[Sample]:
        raise NotImplementedError

    # -- public API -------------------------------------------------------- #
    def split(self, split: str) -> List[Sample]:
        assert split in ("train", "val", "test"), split
        samples = self._load_split(split)
        if not samples:
            raise RuntimeError(
                f"dataset '{self.name}' returned 0 samples for split '{split}'. "
                "If this is a real dataset, check that the data root is populated."
            )
        return samples

    def arrays(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return (images NxHxWx3 uint8, labels N,) for a split."""
        samples = self.split(split)
        x = np.stack([s.image for s in samples], axis=0)
        y = np.asarray([s.label for s in samples], dtype=np.int64)
        return x, y

    def iter_split(self, split: str) -> Iterator[Sample]:
        yield from self.split(split)

    def class_balance(self, split: str) -> dict:
        _, y = self.arrays(split)
        return {LABEL_NAMES[int(c)]: int((y == c).sum()) for c in (REAL, FAKE)}


def stratified_indices(labels: Sequence[int], frac: float,
                       rng: np.random.Generator) -> np.ndarray:
    """Stratified subsample preserving class ratio -- used for data-fraction
    ablations (cf. the low-data regime experiments in the paper)."""
    labels = np.asarray(labels)
    keep: List[int] = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n = max(1, int(round(len(idx) * frac)))
        keep.extend(idx[:n].tolist())
    keep_arr = np.asarray(sorted(keep))
    return keep_arr
