"""Common detector interface.

Every detector -- classical or deep -- exposes the same four methods so the
trainer and evaluator are model-agnostic::

    det.fit(images, labels)            # images: NxHxWx3 uint8
    proba = det.predict_proba(images)  # -> (N,) prob. of FAKE
    det.save(path); Detector.load(path)
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np


class Detector:
    name = "base"
    requires_torch = False

    def fit(self, images: np.ndarray, labels: np.ndarray) -> "Detector":
        raise NotImplementedError

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """Return P(fake) in [0,1] for each image."""
        raise NotImplementedError

    def predict(self, images: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(images) >= threshold).astype(np.int64)

    # default pickle-based persistence; deep models override.
    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "Detector":
        with open(path, "rb") as fh:
            return pickle.load(fh)

    def config(self) -> dict[str, Any]:
        return {"name": self.name}
