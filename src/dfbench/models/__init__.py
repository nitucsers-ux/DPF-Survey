"""Detector registry and builder."""
from __future__ import annotations

from typing import Any

from ..utils import MODELS
from .base import Detector
from .classical import FeatureDetector  # noqa: F401  (registers names)
from .deep import DeepDetector, torch_available  # noqa: F401

__all__ = ["build_model", "Detector", "FeatureDetector", "DeepDetector",
           "torch_available"]


def build_model(name: str, **kwargs: Any) -> Detector:
    return MODELS.build(name, **kwargs)
