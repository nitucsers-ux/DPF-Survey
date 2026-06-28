"""Cross-cutting utilities: deterministic seeding, config loading, logging,
and a tiny component registry used by the rest of the package."""
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np

LOGGER_NAME = "dfbench"


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                                datefmt="%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def set_global_seed(seed: int) -> None:
    """Seed every RNG we rely on, so a benchmark run is bit-for-bit repeatable
    on the classical detectors and as-repeatable-as-CUDA-allows on deep ones."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # only if torch is present
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:  # pragma: no cover - torch optional
        pass


# --------------------------------------------------------------------------- #
# Minimal registry: lets configs refer to models/datasets/features by name.   #
# --------------------------------------------------------------------------- #
class Registry:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._table: Dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[Callable], Callable]:
        def deco(obj: Callable) -> Callable:
            if name in self._table:
                raise KeyError(f"{self.kind} '{name}' already registered")
            self._table[name] = obj
            return obj

        return deco

    def build(self, name: str, **kwargs: Any) -> Any:
        if name not in self._table:
            raise KeyError(
                f"unknown {self.kind} '{name}'. available: {sorted(self._table)}"
            )
        return self._table[name](**kwargs)

    def available(self) -> list[str]:
        return sorted(self._table)


MODELS = Registry("model")
FEATURES = Registry("feature-extractor")
DATASETS = Registry("dataset")


@dataclass
class RunConfig:
    """Typed view over a YAML config. Unknown keys are kept in ``extra``."""

    seed: int = 1234
    dataset: Dict[str, Any] = field(default_factory=dict)
    feature: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    train: Dict[str, Any] = field(default_factory=dict)
    eval: Dict[str, Any] = field(default_factory=dict)
    output_dir: str = "results"
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | os.PathLike) -> "RunConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kwargs = {k: v for k, v in raw.items() if k in known}
        extra = {k: v for k, v in raw.items() if k not in known}
        return cls(extra=extra, **kwargs)

    def ensure_output_dir(self) -> Path:
        p = Path(self.output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
