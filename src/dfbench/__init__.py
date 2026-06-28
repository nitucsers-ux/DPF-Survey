"""dfbench: a reproducible benchmark for deepfake detection and prevention.

This package provides a unified, modular pipeline for:
  * loading public deepfake datasets (FaceForensics++, Celeb-DF, DFDC, ...)
    behind a single ``Dataset`` interface, plus a self-contained *synthetic*
    dataset so the whole pipeline runs end-to-end with no downloads;
  * extracting forensic features (frequency / DCT / co-occurrence / spatial);
  * training and evaluating detectors (lightweight classical detectors that
    run on CPU, and optional deep models -- Xception / EfficientNet / ViT --
    that activate when PyTorch and a GPU are available);
  * proactive *prevention* primitives (semi-fragile watermarking and
    adversarial perturbation), mirroring the proactive-defense literature.

The design goal is reproducibility: a single command
(``python -m dfbench.cli benchmark --config configs/demo.yaml``) regenerates
every number in ``results/`` from a fixed random seed.
"""

from importlib import metadata as _metadata

__all__ = ["__version__"]

try:
    __version__ = _metadata.version("dfbench")
except _metadata.PackageNotFoundError:  # running from source without install
    __version__ = "0.1.0"

# Import subpackages so their @register decorators populate the registries.
# These imports are side-effect-only; deep-learning code stays import-safe
# (torch is imported lazily inside the deep detector).
from . import preprocessing as _preprocessing  # noqa: E402,F401
from . import datasets as _datasets  # noqa: E402,F401
from . import models as _models  # noqa: E402,F401
