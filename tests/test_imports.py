"""Smoke tests: the package imports and all registries are populated.

These guard against the most common breakage in a plugin-registry design --
a subpackage failing to import leaves its registry empty, so the CLI silently
offers no detectors. We assert the expected names are present.
"""
from __future__ import annotations


def test_version():
    import dfbench

    assert isinstance(dfbench.__version__, str)
    assert dfbench.__version__.count(".") >= 1


def test_registries_populated():
    from dfbench.utils import DATASETS, FEATURES, MODELS

    assert "synthetic" in DATASETS.available()
    for name in ("feature", "spectral", "spatial", "fusion"):
        assert name in MODELS.available(), f"missing model: {name}"
    for name in ("spectrum", "dct", "cooccurrence", "color"):
        assert name in FEATURES.available(), f"missing feature: {name}"


def test_torch_optional():
    """The package must import and the deep registry must exist even when
    PyTorch is absent (CPU-only / minimal install)."""
    from dfbench.models import torch_available

    assert isinstance(torch_available(), bool)
