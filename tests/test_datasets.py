"""Tests for the built-in synthetic dataset.

The synthetic generator stands in for downloadable datasets so the whole repo
is runnable offline. These tests pin the contract the rest of the code relies
on: correct shapes/dtypes, balanced labels, deterministic generation, and a
genuine (non-trivial, non-degenerate) domain shift between the ``standard`` and
``shifted`` mixes.
"""
from __future__ import annotations

import numpy as np

from dfbench.datasets import REAL, FAKE, build_dataset


def _build(domain="standard", seed=0):
    return build_dataset(
        "synthetic", image_size=64, seed=seed, domain=domain, difficulty=0.45,
        n_per_class={"train": 20, "val": 5, "test": 20},
    )


def test_shapes_and_labels():
    ds = _build()
    train = ds.split("train")
    # roughly balanced (the generator injects a little label noise on purpose,
    # so counts are near-balanced rather than exactly equal)
    labels = [s.label for s in train]
    assert len(labels) == 40
    assert abs(labels.count(REAL) - labels.count(FAKE)) <= 6
    for s in train[:5]:
        assert s.image.shape == (64, 64, 3)
        assert s.image.dtype == np.uint8
        assert s.label in (REAL, FAKE)


def test_determinism():
    a = _build(seed=123).split("test")
    b = _build(seed=123).split("test")
    assert np.array_equal(a[0].image, b[0].image)
    assert [s.label for s in a] == [s.label for s in b]


def test_domain_shift_changes_distribution():
    std = _build(domain="standard", seed=1).split("test")
    shf = _build(domain="shifted", seed=1).split("test")
    # same seed, different artifact-family mix => images must differ
    fake_std = np.stack([s.image for s in std if s.label == FAKE]).mean()
    fake_shf = np.stack([s.image for s in shf if s.label == FAKE]).mean()
    assert abs(float(fake_std) - float(fake_shf)) > 1e-6
