"""Tests for evaluation metrics.

We check the metrics against analytically known cases: a perfect ranker
(AUC=1, EER=0), a random-equivalent constant score (AUC=0.5), and that the
single-class guard raises rather than returning a meaningless number.
"""
from __future__ import annotations

import numpy as np
import pytest

from dfbench.evaluation.metrics import bootstrap_auc_ci, compute_metrics


def test_perfect_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    m = compute_metrics(y, s)
    assert m.auc == pytest.approx(1.0)
    assert m.eer == pytest.approx(0.0, abs=1e-6)
    assert m.n == 6 and m.n_real == 3 and m.n_fake == 3


def test_random_scores_auc_near_half():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 200)
    s = rng.random(400)
    m = compute_metrics(y, s)
    assert 0.4 < m.auc < 0.6


def test_single_class_raises():
    with pytest.raises(ValueError):
        compute_metrics(np.zeros(5), np.linspace(0, 1, 5))


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    y = np.array([0] * 100 + [1] * 100)
    s = np.concatenate([rng.normal(0.3, 0.2, 100), rng.normal(0.7, 0.2, 100)])
    lo, hi = bootstrap_auc_ci(y, s, n_boot=200, seed=0)
    point = compute_metrics(y, s).auc
    assert lo <= point <= hi
    assert 0.0 <= lo < hi <= 1.0
