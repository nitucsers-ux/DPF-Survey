"""Tests for detectors and the prevention primitives.

* Classical detectors must fit on the synthetic data and produce probabilities
  in [0, 1] with above-chance AUC -- this exercises the full
  feature-extraction -> scaler -> classifier pipeline end to end.
* The semi-fragile watermark must be (a) recoverable with no attack, (b) robust
  to benign JPEG, and (c) fragile to a content-changing edit -- the defining
  property of a semi-fragile scheme.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from dfbench.datasets import REAL, build_dataset
from dfbench.evaluation.metrics import compute_metrics
from dfbench.models import build_model
from dfbench.prevention import SemiFragileWatermark


def _xy(split):
    X = [s.image for s in split]
    y = np.array([s.label for s in split])
    return X, y


@pytest.mark.parametrize("name,args", [
    ("spectral", {"classifier": "logreg"}),
    ("spatial", {"classifier": "rf"}),
    ("feature", {"classifier": "svm", "features": ["spectrum", "color"]}),
])
def test_detector_fit_predict(name, args):
    ds = build_dataset("synthetic", image_size=64, seed=0, difficulty=0.4,
                       n_per_class={"train": 60, "val": 10, "test": 60})
    Xtr, ytr = _xy(ds.split("train"))
    Xte, yte = _xy(ds.split("test"))

    det = build_model(name, **args)
    det.fit(Xtr, ytr)
    proba = det.predict_proba(Xte)

    assert proba.shape == (len(Xte),)
    assert proba.min() >= 0.0 and proba.max() <= 1.0
    # an easy synthetic split should be learnable above chance
    assert compute_metrics(yte, proba).auc > 0.6


def test_watermark_noop_roundtrip():
    ds = build_dataset("synthetic", image_size=128, seed=2,
                       n_per_class={"train": 1, "val": 1, "test": 3})
    img = [s.image for s in ds.split("test") if s.label == REAL][0]
    wm = SemiFragileWatermark(payload_bits=64, strength=16.0)
    marked, payload = wm.embed(img)
    rec = wm.extract(marked)
    assert wm.bit_accuracy(rec, payload) > 0.99


def test_watermark_robust_to_jpeg_fragile_to_edit():
    ds = build_dataset("synthetic", image_size=128, seed=3,
                       n_per_class={"train": 1, "val": 1, "test": 5})
    reals = [s.image for s in ds.split("test") if s.label == REAL]
    img, donor = reals[0], reals[1]
    wm = SemiFragileWatermark(payload_bits=64, strength=16.0)
    marked, payload = wm.embed(img)

    # benign JPEG q90: watermark survives -> authentic
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(marked, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    jpg = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert wm.block_pass_mask(jpg, payload).mean() > 0.95

    # identity splice in the center: watermark breaks there -> flagged
    h, w = marked.shape[:2]
    edited = marked.astype(np.float32).copy()
    y0, y1, x0, x1 = h // 4, 3 * h // 4, w // 4, 3 * w // 4
    edited[y0:y1, x0:x1] = cv2.resize(donor, (w, h)).astype(np.float32)[y0:y1, x0:x1]
    edited = np.clip(edited, 0, 255).astype(np.uint8)
    assert wm.block_pass_mask(edited, payload).mean() < 0.95
