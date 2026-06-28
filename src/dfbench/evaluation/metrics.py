"""Detection metrics.

We report the metrics standard in the deepfake-detection literature so results
are directly comparable to published tables:

* **AUC** (area under the ROC curve) -- the primary metric for most benchmarks.
* **Accuracy** at a 0.5 threshold and at the equal-error-rate threshold.
* **EER** (equal error rate).
* **AP** (average precision / area under PR curve).
* **TPR @ fixed FPR** (0.1%, 1%, 10%) -- the operating-point view that matters
  for deployment, where false positives on real media are costly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class MetricResult:
    auc: float
    ap: float
    eer: float
    acc_05: float
    acc_eer: float
    tpr_at_fpr: Dict[str, float]
    n: int
    n_real: int
    n_fake: int

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (f"AUC={self.auc:.4f}  AP={self.ap:.4f}  EER={self.eer:.4f}  "
                f"Acc@0.5={self.acc_05:.4f}  Acc@EER={self.acc_eer:.4f}  "
                f"(n={self.n}, real={self.n_real}, fake={self.n_fake})")


def _eer_from_roc(fpr: np.ndarray, tpr: np.ndarray, thr: np.ndarray):
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, float(thr[idx])


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> MetricResult:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if len(np.unique(y_true)) < 2:
        raise ValueError("need both classes present to compute AUC/EER")

    auc = float(roc_auc_score(y_true, y_score))
    ap = float(average_precision_score(y_true, y_score))
    fpr, tpr, thr = roc_curve(y_true, y_score)
    eer, eer_thr = _eer_from_roc(fpr, tpr, thr)

    acc_05 = float(accuracy_score(y_true, (y_score >= 0.5).astype(int)))
    acc_eer = float(accuracy_score(y_true, (y_score >= eer_thr).astype(int)))

    tpr_at = {}
    for target in (0.001, 0.01, 0.10):
        mask = fpr <= target
        tpr_at[f"fpr_{target:g}"] = float(tpr[mask].max()) if mask.any() else 0.0

    return MetricResult(
        auc=auc, ap=ap, eer=eer, acc_05=acc_05, acc_eer=acc_eer,
        tpr_at_fpr=tpr_at, n=int(len(y_true)),
        n_real=int((y_true == 0).sum()), n_fake=int((y_true == 1).sum()),
    )


def bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray,
                     n_boot: int = 1000, alpha: float = 0.05,
                     seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for AUC -- used to attach error bars to results."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    lo = float(np.percentile(aucs, 100 * alpha / 2))
    hi = float(np.percentile(aucs, 100 * (1 - alpha / 2)))
    return lo, hi
