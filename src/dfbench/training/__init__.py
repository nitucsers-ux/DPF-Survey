"""Training / evaluation orchestration.

``train_and_evaluate`` is the single entry point used by the CLI and the
benchmark runner. It:

1. builds a dataset, model, and (for classical models) feature extractor;
2. fits on ``train``;
3. evaluates on ``test`` (intra-dataset) and optionally on a list of
   ``cross`` datasets (cross-dataset generalisation -- the headline robustness
   metric in the literature);
4. returns a structured result dict that the reporter serialises to JSON/CSV.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from ..datasets import build_dataset, stratified_indices
from ..evaluation import bootstrap_auc_ci, compute_metrics
from ..models import build_model
from ..utils import get_logger, set_global_seed

LOG = get_logger()


@dataclass
class ExperimentResult:
    model: Dict[str, Any]
    train_dataset: str
    intra: Dict[str, Any]
    cross: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    fit_seconds: float = 0.0
    seed: int = 0

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "train_dataset": self.train_dataset,
            "seed": self.seed,
            "fit_seconds": round(self.fit_seconds, 3),
            "intra": self.intra,
            "cross": self.cross,
        }


def _eval_on(det, dataset, split: str, ci: bool) -> Dict[str, Any]:
    x, y = dataset.arrays(split)
    scores = det.predict_proba(x)
    m = compute_metrics(y, scores).as_dict()
    if ci:
        lo, hi = bootstrap_auc_ci(y, scores, n_boot=500)
        m["auc_ci95"] = [round(lo, 4), round(hi, 4)]
    return m


def train_and_evaluate(
    *,
    seed: int = 1234,
    dataset_cfg: Dict[str, Any],
    model_cfg: Dict[str, Any],
    train_cfg: Optional[Dict[str, Any]] = None,
    eval_cfg: Optional[Dict[str, Any]] = None,
) -> ExperimentResult:
    train_cfg = train_cfg or {}
    eval_cfg = eval_cfg or {}
    set_global_seed(seed)

    # ---- dataset & model ------------------------------------------------- #
    ds = build_dataset(dataset_cfg["name"], **dataset_cfg.get("args", {}))
    model = build_model(model_cfg["name"], **model_cfg.get("args", {}))
    LOG.info("model=%s  train_dataset=%s", model.config(), ds.name)

    # ---- optional low-data ablation -------------------------------------- #
    x_tr, y_tr = ds.arrays("train")
    frac = float(train_cfg.get("data_fraction", 1.0))
    if frac < 1.0:
        rng = np.random.default_rng(seed)
        idx = stratified_indices(y_tr, frac, rng)
        x_tr, y_tr = x_tr[idx], y_tr[idx]
        LOG.info("using %.0f%% of training data -> %d samples", frac * 100, len(y_tr))

    # ---- fit ------------------------------------------------------------- #
    t0 = time.time()
    model.fit(x_tr, y_tr)
    fit_s = time.time() - t0

    # ---- evaluate -------------------------------------------------------- #
    ci = bool(eval_cfg.get("bootstrap_ci", True))
    intra = _eval_on(model, ds, "test", ci)
    LOG.info("intra-dataset: AUC=%.4f  EER=%.4f  Acc@0.5=%.4f",
             intra["auc"], intra["eer"], intra["acc_05"])

    cross_results: Dict[str, Dict[str, Any]] = {}
    for cross_cfg in eval_cfg.get("cross", []):
        try:
            cds = build_dataset(cross_cfg["name"], **cross_cfg.get("args", {}))
            cross_results[cds.name] = _eval_on(model, cds, "test", ci)
            LOG.info("cross-dataset %s: AUC=%.4f", cds.name,
                     cross_results[cds.name]["auc"])
        except Exception as exc:  # a missing real dataset shouldn't crash the run
            LOG.warning("skipping cross dataset %s: %s", cross_cfg.get("name"), exc)
            cross_results[cross_cfg.get("name", "?")] = {"error": str(exc)}

    return ExperimentResult(
        model=model.config(), train_dataset=ds.name, intra=intra,
        cross=cross_results, fit_seconds=fit_s, seed=seed,
    )
