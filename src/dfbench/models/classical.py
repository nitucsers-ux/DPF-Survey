"""Classical, CPU-friendly detectors.

These pair the forensic feature extractors in
:mod:`dfbench.preprocessing.features` with a standard classifier. They are the
default detectors for the reproducible demo because they train in seconds on a
laptop CPU yet implement bona-fide detection cues (spectral, DCT, co-occurrence,
colour). Three baselines are provided, mirroring common choices in the
classical forensics literature:

* ``logreg``  -- L2 logistic regression (a strong linear spectral baseline)
* ``svm``     -- RBF-kernel SVM
* ``rf``      -- random forest
* ``gboost``  -- gradient-boosted trees

Each is a thin wrapper that standardises features then fits the classifier.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..preprocessing.features import CombinedFeatures
from ..utils import MODELS
from .base import Detector

_CLASSIFIERS = {
    "logreg": lambda: LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
    "svm": lambda: SVC(C=2.0, kernel="rbf", gamma="scale",
                       probability=True, class_weight="balanced"),
    "rf": lambda: RandomForestClassifier(n_estimators=300, max_depth=None,
                                         n_jobs=-1, class_weight="balanced",
                                         random_state=0),
    "gboost": lambda: GradientBoostingClassifier(n_estimators=200,
                                                 learning_rate=0.05,
                                                 max_depth=3, random_state=0),
}


class FeatureDetector(Detector):
    """Forensic-feature + classifier detector."""

    name = "feature"

    def __init__(self, classifier: str = "logreg",
                 features: Sequence[str] = ("spectrum", "dct",
                                            "cooccurrence", "color")) -> None:
        if classifier not in _CLASSIFIERS:
            raise KeyError(f"unknown classifier '{classifier}'; "
                           f"choose from {sorted(_CLASSIFIERS)}")
        self.classifier_name = classifier
        self.feature_parts = list(features)
        self.extractor = CombinedFeatures(parts=features)
        self.pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("clf", _CLASSIFIERS[classifier]()),
        ])
        self._fitted = False

    def _featurise(self, images: np.ndarray) -> np.ndarray:
        return self.extractor.batch(images)

    def fit(self, images: np.ndarray, labels: np.ndarray) -> "FeatureDetector":
        x = self._featurise(images)
        self.pipeline.fit(x, labels)
        self._fitted = True
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("detector is not fitted")
        x = self._featurise(images)
        clf = self.pipeline.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            xs = self.pipeline.named_steps["scale"].transform(x)
            return clf.predict_proba(xs)[:, 1]
        # fallback to decision_function -> sigmoid
        xs = self.pipeline.named_steps["scale"].transform(x)
        d = clf.decision_function(xs)
        return 1.0 / (1.0 + np.exp(-d))

    def config(self) -> dict:
        return {"name": self.name, "classifier": self.classifier_name,
                "features": self.feature_parts, "feat_dim": self.extractor.dim}


# Register named variants so configs can say model.name: "spectral_logreg" etc.
@MODELS.register("feature")
def _build_feature(classifier: str = "logreg",
                   features: Sequence[str] = ("spectrum", "dct",
                                              "cooccurrence", "color"),
                   **_: object) -> FeatureDetector:
    return FeatureDetector(classifier=classifier, features=features)


@MODELS.register("spectral")
def _build_spectral(classifier: str = "logreg", **_: object) -> FeatureDetector:
    """Frequency-only detector (azimuthal spectrum + DCT)."""
    return FeatureDetector(classifier=classifier, features=("spectrum", "dct"))


@MODELS.register("spatial")
def _build_spatial(classifier: str = "rf", **_: object) -> FeatureDetector:
    """Spatial-only detector (co-occurrence + colour)."""
    return FeatureDetector(classifier=classifier, features=("cooccurrence", "color"))


@MODELS.register("fusion")
def _build_fusion(classifier: str = "gboost", **_: object) -> FeatureDetector:
    """All four feature families fused -- the strongest classical detector."""
    return FeatureDetector(classifier=classifier,
                           features=("spectrum", "dct", "cooccurrence", "color"))
