# Architecture

`dfbench` is organized as a registry-driven pipeline so that datasets,
features, detectors, and prevention methods can be swapped from a config file
without touching code.

```
config (YAML)
   │
   ▼
build_dataset(name, **args) ──► DeepfakeDataset (Sample: image[H,W,3] uint8, label)
   │
   ▼
FeatureExtractor(s) ──► feature vectors        (preprocessing/)
   │
   ▼
build_model(name, **args) ──► Detector.fit / predict_proba   (models/)
   │
   ▼
compute_metrics ──► MetricResult (AUC, AP, EER, Acc, TPR@FPR, bootstrap CI)
   │
   ▼
report ──► json / csv / markdown / ROC + AUC-bar figures   (evaluation/)
```

## Registries

Four registries live in `dfbench.utils`: `DATASETS`, `FEATURES`, `MODELS`
(detectors), and the prevention primitives are plain classes. Importing
`dfbench` imports the subpackages, which is what populates the registries — so
`dfbench list` always reflects what is actually installed (e.g. deep detectors
appear only when PyTorch is present).

## Detectors

* **Classical** (`models/classical.py`): a feature extractor feeds a
  `StandardScaler` + scikit-learn classifier (logistic regression, SVM, random
  forest, gradient boosting). Registered presets: `spectral`, `spatial`,
  `fusion`, and the generic `feature`.
* **Deep** (`models/deep.py`): import-safe wrappers around MesoNet, Xception,
  EfficientNet-B4 and ViT-B/16. These import torch lazily, so the package is
  fully usable without it.

## Prevention

* **SemiFragileWatermark**: QIM (quantization index modulation) on luma DCT
  coefficients. Robust to benign recompression, fragile to structural edits,
  with per-block authentication for tamper localization.
* **AdversarialDisruptor**: a model-agnostic, gradient-free band-limited
  perturbation that maximizes a surrogate manipulation's reconstruction error,
  with a hook for gradient-based attacks when a differentiable target is given.

## Metrics

A single `compute_metrics` produces AUC, average precision, EER, accuracy at
0.5 and at the EER threshold, and TPR at FPR ∈ {0.1%, 1%, 10%}, plus a
percentile bootstrap CI for AUC. Centralizing this is the point: every detector
is judged identically.
