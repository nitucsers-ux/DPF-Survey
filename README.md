# dfbench — A Reproducible Benchmark for Deepfake Detection and Prevention

[![CI](https://github.com/your-org/deepfake-detection-benchmark/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-orange.svg)](https://github.com/astral-sh/ruff)

`dfbench` is a small, dependency-light, **fully reproducible** framework for
studying both sides of the deepfake problem:

* **Detection** — a unified pipeline (dataset → face/feature preprocessing →
  detector → standardized metrics) that runs the same classical and deep
  detectors across multiple datasets and reports calibrated, comparable numbers.
* **Prevention (proactive defence)** — runnable implementations of the two
  dominant proactive families from the literature: a **semi-fragile watermark**
  for tamper-evident authentication and localization, and an **adversarial
  disruptor** that degrades a downstream face-manipulation model.

The entire pipeline runs **on CPU, with no downloads**, against a built-in
synthetic dataset, so anyone can reproduce every demonstration number in this
repository (and in the accompanying paper) in under two minutes. When you point
the same configs at real, downloaded datasets, the identical code path produces
your research numbers.

> **Scope & honesty.** The numbers produced out-of-the-box come from a
> *synthetic* dataset and are clearly labelled as a **framework demonstration**,
> not as state-of-the-art results on real benchmarks. The accompanying paper
> reports **published** SOTA numbers *with citations* for the real-dataset
> comparison, and uses this framework only for the controlled, reproducible
> ablations it is honest about. See [`paper/`](paper/).

---

## Why another benchmark?

Reported deepfake-detection accuracy is notoriously hard to compare across
papers: different face croppers, frame sampling, score aggregation, operating
points and metrics. Independent in-the-wild evaluations have found that
detectors which look near-perfect on academic datasets lose roughly half their
measured performance on real-world media. `dfbench` fixes the *evaluation
substrate* — one preprocessing path, one metric module (AUC, AP, EER,
accuracy, and TPR at fixed low FPR with bootstrap confidence intervals), one
config format — so that the comparison reflects the *detector*, not the harness.

---

## Installation

```bash
git clone https://github.com/your-org/deepfake-detection-benchmark.git
cd deepfake-detection-benchmark

# core (CPU, classical detectors + prevention) — this is all the demo needs
pip install -e .

# optional: deep detectors (Xception, EfficientNet-B4, ViT, MesoNet)
pip install -e ".[deep]"

# optional: dev tooling (pytest, ruff)
pip install -e ".[dev]"
```

Python 3.10+ is required. The core install has no GPU or PyTorch dependency.

## Quickstart (60 seconds, no downloads)

```bash
# 1. what's available?
dfbench list

# 2. reproduce the full detection benchmark on the synthetic dataset
dfbench benchmark --config configs/demo.yaml

# 3. reproduce the prevention (watermark + adversarial) demonstration
dfbench prevention --config configs/demo.yaml
```

Outputs land in `results/`: `benchmark.{json,csv,md}`, `prevention.json`, and
the figures `fig_roc.png` and `fig_auc_bars.png`. There is also a
[`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) that walks through
the API.

## Demonstration results (synthetic dataset, seed 1234)

These are **framework-demonstration** numbers, produced entirely by
`configs/demo.yaml`. They are *not* claims about real benchmarks; they exist to
show the pipeline runs end to end and that the metrics, the cross-domain
generalization gap, and the prevention separation all behave sensibly.

**Detection** (intra-domain vs. a shifted-domain cross set):

| Detector | Features | Intra AUC | EER | Cross-domain AUC |
| --- | --- | --- | --- | --- |
| feature (svm) | spectrum+dct+cooccurrence+color | 0.885 | 0.182 | 0.791 |
| fusion (gboost) | spectrum+dct+cooccurrence+color | 0.866 | 0.215 | 0.775 |
| spectral (logreg) | spectrum+dct | 0.851 | 0.230 | 0.764 |
| spatial (rf) | cooccurrence+color | 0.793 | 0.250 | 0.736 |

The ~0.08–0.10 AUC drop from intra- to cross-domain reproduces, in miniature,
the generalization gap that is the central open problem in real deepfake
detection.

**Prevention** (semi-fragile watermark + adversarial disruptor):

| Quantity | Result |
| --- | --- |
| Benign (JPEG q90) authentic rate | 100% |
| Tampered (identity splice) flagged rate | 100% |
| Tamper localization recall / FPR | 0.49 / 0.06 |
| Adversarial perturbation PSNR (L∞≤8) | 41.1 dB |

The watermark survives benign recompression but every manipulated image is
flagged and the edited region is localized; the adversarial perturbation that
disrupts a downstream manipulation stays imperceptible (>40 dB).

## Using real datasets

The framework reads pre-extracted face crops in a simple layout:

```
<root>/<split>/real/*.png
<root>/<split>/fake/*.png
```

Use the provided extractor to turn dataset videos into that layout:

```bash
python scripts/extract_faces.py \
    --real data/celebdf/Celeb-real \
    --fake data/celebdf/Celeb-synthesis \
    --out  data/celebdf_faces --split test --frames 16 --size 256
```

Then run the real-data config (requires the `[deep]` extra and, realistically,
a GPU for the deep detectors):

```bash
dfbench benchmark --config configs/faceforensics_xception.yaml
```

### Public datasets

| Dataset | Content | Access |
| --- | --- | --- |
| FaceForensics++ | 4 manipulation methods, quality tiers | github.com/ondyari/FaceForensics (EULA) |
| Celeb-DF v2 | celebrity face-swaps | github.com/yuezunli/celeb-deepfakeforensics |
| DFDC | large-scale, in-the-wild-ish | ai.meta.com/datasets/dfdc |
| DeeperForensics-1.0 | perturbation-rich | github.com/EndlessSora/DeeperForensics-1.0 |
| WildDeepfake | real-world web videos | github.com/OpenTAI/wild-deepfake |
| ForgeryNet | multi-task, very large | github.com/yinanhe/forgerynet |

Each dataset has its own license/EULA; you must obtain it from the source. This
repository ships **no** real data.

## Repository layout

```
src/dfbench/
  datasets/      synthetic generator + real-folder loaders (FF++, Celeb-DF, DFDC)
  preprocessing/ frequency + spatial feature extractors
  models/        classical detectors; deep wrappers (import-safe without torch)
  evaluation/    metrics (AUC/AP/EER/TPR@FPR, bootstrap CI) + reporting/plots
  prevention/    semi-fragile watermark + adversarial disruptor
  training/      single-run train+evaluate
  benchmark.py   multi-detector benchmark + prevention demo
  cli.py         `dfbench` command-line entry point
configs/         reproducible run configs (demo + real-data templates)
scripts/         face extraction + run wrappers
tests/           pytest suite (imports, datasets, metrics, detectors, watermark)
paper/           Springer Nature LaTeX manuscript + sources
results/         regenerated artifacts (committed as reproducibility evidence)
```

## Reproducibility

* Every result is produced from a fixed seed via a single YAML config.
* `results/` is committed so a reviewer can diff their regenerated artifacts
  against ours.
* CI (`.github/workflows/ci.yml`) lints, runs the test suite on Python
  3.10–3.12, and smoke-runs the demo on every push.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

## Citing

If you use this framework, please cite the accompanying paper (see
[`paper/`](paper/) for the manuscript and BibTeX).

## License

MIT — see [LICENSE](LICENSE). Real datasets retain their own licenses.
