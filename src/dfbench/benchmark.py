"""Multi-detector benchmark runner.

Given a config listing several detectors and one or more datasets, this fits
each detector once, evaluates intra- and cross-dataset, and emits:

* ``results/benchmark.json`` -- full structured results,
* ``results/benchmark.csv`` and ``results/benchmark.md`` -- flat tables,
* ``results/fig_roc.png`` and ``results/fig_auc_bars.png`` -- figures.

The paper's demonstration tables are produced verbatim by this runner on
``configs/demo.yaml``. The dataset is generated once and shared across
detectors (no redundant regeneration / refitting), so the whole demo runs in
well under a minute on a CPU.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .datasets import build_dataset, stratified_indices
from .evaluation import bootstrap_auc_ci, compute_metrics
from .evaluation.report import (
    plot_auc_bars, plot_roc, results_to_rows, save_csv, save_json,
    save_markdown_table,
)
from .models import build_model
from .utils import RunConfig, get_logger, set_global_seed

LOG = get_logger()


def _metrics_dict(y, scores, ci: bool, n_boot: int) -> Dict[str, Any]:
    m = compute_metrics(y, scores).as_dict()
    if ci:
        lo, hi = bootstrap_auc_ci(y, scores, n_boot=n_boot)
        m["auc_ci95"] = [round(lo, 4), round(hi, 4)]
    return m


def run_benchmark(cfg: RunConfig) -> List[dict]:
    set_global_seed(cfg.seed)
    out_dir = cfg.ensure_output_dir()

    detectors = cfg.extra.get("detectors")
    if not detectors:
        raise ValueError("benchmark config must define a top-level 'detectors' list")

    ci = bool(cfg.eval.get("bootstrap_ci", True))
    n_boot = int(cfg.eval.get("n_boot", 300))

    # ---- build all data ONCE -------------------------------------------- #
    main_ds = build_dataset(cfg.dataset["name"], **cfg.dataset.get("args", {}))
    x_tr, y_tr = main_ds.arrays("train")
    x_te, y_te = main_ds.arrays("test")
    LOG.info("train=%d test=%d (dataset=%s)", len(y_tr), len(y_te), main_ds.name)

    frac = float(cfg.train.get("data_fraction", 1.0))
    if frac < 1.0:
        idx = stratified_indices(y_tr, frac, np.random.default_rng(cfg.seed))
        x_tr, y_tr = x_tr[idx], y_tr[idx]
        LOG.info("data_fraction=%.2f -> %d train samples", frac, len(y_tr))

    cross_arrays: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for c in cfg.eval.get("cross", []):
        try:
            cds = build_dataset(c["name"], **c.get("args", {}))
            cx, cy = cds.arrays("test")
            cross_arrays.append((cds.name, cx, cy))
        except Exception as exc:
            LOG.warning("cross dataset %s unavailable: %s", c.get("name"), exc)

    # ---- fit + evaluate each detector ----------------------------------- #
    results: List[dict] = []
    roc_curves: Dict[str, tuple] = {}
    for det_cfg in detectors:
        name = det_cfg["name"]
        LOG.info("=== detector: %s %s ===", name, det_cfg.get("args", {}))
        det = build_model(name, **det_cfg.get("args", {}))
        t0 = time.time()
        det.fit(x_tr, y_tr)
        fit_s = time.time() - t0

        scores = det.predict_proba(x_te)
        intra = _metrics_dict(y_te, scores, ci, n_boot)

        cross: Dict[str, Any] = {}
        for cname, cx, cy in cross_arrays:
            cscores = det.predict_proba(cx)
            cross[cname] = _metrics_dict(cy, cscores, ci, n_boot)

        cfgm = det.config()
        results.append({
            "model": cfgm, "train_dataset": main_ds.name, "seed": cfg.seed,
            "fit_seconds": round(fit_s, 3), "intra": intra, "cross": cross,
        })
        label = f"{cfgm['name']}/{cfgm.get('classifier', cfgm.get('arch', ''))}"
        roc_curves[label] = (y_te, scores)
        LOG.info("  intra AUC=%.4f EER=%.4f | cross %s", intra["auc"], intra["eer"],
                 {k: round(v["auc"], 3) for k, v in cross.items()})

    # ---- serialise ------------------------------------------------------ #
    save_json(results, out_dir / "benchmark.json")
    rows = results_to_rows(results)
    save_csv(rows, out_dir / "benchmark.csv")
    save_markdown_table(rows, out_dir / "benchmark.md")
    plot_roc(roc_curves, out_dir / "fig_roc.png", title=f"ROC on {main_ds.name} (test)")
    plot_auc_bars(rows, out_dir / "fig_auc_bars.png")
    LOG.info("wrote benchmark artifacts to %s", out_dir)
    _print_table(rows)
    return results


def _print_table(rows: List[dict]) -> None:
    if not rows:
        return
    cross_keys = sorted({k for r in rows for k in r if k.startswith("cross_")})
    print("\n=== Benchmark summary ===")
    header = f"{'model':<9}{'variant':<8}{'AUC':>7}{'EER':>7}{'Acc':>7}"
    header += "".join(f"{k.replace('cross_', '').replace('_auc', '')[:10]:>11}"
                      for k in cross_keys) + f"{'fit(s)':>8}"
    print(header)
    for r in sorted(rows, key=lambda x: -x["intra_auc"]):
        line = (f"{r['model']:<9}{str(r['variant']):<8}"
                f"{r['intra_auc']:>7.3f}{r['intra_eer']:>7.3f}{r['intra_acc']:>7.3f}")
        line += "".join(f"{r.get(k, float('nan')):>11.3f}" for k in cross_keys)
        line += f"{r['fit_seconds']:>8.2f}"
        print(line)


# --------------------------------------------------------------------------- #
# Prevention demo                                                             #
# --------------------------------------------------------------------------- #
def run_prevention_demo(cfg: RunConfig | None = None) -> dict:
    import cv2

    from .prevention import AdversarialDisruptor, SemiFragileWatermark

    seed = cfg.seed if cfg else 1234
    set_global_seed(seed)
    out_dir = Path(cfg.output_dir if cfg else "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = build_dataset("synthetic", image_size=128,
                       n_per_class={"train": 5, "val": 5, "test": 60}, seed=seed)
    reals = [s.image for s in ds.split("test") if s.label == 0][:40]

    wm = SemiFragileWatermark(payload_bits=64, strength=16.0)
    # a donor identity whose inner-face is spliced in to emulate a face swap
    donor = [s.image for s in ds.split("test") if s.label == 0][41]

    def benign(img):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def manipulate(img):
        """Localized identity swap: replace the central face region with a
        donor identity (soft-blended border), the way a face-swap edits only
        the inner face. Returns the spliced image and the ground-truth
        tampered-block mask."""
        h, w = img.shape[:2]
        out = img.astype(np.float32).copy()
        don = cv2.resize(donor, (w, h)).astype(np.float32)
        b = wm.block
        side = (min(h, w) // 2 // b) * b
        y0 = ((h - side) // 2 // b) * b
        x0 = ((w - side) // 2 // b) * b
        y1, x1 = y0 + side, x0 + side
        # feathered alpha so the splice is a realistic blend, not a hard paste
        alpha = np.zeros((h, w, 1), np.float32)
        alpha[y0:y1, x0:x1] = 1.0
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=b)[..., None]
        out = (1 - alpha) * out + alpha * don
        out = np.clip(out, 0, 255).astype(np.uint8)
        gt = np.zeros((h // b, w // b), dtype=bool)
        gt[y0 // b:y1 // b, x0 // b:x1 // b] = True
        return out, gt

    benign_pass, tamper_pass = [], []     # whole-image authentication pass-rate
    loc_recall, loc_fpr = [], []          # localization quality
    for im in reals:
        marked, payload = wm.embed(im)
        # benign branch
        bmask = wm.block_pass_mask(benign(marked), payload)
        benign_pass.append(float(bmask.mean()))
        # tamper branch
        tampered, gt = manipulate(marked)
        tmask = wm.block_pass_mask(tampered, payload)
        tamper_pass.append(float(tmask.mean()))
        flagged = ~tmask
        loc_recall.append(float((flagged & gt).sum() / max(gt.sum(), 1)))
        loc_fpr.append(float((flagged & ~gt).sum() / max((~gt).sum(), 1)))
    wm_report = {
        "benign_block_pass_mean": float(np.mean(benign_pass)),
        "tamper_block_pass_mean": float(np.mean(tamper_pass)),
        "separation": float(np.mean(benign_pass) - np.mean(tamper_pass)),
        "auth_threshold": 0.90,
        "benign_authentic_rate": float(np.mean([p >= 0.90 for p in benign_pass])),
        "tamper_flagged_rate": float(np.mean([p < 0.90 for p in tamper_pass])),
        "localization_recall": float(np.mean(loc_recall)),
        "localization_fpr": float(np.mean(loc_fpr)),
    }

    disruptor = AdversarialDisruptor(epsilon=8.0, iters=12)
    psnrs, disruptions = [], []
    for im in reals[:15]:
        r = disruptor.protect(im, lambda x: manipulate(x)[0])
        psnrs.append(r.psnr)
        disruptions.append(r.disruption)
    adv_report = {"mean_psnr_db": float(np.mean(psnrs)),
                  "mean_disruption_rmse": float(np.mean(disruptions)),
                  "l_inf_budget": disruptor.epsilon}

    report = {"watermark": wm_report, "adversarial": adv_report}
    save_json(report, out_dir / "prevention.json")
    print("\n=== Prevention demo ===")
    print(f"  watermark benign  block-pass: {wm_report['benign_block_pass_mean']:.3f} "
          f"(authentic {wm_report['benign_authentic_rate']*100:.0f}%)")
    print(f"  watermark tamper  block-pass: {wm_report['tamper_block_pass_mean']:.3f} "
          f"(flagged {wm_report['tamper_flagged_rate']*100:.0f}%)")
    print(f"  tamper localization recall  : {wm_report['localization_recall']:.3f} "
          f"(fpr {wm_report['localization_fpr']:.3f})")
    print(f"  adversarial PSNR            : {adv_report['mean_psnr_db']:.1f} dB "
          f"(L_inf<={disruptor.epsilon:g}, disruption RMSE "
          f"{adv_report['mean_disruption_rmse']:.1f})")
    return report
