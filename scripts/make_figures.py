#!/usr/bin/env python3
"""Generate publication figures for the paper into ``paper/figures``.

Design rules followed here to keep every figure clean and overlap-free:

* No in-figure titles. The LaTeX ``\\caption`` carries the description, so a
  title inside the axes would only duplicate it and risks colliding with
  subplot titles or the top axis. Each panel keeps a short axis label instead.
* Value labels are printed on bars so the figure is readable without reading
  off the gridlines.
* Legends are placed in genuinely empty regions (or above the axes) so they
  never sit on top of data.
* ``constrained_layout`` reserves room for tick labels and legends, preventing
  clipping.

Two kinds of figure are produced and are *clearly distinguished* in their
captions: cited-literature figures (values from published papers, listed in the
``LIT_*`` tables) and demonstration figures (regenerated from this framework's
own ``results/`` artifacts on the synthetic dataset).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "paper" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
})

BLUE, ORANGE = "#3182bd", "#e6843c"


# --------------------------------------------------------------------------- #
# Figure 1: framework pipeline schematic                                      #
# --------------------------------------------------------------------------- #
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.4, 2.4))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)

    # five evenly spaced stages; boxes sized so the *widest* label fits inside.
    labels = [
        ("Dataset", "real / synthetic"),
        ("Preprocess", "face + features"),
        ("Detector", "classical / deep"),
        ("Metrics", "AUC · EER · TPR@FPR"),
        ("Report", "tables / figures"),
    ]
    n = len(labels)
    half = 8.6                      # box half-width
    gap_for_arrow = 2.2
    centers = np.linspace(half + 1, 100 - half - 1, n)
    y0, y1 = 12.5, 24.5
    ymid = (y0 + y1) / 2

    for (title, sub), cx in zip(labels, centers):
        ax.add_patch(FancyBboxPatch(
            (cx - half, y0), 2 * half, y1 - y0,
            boxstyle="round,pad=0.4,rounding_size=1.2",
            linewidth=1.2, edgecolor="#2b6cb0", facecolor="#ebf3fb"))
        ax.text(cx, ymid + 2.2, title, ha="center", va="center",
                fontsize=9.0, fontweight="bold")
        ax.text(cx, ymid - 2.4, sub, ha="center", va="center", fontsize=7.2,
                color="#33475b")
    for i in range(n - 1):
        x_start = centers[i] + half + 0.2
        x_end = centers[i + 1] - half - 0.2
        if x_end - x_start < gap_for_arrow:      # safety: keep a visible arrow
            x_start = (centers[i] + centers[i + 1]) / 2 - 1.0
            x_end = (centers[i] + centers[i + 1]) / 2 + 1.0
        ax.add_patch(FancyArrowPatch((x_start, ymid), (x_end, ymid),
                     arrowstyle="-|>", mutation_scale=11, linewidth=1.1,
                     color="#555"))

    ax.text(50, 4.2,
            "Prevention track:  semi-fragile watermark   +   adversarial disruptor",
            ha="center", va="center", fontsize=7.8, style="italic",
            color="#7a3e00",
            bbox=dict(boxstyle="round,pad=0.45", fc="#fdf3e7", ec="#d9a05b",
                      linewidth=1.0))
    fig.savefig(FIGDIR / "fig_pipeline.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 2: published SOTA cross-dataset AUC (cited literature)               #
# --------------------------------------------------------------------------- #
LIT_METHODS = ["Xception", "Face\nX-ray", "F\u00b3-Net", "MAT", "M2TR",
               "SFDG", "DAW-FDD"]
LIT_FFPP = [96.3, 87.4, 98.1, 99.28, 99.16, 99.53, 98.28]      # AUC %
LIT_CELEB = [65.3, np.nan, 65.17, 67.44, 65.17, 75.83, 74.42]  # AUC %


def _bar_labels(ax, bars, fmt="{:.0f}", dy=0.6, fs=7.0, skip_nan=None):
    for k, b in enumerate(bars):
        if skip_nan is not None and np.isnan(skip_nan[k]):
            continue
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=fs, color="#222")


def fig_sota():
    fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    x = np.arange(len(LIT_METHODS))
    w = 0.40
    celeb = [v if not np.isnan(v) else 0.0 for v in LIT_CELEB]
    b1 = ax.bar(x - w / 2, LIT_FFPP, w, label="FF++ (intra-dataset)", color=BLUE)
    b2 = ax.bar(x + w / 2, celeb, w, label="Celeb-DF (cross-dataset)", color=ORANGE)
    _bar_labels(ax, b1, dy=0.6)
    _bar_labels(ax, b2, dy=0.6, skip_nan=LIT_CELEB)
    # mark the genuinely missing value just above the axis floor, by its own bar
    for xi, v in zip(x, LIT_CELEB):
        if np.isnan(v):
            ax.text(xi + w / 2, 51.5, "n/a", ha="center", va="bottom",
                    fontsize=7.0, color="#999")
    ax.set_xticks(x)
    ax.set_xticklabels(LIT_METHODS)
    ax.set_ylabel("AUC (%)")
    ax.set_ylim(50, 105)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    # legend above the bars, spanning the width: never overlaps data
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
              frameon=False)
    fig.savefig(FIGDIR / "fig_sota.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 3: demonstration benchmark (this framework, synthetic data)          #
# --------------------------------------------------------------------------- #
_PRETTY = {
    "feature/svm": "feature\n(SVM)",
    "feature/gboost": "fusion\n(GBoost)",
    "feature/logreg": "spectral\n(LogReg)",
    "feature/rf": "spatial\n(RF)",
}


def fig_demo():
    rows = [r.split(",") for r in
            (RESULTS / "benchmark.csv").read_text().strip().splitlines()]
    header, data = rows[0], rows[1:]
    iv, cv = header.index("intra_auc"), header.index("cross_synthetic_auc")
    names = [f"{r[0]}/{r[1]}" for r in data]
    intra = [float(r[iv]) for r in data]
    cross = [float(r[cv]) for r in data]
    order = np.argsort(intra)[::-1]
    names = [_PRETTY.get(names[i], names[i]) for i in order]
    intra = [intra[i] for i in order]
    cross = [cross[i] for i in order]

    fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    x = np.arange(len(names))
    w = 0.40
    b1 = ax.bar(x - w / 2, intra, w, label="intra-domain", color=BLUE)
    b2 = ax.bar(x + w / 2, cross, w, label="cross-domain (shifted)", color=ORANGE)
    _bar_labels(ax, b1, fmt="{:.2f}", dy=0.006, fs=7.2)
    _bar_labels(ax, b2, fmt="{:.2f}", dy=0.006, fs=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("AUC")
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
              frameon=False)
    fig.savefig(FIGDIR / "fig_demo_benchmark.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 4: prevention demonstration                                          #
# --------------------------------------------------------------------------- #
def fig_prevention():
    wm = json.loads((RESULTS / "prevention.json").read_text())["watermark"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2),
                                   constrained_layout=True)

    # left: benign vs tamper block-pass, with the authentication threshold
    cats = ["benign\n(JPEG q90)", "tampered\n(identity splice)"]
    vals = [wm["benign_block_pass_mean"], wm["tamper_block_pass_mean"]]
    bars = ax1.bar(cats, vals, color=[BLUE, ORANGE], width=0.6)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=8)
    thr = wm["auth_threshold"]
    ax1.axhline(thr, ls="--", color="#444", linewidth=1.1)
    ax1.text(1.46, thr + 0.012, f"auth threshold = {thr:.2f}", ha="right",
             va="bottom", fontsize=7.5, color="#444")
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("block authentication pass-rate")
    ax1.set_xlabel("(a)  semi-fragile watermark")

    # right: localization recall / fpr
    lab = ["recall", "false-positive\nrate"]
    lv = [wm["localization_recall"], wm["localization_fpr"]]
    bars2 = ax2.bar(lab, lv, color=["#2ca25f", "#cc4c4c"], width=0.6)
    for b, v in zip(bars2, lv):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=8)
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("rate")
    ax2.set_xlabel("(b)  tamper localization")
    fig.savefig(FIGDIR / "fig_prevention.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_pipeline()
    fig_sota()
    fig_demo()
    fig_prevention()
    print("wrote figures to", FIGDIR)
    for p in sorted(FIGDIR.glob("*.pdf")):
        print(" ", p.name)
