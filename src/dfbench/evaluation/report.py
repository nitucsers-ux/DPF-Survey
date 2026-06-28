"""Serialise benchmark results to JSON / CSV / Markdown and render figures.

Keeping all reporting in one place guarantees the paper's tables and the
repository's ``results/`` artifacts come from the *same* numbers.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..evaluation import compute_metrics  # noqa: E402


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)


def results_to_rows(results: List[dict]) -> List[dict]:
    rows = []
    for r in results:
        m = r["model"]
        tag = m.get("classifier", m.get("arch", ""))
        row = {
            "model": m["name"],
            "variant": tag,
            "features": "+".join(m.get("features", [])) if m.get("features") else "",
            "train_dataset": r["train_dataset"],
            "intra_auc": round(r["intra"]["auc"], 4),
            "intra_eer": round(r["intra"]["eer"], 4),
            "intra_acc": round(r["intra"]["acc_05"], 4),
            "fit_seconds": r.get("fit_seconds", 0.0),
        }
        for cname, cm in r.get("cross", {}).items():
            if isinstance(cm, dict) and "auc" in cm:
                row[f"cross_{cname}_auc"] = round(cm["auc"], 4)
        rows.append(row)
    return rows


def save_csv(rows: List[dict], path: str | Path) -> None:
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def save_markdown_table(rows: List[dict], path: str | Path) -> None:
    if not rows:
        return
    cols = ["model", "variant", "features", "intra_auc", "intra_eer",
            "intra_acc", "fit_seconds"]
    cross_cols = sorted({k for r in rows for k in r if k.startswith("cross_")})
    cols += cross_cols
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Figures                                                                     #
# --------------------------------------------------------------------------- #
def plot_roc(curves: Dict[str, tuple], path: str | Path,
             title: str = "ROC curves") -> None:
    """curves: name -> (y_true, y_score)."""
    from sklearn.metrics import roc_curve

    plt.figure(figsize=(5, 5))
    for name, (yt, ys) in curves.items():
        fpr, tpr, _ = roc_curve(yt, ys)
        auc = compute_metrics(yt, ys).auc
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(title)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_auc_bars(rows: List[dict], path: str | Path,
                  title: str = "Intra-dataset AUC by detector") -> None:
    names = [f"{r['model']}/{r['variant']}" for r in rows]
    aucs = [r["intra_auc"] for r in rows]
    order = np.argsort(aucs)
    names = [names[i] for i in order]
    aucs = [aucs[i] for i in order]
    plt.figure(figsize=(6, max(2.5, 0.4 * len(names))))
    plt.barh(names, aucs, color="#3b6ea5")
    plt.xlim(0.5, 1.0)
    plt.xlabel("AUC")
    plt.title(title)
    for i, a in enumerate(aucs):
        plt.text(a + 0.005, i, f"{a:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
