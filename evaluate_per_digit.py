"""Compute per-digit (0-9) accuracy across all trained models on the USPS test set.

Outputs:
  - Console table of per-digit accuracies (0-9) for all 8 models
  - outputs/per_class_accuracy.json
  - outputs/per_class_accuracy.png (heatmap)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from draw_and_predict import load_all_models
from src.data_loader import PROJECT_ROOT, load_usps_dataset

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    _, _, X_test, y_test = load_usps_dataset()
    models = load_all_models()
    if not models:
        print("[Error] No trained models found in saved_models/.")
        return

    digits = list(range(10))
    counts = {str(d): int((y_test == d).sum()) for d in digits}

    table: Dict[str, Dict[str, float]] = {}
    matrix = np.zeros((len(models), 10), dtype=np.float64)
    model_names = list(models.keys())

    for row_idx, name in enumerate(model_names):
        y_pred = models[name].predict(X_test)
        per_digit: Dict[str, float] = {}
        for d in digits:
            mask = y_test == d
            acc = float((y_pred[mask] == d).mean()) if mask.any() else 0.0
            per_digit[str(d)] = round(acc, 6)
            matrix[row_idx, d] = acc * 100.0
        per_digit["overall"] = round(float((y_pred == y_test).mean()), 6)
        table[name] = per_digit

    # Print formatted console table
    header = f"{'Model':<18s} | " + " ".join(f"  {d:>4d} " for d in digits) + " | Overall"
    print(header)
    print("-" * len(header))
    for row_idx, name in enumerate(model_names):
        vals = " ".join(f"{matrix[row_idx, d]:5.1f}%" for d in digits)
        overall = table[name]["overall"] * 100.0
        print(f"{name:<18s} | {vals} |  {overall:5.2f}%")

    # Save JSON
    out_json = OUTPUTS_DIR / "per_class_accuracy.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"test_counts_per_digit": counts, "per_class_accuracy": table},
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Plot Heatmap
    fig, ax = plt.subplots(figsize=(11, 5.2))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=65, vmax=100, aspect="auto")
    ax.set_xticks(range(10))
    ax.set_xticklabels([f"Digit {d}\n(n={counts[str(d)]})" for d in digits], fontsize=9)
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=10)
    ax.set_title("Per-Digit Accuracy (%) Across Models on USPS Test Set (n=2,007)", fontsize=13, fontweight="bold")

    for i in range(len(model_names)):
        for j in range(10):
            val = matrix[i, j]
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if val >= 88 else "black",
                fontweight="bold" if val >= 98 or val < 80 else "normal",
            )

    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Accuracy (%)", fontsize=10)
    plt.tight_layout()
    out_png = OUTPUTS_DIR / "per_class_accuracy.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[Done] Saved JSON: {out_json}")
    print(f"[Done] Saved Heatmap: {out_png}")


if __name__ == "__main__":
    main()
