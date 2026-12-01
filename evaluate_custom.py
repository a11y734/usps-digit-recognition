"""Batch evaluation script for user-collected handwritten digits (`data/custom_digits/`).

Usage:
    python evaluate_custom.py
    python evaluate_custom.py --folder path/to/your_digits
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from draw_and_predict import load_all_models
from src.data_loader import CUSTOM_DIGITS_DIR, PROJECT_ROOT, load_custom_digits_folder
from src.utils import evaluate_predictions, plot_custom_predictions_grid

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def evaluate_custom_folder(folder: str | Path = CUSTOM_DIGITS_DIR) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    X_custom, y_custom, paths = load_custom_digits_folder(folder)

    if len(X_custom) == 0:
        print(f"[Info] No labeled handwritten digit images found in: {folder}")
        print("       Tip 1: Run `python draw_and_predict.py` to draw and save your own digits.")
        print("       Tip 2: Or place images into subfolders `data/custom_digits/0/` .. `9/`,")
        print("              or name files like `3_my_digit.png` directly inside `data/custom_digits/`.")
        return

    models = load_all_models()
    if not models:
        print("[Error] No trained models found. Please run `python train_and_compare.py` first.")
        return

    print(f"[Info] Evaluating {len(X_custom)} custom handwritten digit(s) from: {folder}\n")
    print(f"{'Model':<20s} | {'Accuracy':>9s} | {'Correct':>9s} | {'Macro-F1':>9s}")
    print("-" * 58)

    summary: List[Dict[str, object]] = []
    preds_by_model: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        y_pred = model.predict(X_custom)
        preds_by_model[name] = y_pred
        metrics = evaluate_predictions(y_custom, y_pred)
        correct = int((y_pred == y_custom).sum())
        print(f"{name:<20s} | {metrics['accuracy']*100:8.2f}% | {correct:>4d}/{len(y_custom):<4d} | {metrics['macro_f1']*100:8.2f}%")
        summary.append({
            "model": name,
            "accuracy": metrics["accuracy"],
            "correct": correct,
            "total": int(len(y_custom)),
            "macro_f1": metrics["macro_f1"],
            "per_class_accuracy": metrics["per_class_accuracy"],
        })

    # Save visual grid (focus on core models for readability)
    core_keys = [k for k in ["Mean", "SVD", "HOSVD", "RBF-SVM", "MLP (Neural Net)", "CNN (ConvNet)", "Mini-ResNet"] if k in preds_by_model]
    grid_path = OUTPUTS_DIR / "custom_digits_predictions.png"
    plot_custom_predictions_grid(
        X_custom,
        y_custom,
        {k: preds_by_model[k] for k in core_keys},
        save_path=grid_path,
        max_samples=20,
    )

    out_json = OUTPUTS_DIR / "custom_digits_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "folder": str(folder),
                "num_samples": int(len(X_custom)),
                "files": [str(p) for p in paths],
                "results": summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\n[Done] Custom evaluation JSON saved to: {out_json}")
    print(f"[Done] Visual prediction grid saved to: {grid_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate all trained models on your own handwritten digits.")
    parser.add_argument("--folder", type=str, default=str(CUSTOM_DIGITS_DIR), help="Path to custom digits folder")
    args = parser.parse_args()
    evaluate_custom_folder(args.folder)
