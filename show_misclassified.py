"""Visualize misclassified USPS test digits (up to 2 examples per true digit 0-9).

Generates:
  - outputs/misclassified_Mini-ResNet.png
  - outputs/misclassified_SVD.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from draw_and_predict import load_all_models
from src.data_loader import PROJECT_ROOT, load_usps_dataset

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def plot_misclassified_for_model(
    model_name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    per_digit: int = 2,
    save_path: Path | None = None,
) -> None:
    probs = model.predict_proba(X_test)
    preds = np.argmax(probs, axis=1)

    fig, axes = plt.subplots(10, per_digit, figsize=(3.2 * per_digit + 1.2, 22))
    fig.suptitle(
        f"Misclassified USPS Test Digits — {model_name}\n(Up to {per_digit} examples per true digit 0–9)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    total_errors = int((preds != y_test).sum())
    for d in range(10):
        wrong_idx = np.where((y_test == d) & (preds != d))[0]
        # Sort by highest wrong confidence first (or lowest true-class prob) to show interesting errors
        wrong_idx = wrong_idx[np.argsort(-probs[wrong_idx, preds[wrong_idx]])]

        for j in range(per_digit):
            ax = axes[d, j]
            if j < len(wrong_idx):
                idx = int(wrong_idx[j])
                pred_d = int(preds[idx])
                conf = float(probs[idx, pred_d]) * 100.0
                ax.imshow(X_test[idx], cmap="gray")
                ax.set_title(
                    f"True: {d} → Pred: {pred_d} ({conf:.1f}%)\n[Test #{idx}]",
                    fontsize=9.5,
                    color="#B91C1C",
                )
            else:
                ax.imshow(np.zeros((16, 16)), cmap="gray")
                ax.set_title(
                    f"Digit {d}: only {len(wrong_idx)} error(s)",
                    fontsize=9,
                    color="#6B7280",
                )
            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    if save_path is None:
        safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "-")
        save_path = OUTPUTS_DIR / f"misclassified_{safe_name}.png"
    plt.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[{model_name}] Total errors: {total_errors}/{len(y_test)} -> Saved: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Show misclassified digits (0-9) for trained models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Mini-ResNet", "SVD"],
        help="Model names to visualize",
    )
    parser.add_argument("--per-digit", type=int, default=2, help="Examples per digit")
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    _, _, X_test, y_test = load_usps_dataset()
    models = load_all_models()

    for mname in args.models:
        if mname not in models:
            print(f"[Warn] Model '{mname}' not found. Available: {list(models.keys())}")
            continue
        plot_misclassified_for_model(mname, models[mname], X_test, y_test, per_digit=args.per_digit)


if __name__ == "__main__":
    main()
