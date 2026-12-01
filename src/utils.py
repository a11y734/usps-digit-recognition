"""Evaluation and visualization utilities for USPS Digit Recognition experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    per_class_acc = {}
    for d in range(10):
        mask = y_true == d
        per_class_acc[str(d)] = float((y_pred[mask] == d).mean()) if mask.any() else None
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm.tolist(),
    }


def plot_mean_digits(means: np.ndarray, save_path: str | Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
    fig.suptitle("USPS Training Set: Class Mean Images (0-9)", fontsize=14, fontweight="bold")
    for d, ax in enumerate(axes.flat):
        ax.imshow(means[d].reshape(16, 16), cmap="gray")
        ax.set_title(f"Digit {d}", fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_svd_and_hosvd_bases(
    svd_model,
    hosvd_model,
    digit: int,
    save_path: str | Path,
    num_bases: int = 6,
) -> None:
    svd_U = svd_model.bases_[digit][:, :num_bases]
    hosvd_imgs = hosvd_model.get_reconstructed_basis_images(digit, count=num_bases)

    fig, axes = plt.subplots(2, num_bases, figsize=(2.1 * num_bases, 4.6))
    fig.suptitle(f"Top-{num_bases} Orthogonal Basis Images for Digit '{digit}' (SVD vs HOSVD)", fontsize=13, fontweight="bold")

    for i in range(num_bases):
        ax0 = axes[0, i]
        ax0.imshow(svd_U[:, i].reshape(16, 16), cmap="RdBu_r")
        ax0.set_title(f"SVD u_{i+1}", fontsize=10)
        ax0.axis("off")

        ax1 = axes[1, i]
        ax1.imshow(hosvd_imgs[i], cmap="RdBu_r")
        ax1.set_title(f"HOSVD b_{i+1}", fontsize=10)
        ax1.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_rank_sensitivity(
    svd_ranks: List[int],
    svd_accs: List[float],
    hosvd_r3_list: List[int],
    hosvd_curves: Dict[str, List[float]],
    mean_acc: float,
    save_path: str | Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.axhline(mean_acc * 100.0, color="#888888", linestyle="--", linewidth=1.6, label=f"Mean ({mean_acc*100:.2f}%)")
    ax.plot(svd_ranks, [a * 100.0 for a in svd_accs], "o-", linewidth=2.2, markersize=6, label="SVD (full 16x16)")

    for label, accs in hosvd_curves.items():
        ax.plot(hosvd_r3_list, [a * 100.0 for a in accs], "s--", linewidth=1.8, markersize=5, label=label)

    ax.set_title("Subspace Rank Sensitivity: Mean vs SVD vs HOSVD (USPS Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Subspace Basis Dimension (SVD rank k / HOSVD core rank r3)", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results: List[Dict[str, object]], save_path: str | Path) -> None:
    names = [str(r["model"]) for r in results]
    accs = [float(r["test_accuracy"]) * 100.0 for r in results]

    colors = []
    for n in names:
        if n in ("Mean", "SVD", "HOSVD"):
            colors.append("#4C78A8")
        elif "SVM" in n or "k-NN" in n:
            colors.append("#F58518")
        else:
            colors.append("#54A24B")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.bar(names, accs, color=colors, edgecolor="#222222", linewidth=0.8)
    ax.set_ylim(max(0, min(accs) - 5), 100.5)
    ax.set_ylabel("USPS Test Accuracy (%)", fontsize=11)
    ax.set_title("USPS Handwritten Digit Recognition: Model Accuracy Comparison", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right", fontsize=10)

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.35,
            f"{acc:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    cms: Dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    n = len(cms)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.3 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (title, cm) in zip(axes_flat, cms.items()):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
        for i in range(10):
            for j in range(10):
                val = int(cm[i, j])
                if val > 0:
                    ax.text(
                        j,
                        i,
                        str(val),
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if val > thresh else "black",
                    )
    for ax in axes_flat[n:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_custom_predictions_grid(
    images: np.ndarray,
    y_true: np.ndarray,
    preds_by_model: Dict[str, np.ndarray],
    save_path: str | Path,
    max_samples: int = 20,
) -> None:
    n = min(len(images), max_samples)
    if n == 0:
        return
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    model_keys = list(preds_by_model.keys())
    for i in range(n):
        ax = axes_flat[i]
        ax.imshow(images[i], cmap="gray")
        lines = [f"True: {y_true[i]}"]
        for mk in model_keys:
            p = int(preds_by_model[mk][i])
            mark = "✓" if p == int(y_true[i]) else "✗"
            lines.append(f"{mk}: {p} {mark}")
        ax.set_title("\n".join(lines), fontsize=8)
        ax.axis("off")
    for ax in axes_flat[n:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
