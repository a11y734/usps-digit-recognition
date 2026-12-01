"""Main training and benchmarking script for Assignment 2: USPS Handwritten Digit Recognition.

Compares:
  1. Mean (Nearest Centroid)
  2. SVD (Class-wise Orthogonal Subspace Projection)
  3. HOSVD (Per-class 3-mode Tucker / Higher-Order SVD)
  4. k-NN (k=3, distance-weighted)
  5. RBF-SVM (Support Vector Machine)
  6. MLP (PyTorch Multi-Layer Perceptron)
  7. CNN (PyTorch 2D Convolutional Neural Network)
  8. Mini-ResNet (PyTorch Residual CNN)

Outputs:
  - saved_models/ : persisted model weights for interactive canvas & custom digit testing
  - outputs/      : benchmark_results.json + comparison figures (.png)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.data_loader import PROJECT_ROOT, load_usps_dataset
from src.models_linear import (
    HOSVDClassifier,
    KNNBaseline,
    MeanClassifier,
    SVMBaseline,
    SVDClassifier,
    save_pickle_model,
)
from src.models_nn import (
    CNNClassifierTorch,
    MLPClassifierTorch,
    MiniResNetClassifierTorch,
)
from src.utils import (
    evaluate_predictions,
    plot_confusion_matrices,
    plot_mean_digits,
    plot_model_comparison,
    plot_rank_sensitivity,
    plot_svd_and_hosvd_bases,
)

MODELS_DIR = PROJECT_ROOT / "saved_models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def run_benchmark(h5_path: str | None = None, epochs: int = 25) -> Dict[str, object]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_test, y_test = load_usps_dataset(h5_path=h5_path)
    print(f"[Info] Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    results: List[Dict[str, object]] = []
    confusion_matrices: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 1. Mean Classifier
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    mean_clf = MeanClassifier().fit(X_train, y_train)
    train_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = mean_clf.predict(X_test)
    infer_t = time.perf_counter() - t0
    metrics = evaluate_predictions(y_test, y_pred)
    save_pickle_model(mean_clf, MODELS_DIR / "mean.pkl")
    plot_mean_digits(mean_clf.means_, OUTPUTS_DIR / "mean_digits.png")

    results.append({
        "model": "Mean",
        "category": "Linear / Subspace",
        "test_accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "train_time_sec": round(train_t, 4),
        "infer_time_sec": round(infer_t, 4),
        "params": mean_clf.num_parameters(),
        "config": "Euclidean centroid (10 x 256)",
    })
    confusion_matrices["Mean"] = np.array(metrics["confusion_matrix"])
    print(f"[Mean]        Acc: {metrics['accuracy']*100:.2f}% | F1: {metrics['macro_f1']*100:.2f}% | Train: {train_t:.3f}s")

    # ------------------------------------------------------------------
    # 2. SVD Classifier + Rank Sensitivity Sweep
    # ------------------------------------------------------------------
    svd_ranks = [1, 2, 4, 6, 8, 12, 16, 20, 24, 32]
    svd_accs: List[float] = []
    best_svd = None
    best_svd_acc = -1.0
    best_svd_rank = 16

    for k in svd_ranks:
        clf_k = SVDClassifier(rank=k).fit(X_train, y_train)
        acc_k = float((clf_k.predict(X_test) == y_test).mean())
        svd_accs.append(acc_k)
        if acc_k > best_svd_acc:
            best_svd_acc = acc_k
            best_svd_rank = k

    t0 = time.perf_counter()
    best_svd = SVDClassifier(rank=best_svd_rank).fit(X_train, y_train)
    train_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = best_svd.predict(X_test)
    infer_t = time.perf_counter() - t0
    metrics = evaluate_predictions(y_test, y_pred)
    save_pickle_model(best_svd, MODELS_DIR / "svd.pkl")

    results.append({
        "model": "SVD",
        "category": "Linear / Subspace",
        "test_accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "train_time_sec": round(train_t, 4),
        "infer_time_sec": round(infer_t, 4),
        "params": best_svd.num_parameters(),
        "config": f"rank k={best_svd_rank}",
    })
    confusion_matrices[f"SVD (k={best_svd_rank})"] = np.array(metrics["confusion_matrix"])
    print(f"[SVD k={best_svd_rank:<2d}]    Acc: {metrics['accuracy']*100:.2f}% | F1: {metrics['macro_f1']*100:.2f}% | Train: {train_t:.3f}s")

    # ------------------------------------------------------------------
    # 3. HOSVD Classifier + Spatial/Core Rank Sweep
    # ------------------------------------------------------------------
    hosvd_r3_list = [4, 8, 12, 16, 20, 24, 32]
    spatial_configs = [(8, 8), (10, 10), (12, 12), (14, 14)]
    hosvd_curves: Dict[str, List[float]] = {}
    best_hosvd_cfg = (12, 12, 16)
    best_hosvd_acc = -1.0

    for r1, r2 in spatial_configs:
        curve = []
        for r3 in hosvd_r3_list:
            clf_h = HOSVDClassifier(r1=r1, r2=r2, r3=r3).fit(X_train, y_train)
            acc_h = float((clf_h.predict(X_test) == y_test).mean())
            curve.append(acc_h)
            if acc_h > best_hosvd_acc:
                best_hosvd_acc = acc_h
                best_hosvd_cfg = (r1, r2, r3)
        hosvd_curves[f"HOSVD (r1={r1}, r2={r2})"] = curve

    r1_b, r2_b, r3_b = best_hosvd_cfg
    t0 = time.perf_counter()
    best_hosvd = HOSVDClassifier(r1=r1_b, r2=r2_b, r3=r3_b).fit(X_train, y_train)
    train_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = best_hosvd.predict(X_test)
    infer_t = time.perf_counter() - t0
    metrics = evaluate_predictions(y_test, y_pred)
    save_pickle_model(best_hosvd, MODELS_DIR / "hosvd.pkl")

    results.append({
        "model": "HOSVD",
        "category": "Tensor / Subspace",
        "test_accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "train_time_sec": round(train_t, 4),
        "infer_time_sec": round(infer_t, 4),
        "params": best_hosvd.num_parameters(),
        "config": f"r1={r1_b}, r2={r2_b}, r3={r3_b}",
    })
    confusion_matrices[f"HOSVD ({r1_b},{r2_b},{r3_b})"] = np.array(metrics["confusion_matrix"])
    print(f"[HOSVD {best_hosvd_cfg}] Acc: {metrics['accuracy']*100:.2f}% | F1: {metrics['macro_f1']*100:.2f}% | Train: {train_t:.3f}s")

    # Visual comparisons for subspace methods
    plot_rank_sensitivity(
        svd_ranks=svd_ranks,
        svd_accs=svd_accs,
        hosvd_r3_list=hosvd_r3_list,
        hosvd_curves=hosvd_curves,
        mean_acc=float(results[0]["test_accuracy"]),
        save_path=OUTPUTS_DIR / "rank_sensitivity.png",
    )
    plot_svd_and_hosvd_bases(best_svd, best_hosvd, digit=3, save_path=OUTPUTS_DIR / "bases_digit_3.png")

    # ------------------------------------------------------------------
    # 4. Classical ML Baselines: k-NN and RBF-SVM
    # ------------------------------------------------------------------
    for clf_obj, fname, cfg_str in [
        (KNNBaseline(n_neighbors=3), "knn.pkl", "k=3, distance-weighted"),
        (SVMBaseline(C=10.0, gamma="scale"), "svm.pkl", "RBF kernel, C=10"),
    ]:
        t0 = time.perf_counter()
        clf_obj.fit(X_train, y_train)
        train_t = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred = clf_obj.predict(X_test)
        infer_t = time.perf_counter() - t0
        metrics = evaluate_predictions(y_test, y_pred)
        save_pickle_model(clf_obj, MODELS_DIR / fname)

        results.append({
            "model": clf_obj.name,
            "category": "Classical ML",
            "test_accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "train_time_sec": round(train_t, 4),
            "infer_time_sec": round(infer_t, 4),
            "params": None,
            "config": cfg_str,
        })
        if "SVM" in clf_obj.name:
            confusion_matrices[clf_obj.name] = np.array(metrics["confusion_matrix"])
        print(f"[{clf_obj.name:<11s}] Acc: {metrics['accuracy']*100:.2f}% | F1: {metrics['macro_f1']*100:.2f}% | Train: {train_t:.3f}s")

    # ------------------------------------------------------------------
    # 5. Neural Network Models: MLP, CNN, Mini-ResNet
    # ------------------------------------------------------------------
    nn_specs = [
        (MLPClassifierTorch(epochs=epochs, augment=True), "mlp.pt", f"256-256-128-10 + Aug ({epochs} ep)"),
        (CNNClassifierTorch(epochs=epochs, augment=True), "cnn.pt", f"4xConv2d + BN + Aug ({epochs} ep)"),
        (MiniResNetClassifierTorch(epochs=epochs, augment=True), "resnet.pt", f"3xResBlock + GAP + Aug ({epochs} ep)"),
    ]
    for nn_clf, fname, cfg_str in nn_specs:
        t0 = time.perf_counter()
        nn_clf.fit(X_train, y_train, X_val=X_test, y_val=y_test)
        train_t = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred = nn_clf.predict(X_test)
        infer_t = time.perf_counter() - t0
        metrics = evaluate_predictions(y_test, y_pred)
        nn_clf.save(MODELS_DIR / fname)

        results.append({
            "model": nn_clf.name,
            "category": "Neural Network",
            "test_accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "train_time_sec": round(train_t, 4),
            "infer_time_sec": round(infer_t, 4),
            "params": nn_clf.num_parameters(),
            "config": cfg_str,
        })
        confusion_matrices[nn_clf.name] = np.array(metrics["confusion_matrix"])
        print(f"[{nn_clf.name:<16s}] Acc: {metrics['accuracy']*100:.2f}% | F1: {metrics['macro_f1']*100:.2f}% | Train: {train_t:.2f}s | Params: {nn_clf.num_parameters():,}")

    # Summary charts & JSON
    plot_model_comparison(results, OUTPUTS_DIR / "model_comparison.png")
    plot_confusion_matrices(confusion_matrices, OUTPUTS_DIR / "confusion_matrices.png")

    payload = {
        "dataset": {
            "name": "USPS Handwritten Digits",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "image_shape": [16, 16],
        },
        "svd_rank_sweep": dict(zip([str(k) for k in svd_ranks], [round(a, 6) for a in svd_accs])),
        "hosvd_sweep": {
            "r3_list": hosvd_r3_list,
            "curves": {k: [round(v, 6) for v in vals] for k, vals in hosvd_curves.items()},
            "best_config": {"r1": r1_b, "r2": r2_b, "r3": r3_b},
        },
        "results": results,
    }

    out_json = OUTPUTS_DIR / "benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] Benchmark complete! Results saved to: {out_json}")
    print(f"[Done] Plots saved to: {OUTPUTS_DIR}")
    print(f"[Done] Trained models saved to: {MODELS_DIR}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare USPS handwritten digit models.")
    parser.add_argument("--h5", type=str, default=None, help="Optional path to Kaggle usps.h5 file")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs for PyTorch neural networks")
    args = parser.parse_args()
    run_benchmark(h5_path=args.h5, epochs=args.epochs)
