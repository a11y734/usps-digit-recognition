"""Linear / Subspace / Tensor and Classical ML models for USPS Handwritten Digit Recognition.

Implemented models:
1. MeanClassifier  : Nearest Centroid (Euclidean distance to class mean image).
2. SVDClassifier   : Class-wise Truncated SVD Orthogonal Subspace Projection.
3. HOSVDClassifier : Per-class 3rd-order Tucker / HOSVD (mode-1 rows, mode-2 cols, mode-3 core basis).
4. KNNClassifier   : k-Nearest Neighbors wrapper (classical distance baseline).
5. SVMClassifier   : RBF-kernel Support Vector Machine wrapper (classical kernel baseline).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


def _scores_to_probs(distances: np.ndarray, temperature: float = 0.25) -> np.ndarray:
    """Convert non-negative distances/residuals (N, C) into pseudo-probabilities via softmax(-d / T)."""
    scaled = -distances / max(temperature, 1e-6)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


class MeanClassifier:
    """Nearest-Mean (Centroid) classifier for 16x16 digits."""

    name = "Mean"

    def __init__(self) -> None:
        self.means_: np.ndarray | None = None  # (10, 256)
        self.classes_: np.ndarray = np.arange(10, dtype=np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MeanClassifier":
        X_flat = X.reshape(len(X), -1).astype(np.float64)
        self.classes_ = np.unique(y)
        self.means_ = np.stack([X_flat[y == c].mean(axis=0) for c in self.classes_], axis=0)
        return self

    def decision_distances(self, X: np.ndarray) -> np.ndarray:
        assert self.means_ is not None
        X_flat = X.reshape(len(X), -1).astype(np.float64)
        # (N, 1, D) - (1, C, D) -> Euclidean distance (N, C)
        diff = X_flat[:, None, :] - self.means_[None, :, :]
        return np.linalg.norm(diff, axis=2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        dists = self.decision_distances(X)
        return self.classes_[np.argmin(dists, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dists = self.decision_distances(X)
        return _scores_to_probs(dists, temperature=0.8)

    def num_parameters(self) -> int:
        assert self.means_ is not None
        return int(self.means_.size)


class SVDClassifier:
    """Class-wise Truncated SVD Subspace Classifier (Eldén, Matrix Methods in Data Mining).

    For each digit class c, computes the top-k left singular vectors U_c ∈ R^{256 x k}
    of the training matrix A_c ∈ R^{256 x N_c}.
    A test image z ∈ R^{256} is assigned to the class with minimum orthogonal residual:
        r_c(z) = ||(I - U_c U_c^T) z||_2
    """

    name = "SVD"

    def __init__(self, rank: int = 16) -> None:
        self.rank = int(rank)
        self.bases_: Dict[int, np.ndarray] = {}
        self.singular_values_: Dict[int, np.ndarray] = {}
        self.classes_: np.ndarray = np.arange(10, dtype=np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVDClassifier":
        X_flat = X.reshape(len(X), -1).astype(np.float64)
        self.classes_ = np.unique(y)
        self.bases_.clear()
        self.singular_values_.clear()

        for c in self.classes_:
            A_c = X_flat[y == c].T  # (256, N_c)
            U, S, _ = np.linalg.svd(A_c, full_matrices=False)
            k = min(self.rank, U.shape[1])
            self.bases_[int(c)] = U[:, :k]
            self.singular_values_[int(c)] = S
        return self

    def decision_residuals(self, X: np.ndarray) -> np.ndarray:
        X_flat = X.reshape(len(X), -1).astype(np.float64)  # (N, 256)
        norms_sq = np.sum(X_flat ** 2, axis=1)  # (N,)
        residuals = np.zeros((len(X_flat), len(self.classes_)), dtype=np.float64)

        for idx, c in enumerate(self.classes_):
            U_c = self.bases_[int(c)]  # (256, k)
            proj = X_flat @ U_c  # (N, k)
            proj_norm_sq = np.sum(proj ** 2, axis=1)
            residuals[:, idx] = np.sqrt(np.maximum(0.0, norms_sq - proj_norm_sq))
        return residuals

    def predict(self, X: np.ndarray) -> np.ndarray:
        res = self.decision_residuals(X)
        return self.classes_[np.argmin(res, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        res = self.decision_residuals(X)
        return _scores_to_probs(res, temperature=0.35)

    def num_parameters(self) -> int:
        return int(sum(U.size for U in self.bases_.values()))


class HOSVDClassifier:
    """Higher-Order SVD (3-mode Tucker Decomposition) Classifier for 16x16 digits.

    For each digit class c:
      1. Form 3rd-order tensor T_c ∈ R^{16 x 16 x N_c} (mode-1: rows, mode-2: cols, mode-3: samples).
      2. Compute mode-1 truncated SVD -> U1_c ∈ R^{16 x r1}.
      3. Compute mode-2 truncated SVD -> U2_c ∈ R^{16 x r2}.
      4. Project every sample into the (r1 x r2) spatial bilinear subspace:
            G_c[n] = U1_c^T @ T_c[:, :, n] @ U2_c  ∈ R^{r1 x r2}.
      5. Vectorize G_c into (r1*r2, N_c) and compute top-r3 left singular vectors W_c ∈ R^{(r1*r2) x r3}.
         Equivalently, each class is represented by r3 orthonormal 2D eigen-digits constrained
         to the Tucker spatial subspace span(U1_c ⊗ U2_c).

    Test classification:
      For test image Z ∈ R^{16 x 16}:
        z_tilde = vec(U1_c^T @ Z @ U2_c) ∈ R^{r1*r2}
        residual r_c(Z) = sqrt(max(0, ||Z||_F^2 - ||W_c^T z_tilde||_2^2))
      Predict argmin_c r_c(Z).
    """

    name = "HOSVD"

    def __init__(self, r1: int = 12, r2: int = 12, r3: int = 16) -> None:
        self.r1 = int(r1)
        self.r2 = int(r2)
        self.r3 = int(r3)
        self.U1_: Dict[int, np.ndarray] = {}
        self.U2_: Dict[int, np.ndarray] = {}
        self.W_: Dict[int, np.ndarray] = {}
        self.classes_: np.ndarray = np.arange(10, dtype=np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HOSVDClassifier":
        X_3d = X.reshape(len(X), 16, 16).astype(np.float64)
        self.classes_ = np.unique(y)
        self.U1_.clear()
        self.U2_.clear()
        self.W_.clear()

        for c in self.classes_:
            # T_c has shape (16, 16, N_c)
            T_c = np.transpose(X_3d[y == c], (1, 2, 0))
            n_c = T_c.shape[2]

            # Mode-1 unfolding: (16, 16 * N_c)
            T1 = T_c.reshape(16, 16 * n_c)
            U1_full, _, _ = np.linalg.svd(T1, full_matrices=False)
            r1 = min(self.r1, U1_full.shape[1])
            U1 = U1_full[:, :r1]

            # Mode-2 unfolding: (16, 16 * N_c)
            T2 = np.transpose(T_c, (1, 0, 2)).reshape(16, 16 * n_c)
            U2_full, _, _ = np.linalg.svd(T2, full_matrices=False)
            r2 = min(self.r2, U2_full.shape[1])
            U2 = U2_full[:, :r2]

            # Spatial projection: G_c[n] = U1^T @ X[n] @ U2 -> (N_c, r1, r2)
            X_c = X_3d[y == c]  # (N_c, 16, 16)
            G_c = np.einsum("ai,nij,jb->nab", U1.T, X_c, U2)
            G_mat = G_c.reshape(n_c, r1 * r2).T  # (r1*r2, N_c)

            # Mode-3 core subspace: top r3 left singular vectors of G_mat
            W_full, _, _ = np.linalg.svd(G_mat, full_matrices=False)
            r3 = min(self.r3, W_full.shape[1])
            W = W_full[:, :r3]

            self.U1_[int(c)] = U1
            self.U2_[int(c)] = U2
            self.W_[int(c)] = W
        return self

    def decision_residuals(self, X: np.ndarray) -> np.ndarray:
        X_3d = X.reshape(len(X), 16, 16).astype(np.float64)
        norms_sq = np.sum(X_3d ** 2, axis=(1, 2))  # (N,)
        residuals = np.zeros((len(X_3d), len(self.classes_)), dtype=np.float64)

        for idx, c in enumerate(self.classes_):
            U1 = self.U1_[int(c)]
            U2 = self.U2_[int(c)]
            W = self.W_[int(c)]
            # Project test images: (N, r1, r2) -> (N, r1*r2)
            Z_tilde = np.einsum("ai,nij,jb->nab", U1.T, X_3d, U2).reshape(len(X_3d), -1)
            coeffs = Z_tilde @ W  # (N, r3)
            proj_norm_sq = np.sum(coeffs ** 2, axis=1)
            residuals[:, idx] = np.sqrt(np.maximum(0.0, norms_sq - proj_norm_sq))
        return residuals

    def predict(self, X: np.ndarray) -> np.ndarray:
        res = self.decision_residuals(X)
        return self.classes_[np.argmin(res, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        res = self.decision_residuals(X)
        return _scores_to_probs(res, temperature=0.35)

    def get_reconstructed_basis_images(self, digit: int, count: int = 6) -> np.ndarray:
        """Reconstruct top `count` 16x16 eigen-digit basis images for a class."""
        U1 = self.U1_[digit]
        U2 = self.U2_[digit]
        W = self.W_[digit]
        r1, r2 = U1.shape[1], U2.shape[1]
        k = min(count, W.shape[1])
        imgs = []
        for j in range(k):
            core_slice = W[:, j].reshape(r1, r2)
            imgs.append(U1 @ core_slice @ U2.T)
        return np.stack(imgs, axis=0)

    def num_parameters(self) -> int:
        total = 0
        for c in self.classes_:
            ci = int(c)
            total += self.U1_[ci].size + self.U2_[ci].size + self.W_[ci].size
        return int(total)


class KNNBaseline:
    """k-Nearest Neighbors classifier (distance-based baseline)."""

    name = "k-NN (k=3)"

    def __init__(self, n_neighbors: int = 3) -> None:
        self.model = KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance", n_jobs=-1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNBaseline":
        self.model.fit(X.reshape(len(X), -1), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X.reshape(len(X), -1))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X.reshape(len(X), -1))


class SVMBaseline:
    """RBF-Kernel Support Vector Machine (strong classical ML baseline)."""

    name = "RBF-SVM"

    def __init__(self, C: float = 10.0, gamma: str | float = "scale") -> None:
        self.model = SVC(C=C, kernel="rbf", gamma=gamma, probability=True, random_state=42)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVMBaseline":
        self.model.fit(X.reshape(len(X), -1), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X.reshape(len(X), -1))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X.reshape(len(X), -1))


def save_pickle_model(model: object, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_pickle_model(path: str | Path) -> object:
    with open(path, "rb") as f:
        return pickle.load(f)
