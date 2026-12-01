"""USPS Dataset loader and handwritten digit image preprocessing utilities.

Supports:
1. Kaggle `usps.h5` file (https://www.kaggle.com/bistaumanga/usps-dataset)
2. Local cached `.npz` file
3. Automatic download via `torchvision.datasets.USPS` (exact 7,291 train / 2,007 test split)
4. Fallback automatic download via `sklearn.datasets.fetch_openml` (data_id=41082)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
USPS_DIR = DATA_DIR / "usps"
CUSTOM_DIGITS_DIR = DATA_DIR / "custom_digits"


def _normalize_usps(X: np.ndarray) -> np.ndarray:
    """Normalize USPS pixel values to float32 in [0.0, 1.0]."""
    X = np.asarray(X, dtype=np.float32)
    x_min, x_max = float(X.min()), float(X.max())
    if x_min < -0.1:
        # LIBSVM / OpenML USPS is often in [-1, 1]
        X = (X + 1.0) / 2.0
    elif x_max > 1.5:
        # 0..255 uint8 scale
        X = X / 255.0
    return np.clip(X, 0.0, 1.0)


def load_usps_dataset(
    h5_path: Optional[str | Path] = None,
    cache_dir: str | Path = USPS_DIR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the USPS dataset (16x16 grayscale digits, labels 0-9).

    Returns:
        X_train: shape (N_train, 16, 16), float32 in [0, 1]
        y_train: shape (N_train,), int64 in 0..9
        X_test:  shape (N_test, 16, 16), float32 in [0, 1]
        y_test:  shape (N_test,), int64 in 0..9
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = cache_dir / "usps_cache.npz"

    # 1. Check explicit or default Kaggle usps.h5
    candidate_h5 = Path(h5_path) if h5_path else cache_dir / "usps.h5"
    if candidate_h5.exists():
        try:
            import h5py

            with h5py.File(candidate_h5, "r") as hf:
                train_grp = hf["train"]
                test_grp = hf["test"]
                X_train = _normalize_usps(train_grp["data"][:]).reshape(-1, 16, 16)
                y_train = np.asarray(train_grp["target"][:], dtype=np.int64)
                X_test = _normalize_usps(test_grp["data"][:]).reshape(-1, 16, 16)
                y_test = np.asarray(test_grp["target"][:], dtype=np.int64)
            print(f"[Data] Loaded Kaggle USPS HDF5 from: {candidate_h5}")
            return X_train, y_train, X_test, y_test
        except Exception as exc:
            print(f"[Data] Warning: failed to read {candidate_h5}: {exc}")

    # 2. Check local numpy cache
    if cache_npz.exists():
        data = np.load(cache_npz)
        print(f"[Data] Loaded cached USPS dataset from: {cache_npz}")
        return (
            data["X_train"].astype(np.float32),
            data["y_train"].astype(np.int64),
            data["X_test"].astype(np.float32),
            data["y_test"].astype(np.int64),
        )

    # 3. Try torchvision.datasets.USPS (official 7,291 / 2,007 split)
    try:
        from torchvision.datasets import USPS

        print("[Data] Downloading USPS via torchvision.datasets.USPS ...")
        tv_dir = cache_dir / "torchvision"
        train_ds = USPS(root=str(tv_dir), train=True, download=True)
        test_ds = USPS(root=str(tv_dir), train=False, download=True)

        X_train = _normalize_usps(train_ds.data).reshape(-1, 16, 16)
        y_train = np.asarray(train_ds.targets, dtype=np.int64)
        X_test = _normalize_usps(test_ds.data).reshape(-1, 16, 16)
        y_test = np.asarray(test_ds.targets, dtype=np.int64)

        np.savez_compressed(
            cache_npz,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
        print(f"[Data] Downloaded and cached USPS ({len(X_train)} train, {len(X_test)} test).")
        return X_train, y_train, X_test, y_test
    except Exception as exc:
        print(f"[Data] torchvision USPS download unavailable ({exc}), trying OpenML ...")

    # 4. Fallback: scikit-learn OpenML USPS (data_id=41082, 9,298 samples total)
    from sklearn.datasets import fetch_openml

    print("[Data] Downloading USPS from OpenML (data_id=41082) ...")
    usps = fetch_openml(data_id=41082, as_frame=False, parser="auto")
    X_all = _normalize_usps(usps.data).reshape(-1, 16, 16)
    y_raw = np.asarray(usps.target, dtype=np.int64)
    # OpenML labels for USPS are sometimes 1..10 instead of 0..9
    if y_raw.min() == 1 and y_raw.max() == 10:
        y_raw = y_raw - 1

    # Standard USPS split is first 7,291 train and remaining 2,007 test
    n_train = 7291
    X_train, y_train = X_all[:n_train], y_raw[:n_train]
    X_test, y_test = X_all[n_train:], y_raw[n_train:]

    np.savez_compressed(
        cache_npz,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    print(f"[Data] Downloaded from OpenML and cached ({len(X_train)} train, {len(X_test)} test).")
    return X_train, y_train, X_test, y_test


def preprocess_handwritten_image(
    image: Image.Image | np.ndarray | str | Path,
    invert_if_light_bg: bool = True,
    target_size: int = 16,
    inner_box: int = 12,
) -> np.ndarray:
    """Preprocess an arbitrary handwritten digit image into USPS 16x16 float32 [0, 1] format.

    Steps:
    1. Convert to grayscale.
    2. Detect whether background is light (paper photo) and invert so strokes are bright.
    3. Suppress light background noise via percentile/thresholding.
    4. Crop tight bounding box around the digit.
    5. Resize preserving aspect ratio into `inner_box x inner_box` with smooth resampling.
    6. Center by center-of-mass inside a `target_size x target_size` canvas.
    7. Normalize intensity to [0, 1].
    """
    if isinstance(image, (str, Path)):
        pil_img = Image.open(image).convert("L")
    elif isinstance(image, np.ndarray):
        arr = image.astype(np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        pil_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    else:
        pil_img = image.convert("L")

    arr = np.asarray(pil_img, dtype=np.float32)

    # Check border pixels to decide if background is light (e.g., white paper)
    if invert_if_light_bg:
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        if float(np.median(border)) > 127.0:
            arr = 255.0 - arr

    # Remove low-level background noise
    arr = arr - float(np.percentile(arr, 15))
    arr = np.clip(arr, 0.0, 255.0)
    max_val = float(arr.max())
    if max_val < 1e-3:
        return np.zeros((target_size, target_size), dtype=np.float32)
    arr = arr / max_val

    # Threshold mask to find ink bounding box
    mask = arr > 0.15
    if not np.any(mask):
        return np.zeros((target_size, target_size), dtype=np.float32)

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    cropped = arr[r0:r1, c0:c1]

    # Slight blur before downsampling if source image is large, so thin strokes survive 16x16 resize
    crop_h, crop_w = cropped.shape
    crop_pil = Image.fromarray((cropped * 255.0).astype(np.uint8), mode="L")
    if max(crop_h, crop_w) >= 64:
        crop_pil = crop_pil.filter(ImageFilter.GaussianBlur(radius=max(crop_h, crop_w) / 48.0))

    scale = inner_box / float(max(crop_h, crop_w))
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))
    resized = np.asarray(
        crop_pil.resize((new_w, new_h), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0

    # Place on target_size x target_size canvas
    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    # Shift slightly toward center-of-mass (matches USPS centering)
    total_mass = float(canvas.sum())
    if total_mass > 1e-6:
        yy, xx = np.indices(canvas.shape, dtype=np.float32)
        cy = float((yy * canvas).sum() / total_mass)
        cx = float((xx * canvas).sum() / total_mass)
        shift_y = int(round((target_size - 1) / 2.0 - cy))
        shift_x = int(round((target_size - 1) / 2.0 - cx))
        shift_y = max(-2, min(2, shift_y))
        shift_x = max(-2, min(2, shift_x))
        shifted = np.zeros_like(canvas)
        src_y0 = max(0, -shift_y)
        src_y1 = min(target_size, target_size - shift_y)
        src_x0 = max(0, -shift_x)
        src_x1 = min(target_size, target_size - shift_x)
        dst_y0 = max(0, shift_y)
        dst_y1 = min(target_size, target_size + shift_y)
        dst_x0 = max(0, shift_x)
        dst_x1 = min(target_size, target_size + shift_x)
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = canvas[src_y0:src_y1, src_x0:src_x1]
        canvas = shifted

    # Contrast stretch to [0, 1]
    c_max = float(canvas.max())
    if c_max > 1e-6:
        canvas = canvas / c_max
    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


def load_custom_digits_folder(
    folder: str | Path = CUSTOM_DIGITS_DIR,
) -> Tuple[np.ndarray, np.ndarray, List[Path]]:
    """Load user-collected handwritten digit images from a directory.

    Supported directory conventions:
      1. Subfolders named `0/` .. `9/` containing images (.png, .jpg, .jpeg, .bmp)
      2. Flat files named `<label>_anything.png` (e.g. `3_001.png`, `7_test.jpg`)

    Returns:
        X: shape (N, 16, 16) float32 in [0, 1]
        y: shape (N,) int64 in 0..9
        paths: list of image file paths
    """
    folder = Path(folder)
    if not folder.exists():
        return np.empty((0, 16, 16), dtype=np.float32), np.empty((0,), dtype=np.int64), []

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    images: List[np.ndarray] = []
    labels: List[int] = []
    paths: List[Path] = []

    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        label: Optional[int] = None
        if p.parent != folder and p.parent.name.isdigit() and len(p.parent.name) == 1:
            label = int(p.parent.name)
        elif p.stem and p.stem[0].isdigit():
            label = int(p.stem[0])
        if label is None or not (0 <= label <= 9):
            continue

        img_16 = preprocess_handwritten_image(p)
        images.append(img_16)
        labels.append(label)
        paths.append(p)

    if not images:
        return np.empty((0, 16, 16), dtype=np.float32), np.empty((0,), dtype=np.int64), []

    return np.stack(images, axis=0), np.asarray(labels, dtype=np.int64), paths
