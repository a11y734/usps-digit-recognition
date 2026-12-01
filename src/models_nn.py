"""Neural Network models (PyTorch) for USPS 16x16 Handwritten Digit Recognition.

Implemented models:
1. MLPClassifierTorch       : 3-layer Multi-Layer Perceptron with BatchNorm + Dropout.
2. CNNClassifierTorch       : 2D Convolutional Neural Network with light data augmentation.
3. MiniResNetClassifierTorch: Residual CNN (2 residual stages + global average pooling).

All models expose a scikit-learn-style API:
    fit(X_train, y_train, X_val=None, y_val=None)
    predict(X)
    predict_proba(X)
    save(path) / load(path)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Apply lightweight random affine-like jitter (small translation + scale/noise) to (B, 1, 16, 16).

    Helps neural networks generalize much better to real user handwritten digits!
    """
    B = x.size(0)
    device = x.device
    # Random rotation (-10 to +10 deg), scale (0.90 to 1.10), translation (-1.5 to +1.5 px)
    angles = (torch.rand(B, device=device) * 20.0 - 10.0) * (np.pi / 180.0)
    scales = torch.rand(B, device=device) * 0.20 + 0.90
    tx = (torch.rand(B, device=device) * 3.0 - 1.5) / 8.0
    ty = (torch.rand(B, device=device) * 3.0 - 1.5) / 8.0

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales

    theta = torch.zeros(B, 2, 3, device=device, dtype=x.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x_aug = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # Subtle Gaussian noise
    noise = torch.randn_like(x_aug) * 0.03
    return torch.clamp(x_aug + noise, 0.0, 1.0)


class _MLPNet(nn.Module):
    def __init__(self, hidden1: int = 256, hidden2: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _CNNNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 -> 8
            nn.Dropout2d(0.15),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8 -> 4
            nn.Dropout2d(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class _ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x), inplace=True)
        return out


class _MiniResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = _ResidualBlock(32, 32, stride=1)   # 16x16
        self.layer2 = _ResidualBlock(32, 64, stride=2)   # 8x8
        self.layer3 = _ResidualBlock(64, 96, stride=2)   # 4x4
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.25)
        self.fc = nn.Linear(96, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


class _TorchDigitClassifier:
    """Base wrapper providing unified train/predict/save/load for PyTorch digit models."""

    name = "TorchNN"
    arch_type = "base"

    def __init__(
        self,
        net: nn.Module,
        epochs: int = 20,
        batch_size: int = 128,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net.to(self.device)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.augment = augment
        self.seed = seed
        self.history_: Dict[str, List[float]] = {"train_loss": [], "train_acc": [], "val_acc": []}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "_TorchDigitClassifier":
        _set_seed(self.seed)
        X_t = torch.tensor(X_train.reshape(-1, 1, 16, 16), dtype=torch.float32)
        y_t = torch.tensor(y_train, dtype=torch.long)
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

        self.history_ = {"train_loss": [], "train_acc": [], "val_acc": []}
        best_state = None
        best_val_acc = -1.0

        for epoch in range(self.epochs):
            self.net.train()
            total_loss = 0.0
            correct = 0
            total = 0

            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                if self.augment:
                    xb = _augment_batch(xb)

                optimizer.zero_grad()
                logits = self.net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item()) * yb.size(0)
                correct += int((logits.argmax(dim=1) == yb).sum().item())
                total += int(yb.size(0))

            scheduler.step()
            train_loss = total_loss / max(total, 1)
            train_acc = correct / max(total, 1)
            self.history_["train_loss"].append(train_loss)
            self.history_["train_acc"].append(train_acc)

            if X_val is not None and y_val is not None:
                val_preds = self.predict(X_val)
                val_acc = float((val_preds == y_val).mean())
                self.history_["val_acc"].append(val_acc)
                if val_acc >= best_val_acc:
                    best_val_acc = val_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        X_t = torch.tensor(X.reshape(-1, 1, 16, 16), dtype=torch.float32)
        probs_list = []
        for i in range(0, len(X_t), 512):
            xb = X_t[i : i + 512].to(self.device)
            logits = self.net(xb)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            probs_list.append(probs)
        return np.concatenate(probs_list, axis=0) if probs_list else np.empty((0, 10), dtype=np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch_type": self.arch_type,
                "name": self.name,
                "state_dict": self.net.state_dict(),
                "history": self.history_,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "_TorchDigitClassifier":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        arch = ckpt["arch_type"]
        if arch == "mlp":
            obj = MLPClassifierTorch()
        elif arch == "cnn":
            obj = CNNClassifierTorch()
        elif arch == "resnet":
            obj = MiniResNetClassifierTorch()
        else:
            raise ValueError(f"Unknown arch_type: {arch}")
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.history_ = ckpt.get("history", {})
        obj.net.eval()
        return obj


class MLPClassifierTorch(_TorchDigitClassifier):
    name = "MLP (Neural Net)"
    arch_type = "mlp"

    def __init__(self, epochs: int = 25, batch_size: int = 128, lr: float = 2e-3, augment: bool = True) -> None:
        super().__init__(_MLPNet(), epochs=epochs, batch_size=batch_size, lr=lr, augment=augment)


class CNNClassifierTorch(_TorchDigitClassifier):
    name = "CNN (ConvNet)"
    arch_type = "cnn"

    def __init__(self, epochs: int = 25, batch_size: int = 128, lr: float = 1.5e-3, augment: bool = True) -> None:
        super().__init__(_CNNNet(), epochs=epochs, batch_size=batch_size, lr=lr, augment=augment)


class MiniResNetClassifierTorch(_TorchDigitClassifier):
    name = "Mini-ResNet"
    arch_type = "resnet"

    def __init__(self, epochs: int = 25, batch_size: int = 128, lr: float = 1.5e-3, augment: bool = True) -> None:
        super().__init__(_MiniResNet(), epochs=epochs, batch_size=batch_size, lr=lr, augment=augment)
