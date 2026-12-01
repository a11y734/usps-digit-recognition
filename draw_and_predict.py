"""Interactive Handwritten Digit Canvas & Multi-Model Recognition GUI (Tkinter).

Features:
  - Draw digits with your mouse on a 280x280 canvas OR load any photo/image from disk.
  - Real-time 16x16 USPS-style preprocessing preview (crop, aspect-preserve resize, center-of-mass).
  - Simultaneous prediction by all trained models: Mean, SVD, HOSVD, k-NN, RBF-SVM, MLP, CNN, Mini-ResNet.
  - Save labeled drawings directly to `data/custom_digits/` to build your own handwritten digit dataset!
"""

from __future__ import annotations

import datetime
import json
import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from src.data_loader import CUSTOM_DIGITS_DIR, PROJECT_ROOT, preprocess_handwritten_image
from src.models_linear import load_pickle_model
from src.models_nn import _TorchDigitClassifier

MODELS_DIR = PROJECT_ROOT / "saved_models"
BENCHMARK_JSON = PROJECT_ROOT / "outputs" / "benchmark_results.json"

DEFAULT_ACCURACIES: Dict[str, float] = {
    "Mean": 0.8161,
    "SVD": 0.9422,
    "HOSVD": 0.9432,
    "k-NN (k=3)": 0.9497,
    "RBF-SVM": 0.9552,
    "MLP (Neural Net)": 0.9621,
    "CNN (ConvNet)": 0.9781,
    "Mini-ResNet": 0.9806,
}


def compute_model_weights(model_names: list[str]) -> Dict[str, float]:
    """Compute normalized log-odds weights ln(acc / (1 - acc)) from USPS benchmark results."""
    accs = dict(DEFAULT_ACCURACIES)
    if BENCHMARK_JSON.exists():
        try:
            with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("results", []):
                accs[str(item["model"])] = float(item["test_accuracy"])
        except Exception:
            pass

    raw_weights: Dict[str, float] = {}
    for name in model_names:
        acc = min(0.999, max(0.51, accs.get(name, 0.90)))
        raw_weights[name] = math.log(acc / (1.0 - acc))

    total = sum(raw_weights.values()) or 1.0
    return {name: w / total for name, w in raw_weights.items()}


def load_all_models() -> Dict[str, object]:
    models: Dict[str, object] = {}
    pkl_files = [
        ("Mean", "mean.pkl"),
        ("SVD", "svd.pkl"),
        ("HOSVD", "hosvd.pkl"),
        ("k-NN (k=3)", "knn.pkl"),
        ("RBF-SVM", "svm.pkl"),
    ]
    for label, fname in pkl_files:
        p = MODELS_DIR / fname
        if p.exists():
            models[label] = load_pickle_model(p)

    pt_files = [
        ("MLP (Neural Net)", "mlp.pt"),
        ("CNN (ConvNet)", "cnn.pt"),
        ("Mini-ResNet", "resnet.pt"),
    ]
    for label, fname in pt_files:
        p = MODELS_DIR / fname
        if p.exists():
            models[label] = _TorchDigitClassifier.load(p)
    return models


class DigitRecognizerApp:
    CANVAS_SIZE = 280
    BRUSH_RADIUS = 11

    def __init__(self, root: tk.Tk, models: Dict[str, object]) -> None:
        self.root = root
        self.models = models
        self.weights = compute_model_weights(list(models.keys()))
        self.root.title("USPS Handwritten Digit Recognition — Multi-Model Comparator")
        self.root.geometry("920x540")
        self.root.resizable(False, False)

        # Backing PIL image (black background, white ink)
        self.pil_image = Image.new("L", (self.CANVAS_SIZE, self.CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.pil_image)
        self.last_xy: Tuple[int, int] | None = None
        self.current_16x16: np.ndarray = np.zeros((16, 16), dtype=np.float32)

        self._build_ui()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill=tk.BOTH, expand=True)

        # Left column: Canvas + Controls
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 16))

        ttk.Label(left, text="手寫數字畫布 (Draw 0-9)", font=("Segoe UI", 12, "bold")).pack(anchor=tk.W, pady=(0, 6))

        self.canvas = tk.Canvas(
            left,
            width=self.CANVAS_SIZE,
            height=self.CANVAS_SIZE,
            bg="black",
            cursor="crosshair",
            highlightthickness=2,
            highlightbackground="#4C78A8",
        )
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        btn_row = ttk.Frame(left)
        btn_row.pack(fill=tk.X, pady=(10, 6))
        ttk.Button(btn_row, text="辨識 (Predict)", command=self.predict_current).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        ttk.Button(btn_row, text="清除 (Clear)", command=self.clear_canvas).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 4))
        ttk.Button(btn_row, text="匯入圖片...", command=self.load_image_file).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        # Save to custom_digits section
        save_frame = ttk.LabelFrame(left, text="收集個人手寫資料集 (Save to data/custom_digits)", padding=8)
        save_frame.pack(fill=tk.X, pady=(8, 0))

        ttk.Label(save_frame, text="真實數字標籤:").pack(side=tk.LEFT)
        self.label_var = tk.StringVar(value="0")
        label_combo = ttk.Combobox(
            save_frame,
            textvariable=self.label_var,
            values=[str(i) for i in range(10)],
            width=4,
            state="readonly",
        )
        label_combo.pack(side=tk.LEFT, padx=6)
        ttk.Button(save_frame, text="儲存此手寫樣本", command=self.save_custom_sample).pack(side=tk.LEFT, expand=True, fill=tk.X)

        self.status_var = tk.StringVar(value="請在左側畫布手寫數字，或點擊「匯入圖片」測試。")
        ttk.Label(left, textvariable=self.status_var, foreground="#444444", wraplength=280).pack(anchor=tk.W, pady=(8, 0))

        # Right column: 16x16 Preview + Prediction Table
        right = ttk.Frame(main)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        top_right = ttk.Frame(right)
        top_right.pack(fill=tk.X, pady=(0, 10))

        preview_box = ttk.Frame(top_right)
        preview_box.pack(side=tk.LEFT, padx=(0, 14))
        ttk.Label(preview_box, text="USPS 16x16 前處理預覽", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)
        self.preview_label = tk.Label(preview_box, bg="black", width=96, height=96, relief=tk.SOLID, bd=1)
        self.preview_label.pack(pady=(4, 0))
        self._update_preview(np.zeros((16, 16), dtype=np.float32))

        summary_box = ttk.Frame(top_right)
        summary_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ttk.Label(summary_box, text="加權整合預測 (Accuracy-Weighted Ensemble)", font=("Segoe UI", 11, "bold")).pack(anchor=tk.W)
        self.consensus_var = tk.StringVar(value="—")
        ttk.Label(summary_box, textvariable=self.consensus_var, font=("Segoe UI", 32, "bold"), foreground="#2B6CB0").pack(anchor=tk.W, pady=(6, 0))

        # Model results treeview
        ttk.Label(right, text="各模型預測比較 (依 USPS 測試準確率加權)", font=("Segoe UI", 11, "bold")).pack(anchor=tk.W, pady=(4, 4))

        cols = ("model", "weight", "pred", "conf", "top2")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=10)
        self.tree.heading("model", text="模型 (Model)")
        self.tree.heading("weight", text="權重")
        self.tree.heading("pred", text="預測數字")
        self.tree.heading("conf", text="信心分數")
        self.tree.heading("top2", text="次佳候選")
        self.tree.column("model", width=145, anchor=tk.W)
        self.tree.column("weight", width=65, anchor=tk.CENTER)
        self.tree.column("pred", width=75, anchor=tk.CENTER)
        self.tree.column("conf", width=85, anchor=tk.CENTER)
        self.tree.column("top2", width=155, anchor=tk.W)
        self.tree.pack(fill=tk.BOTH, expand=True)

        for name in self.models.keys():
            w_pct = f"{self.weights[name] * 100:.1f}%"
            self.tree.insert("", tk.END, iid=name, values=(name, w_pct, "—", "—", "—"))

    def _on_press(self, event: tk.Event) -> None:
        self.last_xy = (event.x, event.y)
        self._draw_point(event.x, event.y)

    def _on_drag(self, event: tk.Event) -> None:
        if self.last_xy is not None:
            x0, y0 = self.last_xy
            x1, y1 = event.x, event.y
            r = self.BRUSH_RADIUS
            self.canvas.create_line(x0, y0, x1, y1, fill="white", width=r * 2, capstyle=tk.ROUND, smooth=True)
            self.draw.line([x0, y0, x1, y1], fill=255, width=r * 2)
            self.draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=255)
        self.last_xy = (event.x, event.y)

    def _on_release(self, _event: tk.Event) -> None:
        self.last_xy = None
        self.predict_current()

    def _draw_point(self, x: int, y: int) -> None:
        r = self.BRUSH_RADIUS
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def clear_canvas(self) -> None:
        self.canvas.delete("all")
        self.pil_image = Image.new("L", (self.CANVAS_SIZE, self.CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.pil_image)
        self.current_16x16 = np.zeros((16, 16), dtype=np.float32)
        self._update_preview(self.current_16x16)
        self.consensus_var.set("—")
        for name in self.models.keys():
            w_pct = f"{self.weights[name] * 100:.1f}%"
            self.tree.item(name, values=(name, w_pct, "—", "—", "—"))
        self.status_var.set("畫布已清除。")

    def _update_preview(self, img_16: np.ndarray) -> None:
        vis = Image.fromarray((np.clip(img_16, 0, 1) * 255).astype(np.uint8), mode="L").resize(
            (96, 96), Image.Resampling.NEAREST
        )
        self._tk_preview = ImageTk.PhotoImage(vis)
        self.preview_label.configure(image=self._tk_preview)

    def load_image_file(self) -> None:
        fpath = filedialog.askopenfilename(
            title="選擇手寫數字圖片",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All Files", "*.*")],
        )
        if not fpath:
            return
        try:
            img_16 = preprocess_handwritten_image(fpath)
            self.current_16x16 = img_16
            # Display resized image on canvas too
            disp = Image.fromarray((img_16 * 255).astype(np.uint8), mode="L").resize(
                (self.CANVAS_SIZE, self.CANVAS_SIZE), Image.Resampling.BILINEAR
            )
            self.pil_image = disp
            self.draw = ImageDraw.Draw(self.pil_image)
            self._tk_canvas_img = ImageTk.PhotoImage(disp)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self._tk_canvas_img)
            self._run_models(img_16)
            self.status_var.set(f"已載入圖片：{Path(fpath).name}")
        except Exception as exc:
            messagebox.showerror("載入失敗", str(exc))

    def predict_current(self) -> None:
        img_16 = preprocess_handwritten_image(self.pil_image, invert_if_light_bg=False)
        if float(img_16.max()) < 0.05:
            self.status_var.set("畫布目前是空白的，請先畫上數字。")
            return
        self.current_16x16 = img_16
        self._run_models(img_16)

    def _run_models(self, img_16: np.ndarray) -> None:
        self._update_preview(img_16)
        X = img_16[None, :, :]  # (1, 16, 16)
        weighted_probs = np.zeros(10, dtype=np.float64)

        for name, model in self.models.items():
            probs = model.predict_proba(X)[0]
            w = self.weights[name]
            weighted_probs += w * probs

            order = np.argsort(probs)[::-1]
            pred = int(order[0])
            conf = float(probs[pred]) * 100.0
            alt = int(order[1])
            alt_conf = float(probs[alt]) * 100.0
            w_pct = f"{w * 100:.1f}%"
            self.tree.item(name, values=(name, w_pct, str(pred), f"{conf:.1f}%", f"{alt} ({alt_conf:.1f}%)"))

        if weighted_probs.sum() > 0:
            best_digit = int(np.argmax(weighted_probs))
            best_score = float(weighted_probs[best_digit]) * 100.0
            self.consensus_var.set(f"{best_digit}  (加權 {best_score:.1f}%)")

    def save_custom_sample(self) -> None:
        if float(self.current_16x16.max()) < 0.05:
            messagebox.showwarning("無法儲存", "請先在畫布上畫出數字再儲存。")
            return
        label = self.label_var.get()
        save_dir = CUSTOM_DIGITS_DIR / label
        save_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        out_path = save_dir / f"{label}_{ts}.png"
        self.pil_image.save(out_path)
        self.status_var.set(f"已儲存至：{out_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    models = load_all_models()
    if not models:
        print("[Error] No trained models found in saved_models/. Please run `python train_and_compare.py` first.")
        return
    root = tk.Tk()
    DigitRecognizerApp(root, models)
    root.mainloop()


if __name__ == "__main__":
    main()
