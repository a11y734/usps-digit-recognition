# Assignment 2: Handwritten Digit Recognition Application (USPS Dataset)

本專案針對 **USPS（US Postal Service）手寫數字資料集**（16×16 灰階影像，7,291 筆訓練資料、2,007 筆測試資料）完整實作並比較以下 8 種分類方法，並提供**互動式手寫畫布 GUI** 與**個人手寫數字批次評估工具**：

1. **Mean（最近質心法）**
2. **SVD（各類別奇異值分解子空間投影法）**
3. **HOSVD（三階張量高階奇異值分解 / Tucker 子空間法）**
4. **k-NN（距離加權最近鄰，k=3）**
5. **RBF-SVM（徑向基核函數支援向量機）**
6. **MLP（多層感知器，PyTorch + 資料增強）**
7. **CNN（2D 卷積神經網路，PyTorch + 資料增強）**
8. **Mini-ResNet（殘差卷積網路，PyTorch + 資料增強）**

---

## 專案結構

```text
usps-digit-recognition/
├── data/
│   ├── usps/                  # USPS 資料集（可放入 Kaggle usps.h5，或自動下載快取為 usps_cache.npz）
│   └── custom_digits/         # 收集您自己或他人的手寫數字圖片（子資料夾 0/..9/ 或檔名 3_xxx.png）
├── saved_models/              # 訓練完成之模型權重 (.pkl / .pt)
├── outputs/                   # 實驗數據 JSON 與分析圖表 (.png)
├── src/
│   ├── data_loader.py         # USPS 載入（支援 usps.h5 / OpenML 自動下載）與手寫圖片 16x16 前處理管線
│   ├── models_linear.py       # Mean, SVD, HOSVD, k-NN, RBF-SVM 實作
│   ├── models_nn.py           # PyTorch MLP, CNN, Mini-ResNet 實作
│   └── utils.py               # 評估指標與視覺化繪圖工具
├── train_and_compare.py       # 主實驗腳本：訓練、rank 掃描、評估與繪圖
├── draw_and_predict.py        # 互動式手寫畫布 GUI（即時 8 模型比較 + 存檔收集個人手寫資料集）
├── evaluate_custom.py         # 批次評估 data/custom_digits/ 中所有個人手寫數字之準確率
└── requirements.txt
```

---

## 快速開始

### 1. 安裝相依套件（若尚未安裝）
```powershell
pip install -r requirements.txt
```

### 2. 訓練與比較所有模型
```powershell
python train_and_compare.py --epochs 20
```
> 若您已從 Kaggle 下載 `usps.h5`，請直接放入 `data/usps/usps.h5`，或透過 `--h5 path/to/usps.h5` 指定路徑；否則程式會自動從 OpenML 下載標準 USPS 資料集並快取。

### 3. 開啟互動式手寫畫布（即時辨識 + 收集個人手寫數字）
```powershell
python draw_and_predict.py
```
- 用滑鼠在黑色畫布手寫數字，或點擊「**匯入圖片...**」載入自己用手機拍的手寫數字照片。
- 右側會即時顯示 USPS 16×16 前處理預覽，以及 8 個模型各自的預測結果與信心分數。
- 選擇下方「真實數字標籤 (0–9)」並點擊「**儲存此手寫樣本**」，即可自動存至 `data/custom_digits/<label>/`。

### 4. 批次評估您收集的個人手寫數字準確率
收集完自己與他人的手寫數字後，執行：
```powershell
python evaluate_custom.py
```
程式會輸出所有模型在您個人手寫資料集上的準確率比較表，並將視覺化預測對照圖存至 `outputs/custom_digits_predictions.png`。

---

## USPS 測試集基準實驗結果（2,007 筆測試影像）

| 模型 (Model) | 類別 | 測試準確率 (Accuracy) | Macro-F1 | 訓練時間 (s) | 推論時間 (s) | 參數量 | 設定 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mean** | Linear / Subspace | 81.61% | 80.70% | 0.022 | 0.032 | 2,560 | Euclidean centroid (10×256) |
| **SVD** | Linear / Subspace | 94.22% | 93.79% | 0.575 | 0.008 | 40,960 | rank k=16 |
| **HOSVD** | Tensor / Subspace | **94.32%** | **93.95%** | 0.633 | 1.084 | **12,800** | r1=8, r2=8, r3=16 |
| **k-NN (k=3)** | Classical ML | 94.97% | 94.58% | 0.010 | 2.477 | — | k=3, distance-weighted |
| **RBF-SVM** | Classical ML | 95.52% | 95.16% | 5.575 | 0.646 | — | RBF kernel, C=10 |
| **MLP (Neural Net)** | Neural Network | 96.21% | 95.97% | 8.945 | 0.002 | 100,746 | 256-256-128-10 + Aug (20 ep) |
| **CNN (ConvNet)** | Neural Network | 97.81% | 97.71% | 44.056 | 0.182 | 198,122 | 4×Conv2d + BN + Aug (20 ep) |
| **Mini-ResNet** | Neural Network | **98.06%** | **98.01%** | 81.276 | 0.260 | 222,570 | 3×ResBlock + GAP + Aug (20 ep) |
