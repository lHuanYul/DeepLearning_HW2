# HW2：CNN 物件分類（水果辨識）

以 PyTorch 自訂 CNN 架構，對 Kaggle 水果資料集做 33 類物件分類。內含：

- 資料集自動下載與切分（避免資料洩漏）
- 訓練、評估與視覺化
- 損失函數、學習法則、網路架構三種比較實驗
- 圖形介面（GUI），可一鍵安裝套件、下載資料、訓練、檢視結果

---

## 快速開始

```bash
python main.py
```

執行後會開啟圖形介面，依序操作：

1. **套件安裝**：
   1. 在「PyTorch 版本」選擇 CPU 版或 GPU 版（有 NVIDIA 顯示卡時建議 GPU 版）。
   2. 按「一鍵安裝未安裝套件」。已經裝好 PyTorch 的話，按「切換為所選版本」可以在 CPU 版和 GPU 版之間切換。
2. **模型訓練**：
   1. 按「⬇ 下載資料集」，程式會自動下載資料並切分為 train / val / test。
   2. 選擇「運算裝置」（自動 / CPU / GPU），再按「▶ 開始訓練」。
3. **模型架構**：顯示網路架構圖，以及各層的輸出尺寸、卷積核、神經元個數與參數數。
4. **結果檢視**：瀏覽 `outputs/` 中的圖表與報告。

> 圖形介面使用 Python 內建的 tkinter，所以就算第三方套件都還沒安裝，介面也能開啟。

### 不使用 GUI（命令列）

```bash
pip install -r requirements.txt                 # CPU 版 PyTorch
python -m display.installer --torch gpu         # （選用）切換為 GPU 版；改回 CPU 版用 --torch cpu
python download/download.py     # 下載並整理資料集
python trainning/main.py        # 訓練、評估、比較實驗
```

---

## 作業要求對應

| 作業要求 | 實作位置 / 輸出 |
|---|---|
| 自訂 CNN 架構（卷積層、池化層、全連接層、卷積核尺寸與個數） | [trainning/config.py](trainning/config.py) 中的 `CONV_BLOCKS`、`DENSE_UNITS` 等參數 → [trainning/model.py](trainning/model.py) |
| 資料自動下載，不存放於雲端硬碟 | [download/download.py](download/download.py)（使用 kagglehub） |
| 至少 5 類、2000 筆，切分為訓練 70% / 驗證 20% / 測試 10% | 33 類、6,600 張（train 4,620 / val 1,320 / test 660）；下載後會自動檢查是否符合要求 |
| 訓練前隨機顯示 5x5 訓練圖片 | `outputs/samples.png` |
| 訓練前顯示網路模型架構（卷積核尺寸與個數、神經元個數、參數個數） | `outputs/model_summary.txt`、`outputs/model_architecture.png`、GUI「模型架構」分頁 |
| 訓練後顯示訓練集與驗證集的 accuracy / loss 圖 | `outputs/history.png` |
| 模型評估 | `outputs/test_report.txt`（precision / recall / F1）、`outputs/confusion_matrix.png` |
| 測試集預測結果 | `outputs/predictions.png` |
| 以表格比較不同損失函數 | `outputs/compare_loss.csv / .png` |
| 以表格比較不同學習法則 | `outputs/compare_optimizer.csv / .png` |
| 以表格比較可調參數個數 | `outputs/compare_arch.csv / .png`、`outputs/compare_arch_params.png` |

---

## 專案結構

```
HW2/
├─ main.py                 程式入口（開啟 GUI）
├─ requirements.txt        所需套件
├─ download/               資料集下載
│  ├─ address.py           所有要下載的資料集地址（Kaggle 網址）
│  ├─ config.py            存放路徑、切分比例、抽樣數量、Kaggle 憑證路徑
│  ├─ download.py          下載 → 分群切分 → 輸出 dataset/
│  ├─ .kaggle/kaggle.json  （選用）Kaggle 憑證，不納入版本控制
│  └─ dataset/             所有下載的資料（自動產生）
│     ├─ raw/              Kaggle 原始下載檔
│     └─ train/ val/ test/ 整理後的訓練資料
├─ trainning/              模型與訓練
│  ├─ config.py            所有模型與訓練超參數
│  ├─ main.py              訓練主流程
│  ├─ model.py             依 config 建立 CNN、模型摘要
│  ├─ dataset.py           前處理、資料增強、DataLoader
│  ├─ engine.py            損失函數、優化器、學習率排程、訓練與評估迴圈
│  ├─ compare.py           損失函數 / 優化器 / 架構比較實驗
│  ├─ arch_diagram.py      網路架構圖（只依 config 計算，不需 torch）
│  └─ visualize.py         所有圖表
├─ display/                圖形介面
│  ├─ app.py               主視窗（套件 / 訓練 / 架構 / 結果四個分頁）
│  ├─ installer.py         檢查與安裝 requirements 中的套件
│  └─ runner.py            背景執行子程序並即時回傳輸出
└─ outputs/                訓練輸出（自動產生）
```

---

## 資料集

- **來源**：[Kaggle - sshikamaru/fruit-recognition](https://www.kaggle.com/datasets/sshikamaru/fruit-recognition)，100x100 的水果影像，共 33 類。
- 原始資料中 `test/test` 的 5,641 張圖片沒有標註類別，所以會略過。
- **Kaggle 憑證**：這是公開資料集，不需要憑證也能下載。若要使用帳號下載，到 [Kaggle API 設定頁](https://www.kaggle.com/settings/api) 建立 Token，再把下載的 `kaggle.json` 放到 `download/.kaggle/kaggle.json`。

### 避免資料洩漏的切分方式

這個資料集是拍攝旋轉中的水果，連續影格幾乎完全相同。如果逐張隨機切分，同一顆水果的相鄰影格會同時出現在訓練集與測試集，造成測試準確率被高估。舊版程式曾因此得到 100% 的測試準確率。

因此 [download/download.py](download/download.py) 預設採用**分群切分**（`SPLIT_METHOD = "group"`）：

1. 將每張圖縮成 24x24，計算兩兩之間的 RMS 像素差。
2. 差距小於 `DEDUP_THRESHOLD`（0.04）的圖片連成同一群，代表同一段連續影格。
3. 以「群」為單位分配到 train / val / test，所以相似的圖片不會分散在不同集合。
4. 若某類別的群數太少，無法分出三個集合，程式會自動逐步降低門檻再試。

每次整理後會輸出洩漏檢查結果，並寫入 `download/dataset/dataset_info.json`。檢查方式是計算測試圖與最相似訓練圖的距離：

| 切分方式 | 測試圖與最相似訓練圖的 RMS 距離中位數 |
|---|---|
| 逐張隨機（舊） | 0.028（全量資料時為 0.012，幾乎就是同一張圖） |
| 分群切分（現行） | **0.083**（最低的類別也有 0.049） |

---

## 主要設定

### 模型與訓練：[trainning/config.py](trainning/config.py)

| 參數 | 說明 | 目前值 |
|---|---|---|
| `IMAGE_SIZE` | 輸入影像尺寸 | 64 |
| `CONV_BLOCKS` | 卷積區塊：每個區塊包含卷積核個數、尺寸、層數、池化方式、Dropout | 16 → 32x2 → 48x2 → 64x2，3x3 |
| `FLATTEN_MODE` | `gap`（Global Average Pooling）或 `flatten` | gap |
| `DENSE_UNITS` | 全連接層的神經元個數 | [256, 128] |
| `EPOCHS` / `BATCH_SIZE` / `LEARNING_RATE` | 訓練設定 | 60 / 32 / 1e-3 |
| `LOSS_FN` / `OPTIMIZER` | 主訓練使用的損失函數與優化器 | cross_entropy / adam |
| `LR_SCHEDULER` | 學習率排程：none / step / cosine / plateau | plateau |
| `EARLY_STOPPING_PATIENCE` | 驗證 loss 連續幾個 epoch 沒有改善就停止訓練 | 8 |
| `LOSS_OPTIONS` | 損失函數比較清單 | cross_entropy, label_smoothing, focal, multi_margin |
| `OPTIMIZER_OPTIONS` | 學習法則比較清單 | sgd, adam, rmsprop, adamw, adagrad |
| `ARCH_OPTIONS` | 架構比較清單（參數量約 9 千到 127 萬） | baseline, tiny, kernel5x5, wide, flatten+fc512 |
| `COMPARE_EPOCHS` | 比較實驗中每組設定訓練的 epoch 數 | 15 |

修改 `config.py` 後，在 GUI「模型架構」分頁按「⟳ 重新載入」，即可看到新的架構圖與參數數。

### 資料：[download/config.py](download/config.py)、[download/address.py](download/address.py)

| 參數 | 說明 | 目前值 |
|---|---|---|
| `DATASETS`（address.py） | 所有資料集的下載地址 | fruit、dog-cat |
| `ACTIVE`（address.py） | 要下載的資料集 | fruit |
| `SPLIT_RATIO` | 訓練 / 驗證 / 測試的比例 | (0.7, 0.2, 0.1) |
| `SPLIT_METHOD` | `group`（分群切分，避免洩漏）或 `random` | group |
| `MAX_PER_CLASS` | 每類最多取幾張，用來縮短訓練時間 | 200 |
| `MAX_CLASSES` | 只取圖片數最多的前 N 類 | None（全部） |

修改資料設定後，需要重新執行下載程式（GUI 按「下載資料集」）。已經下載過的原始檔不會重新下載，只會重新整理。

---

## 訓練時間參考

以下是在無 GPU 的環境（純 CPU）下，使用 6,600 張圖片、64x64 輸入時，每個 epoch 的訓練時間：

| 架構 | 可調參數 | 每 epoch 時間 |
|---|---|---|
| tiny | 9,393 | 約 5 秒 |
| baseline（目前設定） | 167,729 | 約 7 秒 |
| kernel5x5 | 369,201 | 約 8 秒 |
| flatten+fc512 | 778,545 | 約 7 秒 |
| wide | 1,266,881 | 約 13 秒 |

如果想縮短時間，可以：

- 調低 `EPOCHS` 或 `COMPARE_EPOCHS`。
- 調低 `MAX_PER_CLASS`。
- 在 GUI 取消勾選「執行比較實驗」。
- 有 NVIDIA 顯示卡時改用 GPU 版 PyTorch（見下方）。

### CPU 版與 GPU 版 PyTorch

| | CPU 版 | GPU 版（CUDA 13.2） |
|---|---|---|
| 安裝來源 | `download.pytorch.org/whl/cpu` | `download.pytorch.org/whl/cu132` |
| 下載大小 | 約 200 MB | 約 3 GB |
| 需求 | 無 | NVIDIA 顯示卡，且驅動支援 CUDA 13.2 以上（`nvidia-smi` 右上角的 CUDA Version） |

- **切換方式**：GUI「套件安裝」分頁會顯示目前安裝的版本與偵測到的顯示卡，選擇後按「切換為所選版本」即可。
- **CUDA 版本**：要改用其他 CUDA 版本，修改 [display/installer.py](display/installer.py) 的 `TORCH_BUILDS`。
- **指定 GPU 但無法使用時**：例如裝的是 CPU 版，訓練會自動改用 CPU，並在輸出中說明原因。
- **GPU 版還不夠快時**：資料讀取和資料增強仍在 CPU 上執行，可把 `NUM_WORKERS` 調為 4，讓讀圖速度跟上。

---

## 輸出檔案（`outputs/`）

| 檔案 | 內容 |
|---|---|
| `samples.png` | 隨機 5x5 訓練圖片（已套用資料增強） |
| `model_summary.txt` / `model_architecture.png` | 模型架構（文字摘要 / 架構圖） |
| `history.png` | 訓練集與驗證集的 accuracy / loss 曲線 |
| `test_report.txt` / `confusion_matrix.png` | 測試集評估報告 / 混淆矩陣 |
| `predictions.png` | 測試集預測結果（綠色為預測正確，紅色為預測錯誤） |
| `best_model.pt` | 驗證 loss 最低時的模型權重 |
| `compare_loss.*` | 損失函數比較（表格與曲線） |
| `compare_optimizer.*` | 學習法則比較（表格與曲線） |
| `compare_arch.*` / `compare_arch_params.png` | 架構與可調參數個數比較（表格、曲線、參數量對準確率與時間的散佈圖） |

---

## 解讀結果時的注意事項

- **Train Acc 低於 Val Acc 是正常現象**：訓練時有資料增強和 Dropout，驗證時沒有。
- **比較表中的 Val Loss 不能跨損失函數比較**：不同損失函數的數值尺度不同。比較損失函數時請看 Val Acc 和 Test Acc。
- **`nll` 與 `cross_entropy` 在數學上相同**：所以預設的比較清單以 `focal` 取代 `nll`。
- **RMSprop 在目前設定下表現較差**：原因是學習率 1e-3 搭配 momentum 0.9 過於激進。報告中應寫成「此超參數設定下的結果」。

---

## 繳交注意事項

壓縮作業檔案時，**不要包含**以下內容（已列在 `.gitignore`）：

- `download/.kaggle/`：個人 Kaggle 憑證。
- `download/dataset/`：資料集，程式執行時會自動下載。
- `__pycache__/`

## 開發環境

- Windows 11、Python 3.13
- torch 2.15.0（CPU）、torchvision 0.29.2、numpy 2.5.3、matplotlib 3.11.2、pillow 12.3.0、kagglehub 1.0.2
