# HW2：CNN 物件分類（水果辨識）

以 PyTorch 自訂 CNN 架構，對 Kaggle 水果資料集做 33 類物件分類，也可以切換成第二種資料集（花卉 5 類）。內含：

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
   1. 在下拉選單選擇資料集（fruit、flowers 或 vegetable），按「⬇ 下載資料集」，程式會自動下載資料並切分為 train / val / test。
   2. 選擇「運算裝置」（自動 / CPU / GPU），再按「▶ 開始訓練」。
3. **模型架構**：顯示網路架構圖，以及各層的輸出尺寸、卷積核、神經元個數與參數數。
4. **結果檢視**：瀏覽 `outputs/` 中的圖表與報告。檔名開頭的編號對應作業要求的項目，所以清單會依作業順序排列。

> 圖形介面使用 Python 內建的 tkinter，所以就算第三方套件都還沒安裝，介面也能開啟。

### 不使用 GUI（命令列）

```bash
pip install -r requirements.txt                 # CPU 版 PyTorch
python -m display.installer --torch gpu         # （選用）切換為 GPU 版；改回 CPU 版用 --torch cpu
python download/download.py     # 下載並整理資料集（預設 fruit；加 --dataset flowers 改用花卉、--dataset vegetable 改用蔬菜）
python trainning/main.py        # 訓練、評估、比較實驗
```

---

## 作業要求對應

輸出檔都在 `outputs/`，檔名開頭的編號對應作業要求的項目，例如 `2-1` 為第 (2) 點的第 1 項。

| 作業要求 | 實作位置 / 輸出 |
|---|---|
| 自訂 CNN 架構（卷積層、池化層、全連接層、卷積核尺寸與個數） | [trainning/config.py](trainning/config.py) 中的 `CONV_BLOCKS`、`DENSE_UNITS` 等參數 → [trainning/model.py](trainning/model.py) |
| 資料自動下載，不存放於雲端硬碟 | [download/download.py](download/download.py)（使用 kagglehub） |
| 至少 5 類、2000 筆，切分為訓練 70% / 驗證 20% / 測試 10% | fruit：33 類、13,191 張（train 9,234 / val 2,638 / test 1,319）<br>flowers：5 類、2,000 張（train 1,400 / val 400 / test 200）<br>vegetable：15 類、6,000 張（train 4,200 / val 1,200 / test 600）<br>下載後會自動檢查是否符合要求 |
| (2) 訓練前隨機顯示 5x5 訓練圖片 | `2-1_訓練圖片5x5.png` |
| (2) 訓練前顯示網路模型架構（卷積核尺寸與個數、神經元個數、參數個數） | `2-2_網路模型架構.txt`、`2-2_網路模型架構圖.png`、GUI「模型架構」分頁 |
| (2) 訓練後顯示訓練集與驗證集的 accuracy / loss 圖 | `2-3_訓練集與驗證集accuracy_loss圖.png` |
| (2) 模型評估 | `2-4_模型評估報告.txt`（precision / recall / F1）、`2-4_模型評估混淆矩陣.png` |
| (2) 測試集預測結果 | `2-5_測試集預測結果.png` |
| (3) 以表格比較不同損失函數 | `3-1_不同損失函數比較表.csv / .png` |
| (3) 以表格比較不同學習法則 | `3-2_不同學習法則比較表.csv / .png` |
| (3) 以表格比較可調參數個數 | `3-3_可調參數個數比較表.csv / .png`、`3-3_可調參數個數與準確率及訓練時間.png` |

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
│  ├─ dataset.py           前處理、資料增強、批次載入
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

所有資料集的下載地址都在 [download/address.py](download/address.py)。GUI 下拉選單或命令列的 `--dataset` 可以選擇要用哪一個，預設使用 `ACTIVE` 指定的 fruit。

| 名稱 | 來源 | 類別 | 使用張數 | 影像 |
|---|---|---|---|---|
| `fruit`（預設） | [Kaggle - sshikamaru/fruit-recognition](https://www.kaggle.com/datasets/sshikamaru/fruit-recognition) | 33 類水果 | 每類取 400 張，約 13,200 張 | 100x100，白底、旋轉中水果的連續影格 |
| `flowers` | [Kaggle - alxmamaev/flowers-recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) | 5 類花卉：daisy、dandelion、rose、sunflower、tulip | 每類取 400 張，共 2,000 張 | 約 320x240 的一般照片，背景複雜 |
| `vegetable` | [Kaggle - misrakahmed/vegetable-image-dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset) | 15 類蔬菜：Bean、Bitter_Gourd、Bottle_Gourd、Brinjal、Broccoli、Cabbage、Capsicum、Carrot、Cauliflower、Cucumber、Papaya、Potato、Pumpkin、Radish、Tomato | 每類取 400 張，共 6,000 張 | 224x224 照片 |

- **fruit**：原始資料中 `test/test` 的 5,641 張圖片沒有標註類別，所以會略過。
- **三個資料集使用相同設定**：每類 400 張（訓練 280 / 驗證 80 / 測試 40）、同樣的分群切分、輸入尺寸、模型與超參數，差別只在資料本身，因此結果可以互相比較。`python trainning/run_datasets.py` 會依序跑完三個資料集並產生跨資料集比較表（見〈三個資料集的比較〉）。
- **flowers**：每類只有 733～1,052 張，取 400 張後共 2,000 張，剛好達到作業下限。這是真實拍攝的照片，背景、角度、光線差異大，比 fruit 難分類，較能看出不同模型設定之間的差距。
- **vegetable**：每類 1,400 張，共 21,000 張（下載約 560 MB）。原始資料已分好 train / validation / test，程式會合併後依 70/20/10 重新切分，每類取 400 張。
- **切換資料集**：重新下載會覆蓋 `download/dataset/train|val|test`，之後需要重新訓練。模型的輸出層會依類別數自動調整，不需要修改 `config.py`。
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

## CNN 流程說明

[trainning/main.py](trainning/main.py) 依下列順序執行：

```
載入資料 → 顯示 5x5 訓練圖片 → 建立模型並顯示架構 → 訓練（含驗證）
        → accuracy / loss 曲線 → 測試集評估 → 預測結果 → 比較實驗（選用）
```

### 1. 資料前處理（[trainning/dataset.py](trainning/dataset.py)）

以 `torchvision.datasets.ImageFolder` 讀取 `download/dataset/{train,val,test}/<類別>/`，每張圖依序經過：

| 步驟 | 訓練集 | 驗證 / 測試集 |
|---|---|---|
| 縮放 | 100x100 → 64x64（`IMAGE_SIZE`） | 同左 |
| 資料增強 | 隨機水平翻轉、隨機旋轉 ±15°、亮度 / 對比 / 飽和度變化 ±20% | 不做 |
| 轉為張量 | 像素值 0~255 → 0~1，形狀 (3, 64, 64) | 同左 |
| 正規化 | `(x - mean) / std`，使用 ImageNet 的平均值與標準差 | 同左 |

之後每批取 32 張（`BATCH_SIZE`），訓練集每個 epoch 會重新打亂順序。

為了縮短訓練時間，所有圖片只在開始時讀取、縮放一次，以 uint8 張量存在記憶體（有 GPU 時直接放在 GPU 上），之後每個 epoch 不必重新解碼 JPEG；資料增強也改為整批一起做，效果與 torchvision 的 `RandomHorizontalFlip`、`RandomRotation`、`ColorJitter` 相同。

### 2. 網路架構（[trainning/model.py](trainning/model.py)）

模型由 `config.py` 動態建立，分為三段：

1. **特徵擷取（卷積區塊）**：每個區塊為 `[Conv → BatchNorm → ReLU] × num_convs → MaxPool → Dropout2d`。
   - 卷積使用 `same` 補零，尺寸不變；每次 2x2 最大池化讓長寬減半。
   - 卷積核個數逐層增加（16 → 32 → 48 → 64），讓淺層學邊緣、顏色等簡單特徵，深層學形狀、紋理等組合特徵。
2. **轉換層**：Global Average Pooling 把每個通道的 4x4 特徵圖取平均，得到長度 64 的向量。相較直接攤平（64×4×4 = 1,024），全連接層參數少很多，也較不易過擬合。
3. **分類器（全連接層）**：`Linear(256) → ReLU → Dropout → Linear(128) → ReLU → Dropout → Linear(33)`，輸出 33 類的 logits。

目前設定下，各階段的輸出尺寸與參數數：

| 階段 | 內容 | 輸出尺寸 (C, H, W) | 參數數 |
|---|---|---|---|
| 輸入 | RGB 影像 | (3, 64, 64) | 0 |
| Block 1 | Conv 3x3×16 → MaxPool | (16, 32, 32) | 464 |
| Block 2 | Conv 3x3×32 ×2 → MaxPool → Dropout 0.1 | (32, 16, 16) | 13,952 |
| Block 3 | Conv 3x3×48 ×2 → MaxPool → Dropout 0.2 | (48, 8, 8) | 34,752 |
| Block 4 | Conv 3x3×64 ×2 → MaxPool → Dropout 0.3 | (64, 4, 4) | 64,768 |
| GAP | 全域平均池化 + 攤平 | (64,) | 0 |
| FC 1 | 256 個神經元 + Dropout 0.3 | (256,) | 16,640 |
| FC 2 | 128 個神經元 + Dropout 0.3 | (128,) | 32,896 |
| 輸出 | 33 個神經元（logits） | (33,) | 4,257 |
| **合計** | | | **167,729** |

> 卷積層後接 BatchNorm，所以卷積本身不使用 bias。逐層的完整明細見 `outputs/2-2_網路模型架構.txt`。

#### 各層功用與原理

一張圖片在網路中依序經過下列各層：

```
輸入 (3,64,64)
 → 卷積層 → 批次正規化 → ReLU        ┐
 → （卷積層 → 批次正規化 → ReLU）     │ 卷積區塊 ×4
 → 最大池化 → Dropout2d              ┘  (16,32,32) → (32,16,16) → (48,8,8) → (64,4,4)
 → 全域平均池化 (64,)
 → 全連接層 → ReLU → Dropout ×2       (256,) → (128,)
 → 輸出層 (33,) → Softmax → 各類機率
```

**① 輸入層**

- **功用**：把圖片轉成網路能計算的數值。
- **原理**：彩色圖片有 R、G、B 三個通道，每個通道是 64x64 的像素矩陣，所以輸入是形狀 (3, 64, 64) 的張量。像素值先除以 255 縮到 0~1，再減平均值、除以標準差，讓各通道的數值分布接近平均 0、標準差 1，訓練較穩定。

**② 卷積層（Conv2d）**

- **功用**：擷取影像的局部特徵。淺層學到邊緣、顏色、斑點，深層把這些組合成果皮紋理、外形輪廓等較抽象的特徵。
- **原理**：
  - 卷積核是一個小的權重矩陣（本模型為 3x3）。它在輸入上由左到右、由上到下滑動，每到一個位置就把覆蓋到的像素和權重逐一相乘再加總，得到輸出特徵圖上的一個值。
  - 輸入有多個通道時，一個卷積核的深度等於輸入通道數（例如第一層為 3x3x3），會同時看所有通道。
  - 每個卷積核產生一張特徵圖，所以**卷積核個數 = 輸出通道數**。例如第一層有 16 個卷積核，輸出 16 張特徵圖。
  - 同一個卷積核在整張圖共用權重（權重共享），所以參數量和圖片大小無關，而且不論特徵出現在圖片哪個位置都能偵測到。
- **輸出尺寸**：`輸出邊長 = (輸入邊長 − 卷積核尺寸 + 2 × 補零) / 步長 + 1`。本模型使用 3x3、補零 1、步長 1，所以 `(64 − 3 + 2) / 1 + 1 = 64`，尺寸不變。
- **參數數**：`卷積核高 × 卷積核寬 × 輸入通道數 × 卷積核個數`（加 bias 時再加卷積核個數）。例如第一層：`3 × 3 × 3 × 16 = 432`。

**③ 批次正規化層（BatchNorm2d）**

- **功用**：穩定訓練、加快收斂，也有輕微的正則化效果。
- **原理**：對每個通道，用這個 batch 的平均值 μ 與變異數 σ² 把數值正規化為 `(x − μ) / √(σ² + ε)`，再乘上可學習的縮放 γ、加上平移 β。每個通道有 γ、β 兩個參數，所以 16 個通道有 32 個參數。訓練時用當下 batch 的統計值，評估時改用訓練期間累積的平均統計值。

**④ 激活函數（ReLU）**

- **功用**：加入非線性。如果沒有激活函數，再多層的線性運算疊起來仍等於一個線性函數，無法學出複雜的分類邊界。
- **原理**：`ReLU(x) = max(0, x)`，負值變 0、正值不變。計算簡單，而且正值區的梯度固定為 1，不像 sigmoid 容易發生梯度消失。

**⑤ 池化層（MaxPool2d）**

- **功用**：縮小特徵圖，減少後續計算量；同時讓特徵對小幅位移較不敏感。
- **原理**：把特徵圖切成 2x2 不重疊的小格，每格只保留最大值。長寬各減半（例如 64x64 → 32x32），通道數不變，沒有可學習的參數。保留最大值代表只留下「這個區域最強烈的特徵反應」。

**⑥ Dropout2d / Dropout**

- **功用**：防止過擬合。
- **原理**：訓練時以機率 p 隨機把部分輸出設為 0（Dropout2d 是整張特徵圖一起丟棄），其餘輸出放大 `1 / (1 − p)` 維持期望值。網路因此無法依賴特定幾個神經元，必須學出較穩健的特徵。評估時不丟棄。本模型的丟棄率由淺到深逐漸增加（0 → 0.1 → 0.2 → 0.3），因為越深層越容易記住訓練資料的細節。

> 經過 4 個卷積區塊後，特徵圖由 (3, 64, 64) 變成 (64, 4, 4)：空間尺寸越來越小，通道數越來越多，代表資訊從「像素在哪裡」逐漸轉成「有哪些特徵」。

**⑦ 全域平均池化層（Global Average Pooling）**

- **功用**：把立體的特徵圖轉成一維向量，交給全連接層分類。
- **原理**：對每個通道的 4x4 特徵圖取平均，得到一個數值，64 個通道就得到長度 64 的向量。每個數值代表「整張圖中某種特徵的整體強度」。相較直接攤平（64 × 4 × 4 = 1,024 維），後面的全連接層參數少很多，較不易過擬合。

**⑧ 全連接層（Linear）**

- **功用**：綜合所有特徵，判斷屬於哪一類。例如「紅色＋圓形＋表面光滑」可能對應蘋果。
- **原理**：每個神經元和上一層的所有輸入相連，計算 `y = Wx + b`，再經過 ReLU 與 Dropout。本模型有兩層隱藏層（256、128 個神經元），逐步把 64 維特徵壓縮成更適合分類的表示。
- **參數數**：`輸入數 × 神經元數 + 神經元數`。例如第一層：`64 × 256 + 256 = 16,640`。

**⑨ 輸出層與 Softmax**

- **功用**：產生每個類別的分數與機率。
- **原理**：最後一個全連接層有 33 個神經元，對應 33 類，輸出的原始分數稱為 logits。Softmax `p_i = e^{z_i} / Σ_j e^{z_j}` 把 logits 轉成總和為 1 的機率，機率最高的類別就是預測結果。

**⑩ 損失函數與反向傳播（只在訓練時）**

- **損失函數**：CrossEntropy `L = −log(p_正確類別)`，衡量預測和正確答案的差距。正確類別的機率越接近 1，loss 越接近 0。PyTorch 的 `CrossEntropyLoss` 內含 Softmax，所以模型直接輸出 logits。
- **反向傳播**：由輸出層往輸入層，以連鎖律計算 loss 對每個權重的梯度 `∂L/∂w`。
- **權重更新**：優化器依梯度調整權重。最基本的梯度下降為 `w ← w − η · ∂L/∂w`（η 為學習率）；本模型使用的 Adam 會依各參數過去梯度的平均與變異，自動調整每個參數的更新幅度。
- 重複「前向傳播 → 計算 loss → 反向傳播 → 更新權重」，卷積核和全連接層的權重就會逐漸學到能分辨水果的特徵。

### 3. 訓練（[trainning/engine.py](trainning/engine.py) 的 `fit`）

每個 epoch 執行：

1. **訓練**：對每個 batch 做前向傳播得到 logits → 以損失函數（預設 CrossEntropy，內含 softmax）計算 loss → `loss.backward()` 反向傳播求梯度 → 優化器（預設 Adam，lr = 1e-3，weight decay = 1e-4）更新權重。
2. **驗證**：切換為評估模式（關閉 Dropout、BatchNorm 改用累積的統計值），計算驗證集的 loss 與 accuracy，不更新權重。
3. **學習率排程**：`ReduceLROnPlateau`，驗證 loss 連續 3 個 epoch 沒有改善時，學習率乘以 0.5。
4. **保存最佳權重**：驗證 loss 創新低時記下目前權重。
5. **Early stopping**：驗證 loss 連續 8 個 epoch 沒有改善就停止。

訓練結束後載回驗證 loss 最低的權重，存成 `outputs/最佳模型權重.pt`，並畫出 accuracy / loss 曲線。

### 4. 評估與預測

- 以測試集計算 loss 與 accuracy。
- 對 logits 取 softmax 得到各類機率，機率最高者為預測類別。
- 由預測結果建立混淆矩陣，計算每類的 precision、recall、F1，輸出 `2-4_模型評估報告.txt` 與 `2-4_模型評估混淆矩陣.png`。
- 隨機挑選 5x5 張測試圖，標示真實類別、預測類別與信心度，輸出 `2-5_測試集預測結果.png`。
- **錯誤分析**：評估報告最後列出最常混淆的類別組合（例如「A → B：5 張」）；預測錯誤的測試圖依信心度由高到低排列，輸出 `2-5_測試集錯誤樣本.png`，排在前面的是模型「很有把握卻答錯」的圖，最能看出模型的弱點。
- **特徵圖**：一張測試圖在第一層與最後一層卷積的輸出，輸出 `延伸1_卷積層特徵圖.png`。淺層保留邊緣與顏色，深層尺寸小、較抽象。

### 5. 比較實驗（[trainning/compare.py](trainning/compare.py)）

每組設定都從頭建立新模型，訓練 `COMPARE_EPOCHS`（15）個 epoch，一次只改變一個因素：

- **損失函數**：固定優化器為 Adam，比較 `LOSS_OPTIONS`。
- **學習法則**：固定損失函數為 CrossEntropy，比較 `OPTIMIZER_OPTIONS`。
- **網路架構**：暫時覆寫 `config` 中的架構參數，比較 `ARCH_OPTIONS` 的參數量、訓練時間與準確率。

結果整理成 CSV 表格與曲線圖，輸出於 `outputs/3-*`。表格除了準確率與時間，還列出：

- **最佳 epoch**：驗證 loss 最低的那一輪（表中的 Train / Val Acc 取自這一輪）。
- **達 80% 的 epoch（收斂速度）**：驗證準確率第一次達到 `CONVERGE_ACC` 的 epoch，越小收斂越快；15 個 epoch 內都沒達到則標示「未達」。驗證準確率曲線上的灰色虛線就是這個門檻。

最後是**多種子重複實驗**：`MULTISEED_ARCHS` 中的每個架構以 `MULTISEED_SEEDS` 的種子各重訓一次，輸出 `延伸2_多種子重複實驗表`。兩個架構的平均差距若小於標準差，就不能說哪一個比較好，只是隨機波動。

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
| `CONVERGE_ACC` | 收斂速度欄位：驗證準確率第一次達到此值的 epoch；曲線圖也會畫這條參考線 | 0.8 |
| `RUN_MULTISEED` / `MULTISEED_ARCHS` / `MULTISEED_SEEDS` | 多種子重複實驗：開關 / 要重複的架構 / 種子 | True / baseline、wide / 1、2、3 |
| `ERROR_SAMPLES` / `TOP_CONFUSIONS` | 錯誤樣本圖最多顯示幾張 / 報告列出前幾組混淆 | 20 / 5 |

修改 `config.py` 後，在 GUI「模型架構」分頁按「⟳ 重新載入」，即可看到新的架構圖與參數數。

### 資料：[download/config.py](download/config.py)、[download/address.py](download/address.py)

| 參數 | 說明 | 目前值 |
|---|---|---|
| `DATASETS`（address.py） | 所有資料集的下載地址；每筆可用 `max_per_class` 覆寫每類張數上限 | fruit、flowers、vegetable |
| `ACTIVE`（address.py） | 預設下載的資料集（GUI 下拉選單的預設值） | fruit |
| `SPLIT_RATIO` | 訓練 / 驗證 / 測試的比例 | (0.7, 0.2, 0.1) |
| `SPLIT_METHOD` | `group`（分群切分，避免洩漏）或 `random` | group |
| `MAX_PER_CLASS` | 每類最多取幾張；三個資料集統一使用，結果才能互相比較 | 400 |
| `MAX_CLASSES` | 只取圖片數最多的前 N 類 | None（全部） |

修改資料設定後，需要重新執行下載程式（GUI 按「下載資料集」）。已經下載過的原始檔不會重新下載，只會重新整理。

---

## 訓練時間參考

以下是在 RTX 5070 Ti（GPU 版 PyTorch）上、64x64 輸入、勾選比較實驗時的實測時間（主訓練 + 14 組比較實驗 + 6 次多種子實驗）：

| 資料集 | 張數 | 主訓練 | 全部流程 |
|---|---|---|---|
| fruit | 13,191 | 43.9 秒（38 epochs，提早停止） | 6.7 分鐘 |
| flowers | 2,000 | 9.8 秒（50 epochs） | 1.2 分鐘 |
| vegetable | 6,000 | 27.1 秒（50 epochs） | 3.3 分鐘 |

圖片在開始時一次讀進 GPU 記憶體、資料增強整批在 GPU 上做，每個 epoch 不必重新解碼 JPEG；與舊版逐張讀圖相比，每個 epoch 快約 7 倍。沒有 GPU 時仍可執行，但會慢很多。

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

---

## 輸出檔案（`outputs/`）

| 檔案 | 內容 |
|---|---|
| `2-1_訓練圖片5x5.png` | 隨機 5x5 訓練圖片（已套用資料增強） |
| `2-2_網路模型架構.txt` / `2-2_網路模型架構圖.png` | 模型架構（文字摘要 / 架構圖） |
| `2-3_訓練集與驗證集accuracy_loss圖.png` | 訓練集與驗證集的 accuracy / loss 曲線 |
| `2-4_模型評估報告.txt` / `2-4_模型評估混淆矩陣.png` | 測試集評估報告 / 混淆矩陣 |
| `2-5_測試集預測結果.png` | 測試集預測結果（綠色為預測正確，紅色為預測錯誤） |
| `3-1_不同損失函數比較表.csv / .png`、`3-1_不同損失函數驗證準確率曲線.png` | 損失函數比較（表格與曲線） |
| `3-2_不同學習法則比較表.csv / .png`、`3-2_不同學習法則驗證準確率曲線.png`、`3-2_不同學習法則訓練損失曲線.png` | 學習法則比較（表格與曲線） |
| `3-3_可調參數個數比較表.csv / .png`、`3-3_可調參數個數驗證準確率曲線.png`、`3-3_可調參數個數與準確率及訓練時間.png` | 架構與可調參數個數比較（表格、曲線、參數量對準確率與時間的散佈圖） |
| `2-5_測試集錯誤樣本.png` | 預測錯誤的測試圖，依信心度由高到低排列 |
| `延伸1_卷積層特徵圖.png` | 一張測試圖在第一層與最後一層卷積的特徵圖 |
| `延伸2_多種子重複實驗表.csv / .png` | 同一架構以不同亂數種子重訓，各次結果與平均 ± 標準差 |
| `最佳模型權重.pt` | 驗證 loss 最低時的模型權重 |

檔名統一定義在 [trainning/config.py](trainning/config.py) 的 `OUTPUT_NAMES`，要改名只需修改該處。

---

## 三個資料集的比較

```bash
python trainning/run_datasets.py               # 依序整理並訓練 fruit、flowers、vegetable
python trainning/run_datasets.py --summary-only  # 不訓練，只重新產生比較表
```

三個資料集使用完全相同的設定（每類 400 張、70/20/10 分群切分、64x64、同一個模型、超參數與亂數種子），差別只在資料本身。每個資料集的輸出移到 `outputs/<資料集>/` 分類存放，`outputs/` 最上層只留跨資料集比較表：`延伸3_資料集比較表`（主訓練結果）與 `延伸3_資料集比較實驗表`（3-1～3-3 每個設定在各資料集的測試準確率）。

| 資料集 | 類別數 | 隨機猜測 | 測試準確率 | Macro F1 | 達 80% 的 epoch | 最常混淆 |
|---|---|---|---|---|---|---|
| fruit | 33 | 3.0% | 99.6% | 0.995 | 5 | Cactus fruit → Lemon（4 張） |
| flowers | 5 | 20.0% | 71.5% | 0.712 | 未達 | tulip → rose（13 張） |
| vegetable | 15 | 6.7% | 90.2% | 0.903 | 20 | Cauliflower → Cabbage（5 張） |

- **fruit 最簡單**：白底、單一水果，類別雖最多仍接近滿分。
- **flowers 最難**：只有 5 類，但實拍照片背景複雜，花的顏色與形狀相近（tulip / rose）。
- **vegetable 居中**：外觀相近的蔬菜（花椰菜、高麗菜、青花菜）最常混淆。
- **比較實驗的結論在三個資料集大致一致**：RMSprop 在三個資料集都最差；wide 架構在 flowers 與 vegetable 最好。但多種子實驗顯示 flowers 上 baseline 與 wide 的差距小於標準差，不能說哪個比較好。
- flowers 與 vegetable 跑滿 50 個 epoch 沒有提早停止，代表還有進步空間。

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
