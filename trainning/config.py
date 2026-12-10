"""
CNN 模型與訓練流程的所有自訂參數。
修改此檔即可調整網路架構 / 訓練設定，不需改動其他程式。
"""
import os
from pathlib import Path

# ──────────────────────────────── 路徑 ────────────────────────────────
# 專案根目錄 (HW2/)，其餘路徑皆以此為基準
ROOT_DIR = Path(__file__).resolve().parent.parent
# 資料集根目錄 (ImageFolder 格式)：
#   方式 A：DATA_DIR/train/<類別>/xxx.jpg、DATA_DIR/val/...、DATA_DIR/test/...
#   方式 B：DATA_DIR/<類別>/xxx.jpg  → 程式會依 SPLIT_RATIO 自動切分
DATA_DIR = ROOT_DIR / "download" / "dataset"
# 輸出資料夾：圖表、模型權重、評估報告、比較表
OUTPUT_DIR = ROOT_DIR / "outputs"
# 輸出檔名：開頭編號對應作業要求 (2) / (3) 的項目，在檔案總管與 GUI 中會依作業順序排列
#   比較表 (*_table) 不含副檔名，會同時輸出 .csv 與 .png
OUTPUT_NAMES = {
    "samples": "2-1_訓練圖片5x5.png",
    "summary": "2-2_網路模型架構.txt",
    "architecture": "2-2_網路模型架構圖.png",
    "history": "2-3_訓練集與驗證集accuracy_loss圖.png",
    "report": "2-4_模型評估報告.txt",
    "confusion": "2-4_模型評估混淆矩陣.png",
    "predictions": "2-5_測試集預測結果.png",
    "errors": "2-5_測試集錯誤樣本.png",
    "model": "最佳模型權重.pt",
    "loss_table": "3-1_不同損失函數比較表",
    "loss_curve": "3-1_不同損失函數驗證準確率曲線.png",
    "optimizer_table": "3-2_不同學習法則比較表",
    "optimizer_curve": "3-2_不同學習法則驗證準確率曲線.png",
    "optimizer_loss": "3-2_不同學習法則訓練損失曲線.png",
    "arch_table": "3-3_可調參數個數比較表",
    "arch_curve": "3-3_可調參數個數驗證準確率曲線.png",
    "arch_params": "3-3_可調參數個數與準確率及訓練時間.png",
    # 延伸分析 (非作業必要項目)
    "feature_maps": "延伸1_卷積層特徵圖.png",
    "multiseed_table": "延伸2_多種子重複實驗表",
}

# ──────────────────────────────── 資料 ────────────────────────────────
# 輸入影像縮放為 IMAGE_SIZE x IMAGE_SIZE (fruit 資料集原圖為 100x100)；越大越準但越慢
IMAGE_SIZE = 64
# 輸入通道數：RGB = 3，灰階 = 1
IN_CHANNELS = 3
# 訓練 / 驗證 / 測試比例 (只有方式 B 才會用到；方式 A 已事先切好)
SPLIT_RATIO = (0.7, 0.2, 0.1)
# 亂數種子：固定權重初始化、資料打亂、抽樣圖片，讓結果可重現
SEED = 42

# 是否對訓練集做資料增強 (隨機翻轉、旋轉、色彩變化)；驗證 / 測試集一律不增強
AUGMENT = True
# 隨機旋轉的最大角度 (±度)；0 為不旋轉
ROTATION = 15
# 亮度 / 對比 / 飽和度的隨機變化幅度 (±比例)；0 為不變化
COLOR_JITTER = 0.2
# 正規化用的各通道平均值與標準差 (ImageNet 統計值)：x = (x - mean) / std
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)

# ──────────────────────────────── 網路架構 ────────────────────────────────
# 卷積區塊：每個 dict 為一個 block = [Conv → (BN) → ReLU] x num_convs → Pool → (Dropout)
#   filters     : 卷積核個數 (輸出通道數)
#   kernel_size : 卷積核尺寸
#   num_convs   : 此 block 內連續卷積層數
#   pool        : "max" / "avg" / None
#   pool_size   : 池化尺寸
#   dropout     : block 結尾的 Dropout 比例 (0 表示不使用)
CONV_BLOCKS = [
    {"filters": 16, "kernel_size": 3, "num_convs": 1, "pool": "max", "pool_size": 2, "dropout": 0.0},
    {"filters": 32, "kernel_size": 3, "num_convs": 2, "pool": "max", "pool_size": 2, "dropout": 0.1},
    {"filters": 48, "kernel_size": 3, "num_convs": 2, "pool": "max", "pool_size": 2, "dropout": 0.2},
    {"filters": 64, "kernel_size": 3, "num_convs": 2, "pool": "max", "pool_size": 2, "dropout": 0.3},
]
# 每個卷積層後是否加 Batch Normalization (加速收斂、穩定訓練)
USE_BATCHNORM = True
# 卷積補零方式："same" 補零使輸出尺寸不變 / "valid" 不補零 (每層尺寸縮小 kernel_size - 1)
CONV_PADDING = "same"

# 卷積後到全連接層的轉換方式：
#   "flatten" : 直接攤平，保留空間資訊但參數多
#   "gap"     : Global Average Pooling，每個通道取平均，參數少、較不易過擬合
FLATTEN_MODE = "gap"

# 全連接 (密集) 層：每個數字為一層的神經元個數，輸出層會自動依類別數加上
DENSE_UNITS = [256, 128]
# 每個全連接層後的 Dropout 比例 (防止過擬合；0 表示不使用)
DENSE_DROPOUT = 0.3
# 激活函數："relu" / "leaky_relu" / "elu" / "gelu"
ACTIVATION = "relu"

# ──────────────────────────────── 訓練 ────────────────────────────────
# 主訓練最多跑幾個 epoch (可能因 early stopping 提早結束)
EPOCHS = 50
# 每批次圖片數；越大每 epoch 越快但較吃記憶體
BATCH_SIZE = 32
# 初始學習率 (SGD / Adagrad 會自動乘以 10，見 engine.build_optimizer)
LEARNING_RATE = 1e-3
# 權重衰減 (L2 正則化) 係數 (AdamW 會自動乘以 100)
WEIGHT_DECAY = 1e-4
# 動量係數，SGD / RMSprop 使用
MOMENTUM = 0.9

# 主訓練使用的損失函數，可選值見 LOSS_OPTIONS
LOSS_FN = "cross_entropy"
# 主訓練使用的優化器 (學習法則)，可選值見 OPTIMIZER_OPTIONS
OPTIMIZER = "adam"

# 學習率排程："none" 固定 / "step" 每 STEP_SIZE 個 epoch 乘 GAMMA /
#             "cosine" 餘弦遞減 / "plateau" 驗證 loss 停滯 PATIENCE_LR 個 epoch 就乘 GAMMA
LR_SCHEDULER = "plateau"
# step 排程：每幾個 epoch 衰減一次
STEP_SIZE = 10
# step / plateau 排程：每次衰減時學習率乘上的倍率
GAMMA = 0.5
# plateau 排程：驗證 loss 連續幾個 epoch 沒改善就降低學習率
PATIENCE_LR = 3

# Early stopping：驗證 loss 連續 N 個 epoch 未改善即停止訓練，並載回最佳權重；0 為關閉
EARLY_STOPPING_PATIENCE = 8
# 運算裝置："auto" 有可用 GPU 就用 GPU / "cuda" 指定 GPU / "cpu" 指定 CPU
# 使用 GPU 需安裝 GPU 版 PyTorch (GUI「套件安裝」分頁可切換)；GUI 訓練分頁的選項會透過環境變數覆寫
DEVICE = os.environ.get("HW2_DEVICE", "auto")

# ──────────────────────────────── 比較實驗 (作業第 3 點) ────────────────────────────────
# 要比較的損失函數 (固定使用 OPTIMIZER)
# 可選：cross_entropy / label_smoothing / focal / multi_margin / nll (nll 與 cross_entropy 數學上相同)
LOSS_OPTIONS = ["cross_entropy", "label_smoothing", "focal", "multi_margin"]
# 要比較的優化器 (固定使用 LOSS_FN)；可選：sgd / adam / rmsprop / adamw / adagrad
OPTIMIZER_OPTIONS = ["sgd", "adam", "rmsprop", "adamw", "adagrad"]

# 快速建立卷積區塊的輔助函式：f = 卷積核個數、n = 卷積層數、k = 卷積核尺寸、d = Dropout 比例
_B = lambda f, n=1, k=3, d=0.0: {"filters": f, "kernel_size": k, "num_convs": n,
                                 "pool": "max", "pool_size": 2, "dropout": d}
# 不同架構 / 參數量比較：每項為 (名稱, 要覆寫的架構參數)；空 dict 表示使用上方目前設定
#   可覆寫：CONV_BLOCKS / DENSE_UNITS / FLATTEN_MODE / USE_BATCHNORM / DENSE_DROPOUT / ACTIVATION
ARCH_OPTIONS = [
    # 目前設定 (基準)
    ("baseline", {}),
    # 只有 2 個卷積區塊、1 層小全連接層：參數最少
    ("tiny", {"CONV_BLOCKS": [_B(16), _B(32, d=0.1)], "DENSE_UNITS": [64]}),
    # 與 baseline 相同但卷積核改為 5x5：感受野較大
    ("kernel5x5", {"CONV_BLOCKS": [_B(16, 1, 5), _B(32, 2, 5, 0.1), _B(48, 2, 5, 0.2), _B(64, 2, 5, 0.3)]}),
    # 卷積核個數加倍以上：參數最多
    ("wide", {"CONV_BLOCKS": [_B(32), _B(64, 2, d=0.1), _B(128, 2, d=0.2), _B(256, 2, d=0.3)]}),
    # 以 flatten 取代 GAP 並加大全連接層：參數集中在全連接層
    ("flatten+fc512", {"FLATTEN_MODE": "flatten", "DENSE_UNITS": [512, 256]}),
]
# 比較實驗中每組設定訓練的 epoch 數 (比主訓練少以節省時間)
COMPARE_EPOCHS = 15
# 收斂速度：比較表會列出「驗證準確率第一次達到此值的 epoch」(未達則標示「未達」)，曲線圖也會畫參考線
CONVERGE_ACC = 0.8

# 多種子重複實驗：同一設定換不同亂數種子重訓，以平均 ± 標準差判斷差距是否大於隨機波動
# 只在 RUN_COMPARISON 開啟時執行；每組訓練 COMPARE_EPOCHS 個 epoch
RUN_MULTISEED = True
# 要重複的架構 (名稱需在 ARCH_OPTIONS 中)
MULTISEED_ARCHS = ["baseline", "wide"]
MULTISEED_SEEDS = [1, 2, 3]
# 主訓練後是否執行比較實驗 (損失函數 / 優化器 / 架構)；GUI 勾選框會透過環境變數切換
RUN_COMPARISON = os.environ.get("HW2_RUN_COMPARISON", "1") == "1"

# ──────────────────────────────── 視覺化 ────────────────────────────────
# 訓練前隨機顯示的訓練圖片格數 (列, 行)
SAMPLE_GRID = (5, 5)
# 測試集預測結果顯示格數 (列, 行)
PRED_GRID = (5, 5)
# 錯誤樣本圖最多顯示幾張 (依信心度由高到低，最「有把握卻答錯」的排前面)
ERROR_SAMPLES = 20
# 評估報告列出最常混淆的前幾組類別
TOP_CONFUSIONS = 5
# 特徵圖：第一層與最後一層卷積各顯示幾個通道
FEATURE_MAP_CHANNELS = 8
# 是否跳出圖表視窗；False 則只存檔 (GUI 執行時會透過環境變數關閉)
SHOW_PLOTS = os.environ.get("HW2_SHOW_PLOTS", "1") == "1"
