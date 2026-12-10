"""
資料集路徑與整理設定。下載地址請改 address.py。
所有路徑皆以本檔所在的 download/ 為基準轉為絕對路徑，不受執行目錄影響。
"""
from pathlib import Path
from types import SimpleNamespace

from address import ACTIVE, DATASETS, get_dataset  # noqa: F401  (下載地址集中於 address.py)

DOWNLOAD_DIR = Path(__file__).resolve().parent
# 所有下載的資料都放這裡
DATASET_DIR = DOWNLOAD_DIR / "dataset"

# ──────────────────────────────── 路徑 ────────────────────────────────
paths = SimpleNamespace(
    root=DOWNLOAD_DIR,
    # Kaggle 原始下載 (保留原始結構)
    raw=DATASET_DIR / "raw",
    # 整理後的 train/ val/ test/ (trainning/config.py 的 DATA_DIR)
    dataset=DATASET_DIR,
    # Kaggle 憑證 (選用)：公開資料集不需要；官方格式 {"username": "...", "key": "..."}
    # 取得方式：https://www.kaggle.com/settings/api → Create New Token
    # ⚠ 繳交作業壓縮檔時請勿包含此檔
    token=DOWNLOAD_DIR / ".kaggle" / "kaggle.json",
    # 整理結果摘要
    info=DATASET_DIR / "dataset_info.json",
)

# ──────────────────────────────── 整理設定 ────────────────────────────────
# 訓練 / 驗證 / 測試
SPLIT_RATIO = (0.7, 0.2, 0.1)
SEED = 42

# 切分方式 (避免資料洩漏)：
#   "group"  : 先將「幾乎相同」的圖片 (如同一顆水果旋轉的連續影格) 分為同一群，
#              再以「群」為單位分配到 train/val/test，相似圖片不會跨集合 (建議)
#   "random" : 逐張隨機切分 (相鄰影格會同時出現在訓練與測試集，測試準確率會被高估)
SPLIT_METHOD = "group"
# 兩張圖縮成 DEDUP_SIZE 後的 RMS 像素差小於此值即視為同一群
DEDUP_THRESHOLD = 0.04
# 計算相似度時的縮圖尺寸
DEDUP_SIZE = 24
# 類別過多時只取前 N 類 (依圖片數多到少)；None 為全部
MAX_CLASSES = None
# 每類最多取幾張 (切分後依比例抽樣，縮短訓練時間)；None 為全部
# 三個資料集統一每類 400 張 (訓練 280 / 驗證 80 / 測試 40)，結果才能互相比較：
#   flowers 5 類 × 400 = 2,000 張，剛好達到作業下限；fruit 少數類別原始不足 400 張 (最少 392)
MAX_PER_CLASS = 400
# 少於此張數的類別捨棄
MIN_PER_CLASS = 10
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

# 作業要求 (下載後檢查並提示)
REQUIRE_MIN_CLASSES = 5
REQUIRE_MIN_IMAGES = 2000

# 視為「分割名稱」而非類別的資料夾名稱 (直接放圖片時代表未標註，會略過)
SPLIT_DIR_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing", "images", "data"}