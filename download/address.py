"""
所有要下載的資料集地址。
新增資料集：在 DATASETS 加一筆，再把 ACTIVE 改成它的名稱 (或執行 download.py --dataset <名稱>)。
"""
from types import SimpleNamespace

# url      : Kaggle 資料集網址或 handle (owner/name)
# classes  : 只取這些類別 (資料夾名稱)；None 表示全部
DATASETS = {
    "fruit": SimpleNamespace(
        url="https://www.kaggle.com/datasets/sshikamaru/fruit-recognition",
        classes=None,
    ),
    # 僅 2 類，不符合作業 ≥5 類的要求，保留作測試
    "dog-cat": SimpleNamespace(
        url="https://www.kaggle.com/datasets/pcyaho/dog-cat",
        classes=None,
    ),
}
# 預設下載的資料集
ACTIVE = "fruit"


def get_dataset(name=None):
    return DATASETS[name or ACTIVE]
