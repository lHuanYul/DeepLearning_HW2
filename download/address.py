"""
所有要下載的資料集地址。
新增資料集：在 DATASETS 加一筆，再把 ACTIVE 改成它的名稱 (或執行 download.py --dataset <名稱>)。
"""
from types import SimpleNamespace

# url           : Kaggle 資料集網址或 handle (owner/name)
# classes       : 只取這些類別 (資料夾名稱)；None 表示全部
# max_per_class : (選用) 覆寫 config.MAX_PER_CLASS；None 表示全部取用
# note          : GUI 下拉選單顯示的說明
DATASETS = {
    # 水果 33 類，100x100，旋轉中水果的連續影格 (需分群切分避免洩漏)
    "fruit": SimpleNamespace(
        url="https://www.kaggle.com/datasets/sshikamaru/fruit-recognition",
        classes=None,
        note="水果 33 類 (每類取 200 張，共 6,600 張)",
    ),
    # 花卉 5 類 (daisy / dandelion / rose / sunflower / tulip)，共 4,317 張，約 320x240 的一般照片
    # 每類只有 733~1,052 張，若沿用每類 200 張只剩 1,000 張，低於作業的 2,000 張，故全部取用
    "flowers": SimpleNamespace(
        url="https://www.kaggle.com/datasets/alxmamaev/flowers-recognition",
        classes=None,
        max_per_class=None,
        note="花卉 5 類 (全部取用，共約 4,300 張)",
    ),
    # 僅 2 類，不符合作業 ≥5 類的要求，保留作測試
    "dog-cat": SimpleNamespace(
        url="https://www.kaggle.com/datasets/pcyaho/dog-cat",
        classes=None,
        note="貓狗 2 類 (不符作業要求，僅供測試)",
    ),
}
# 預設下載的資料集
ACTIVE = "fruit"


def get_dataset(name=None):
    return DATASETS[name or ACTIVE]
