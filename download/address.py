"""
所有要下載的資料集地址。
新增資料集：在 DATASETS 加一筆，再把 ACTIVE 改成它的名稱 (或執行 download.py --dataset <名稱>)。
"""
from types import SimpleNamespace

# url           : Kaggle 資料集網址或 handle (owner/name)
# classes       : 只取這些類別 (資料夾名稱)；None 表示全部
# max_per_class : (選用) 覆寫 config.MAX_PER_CLASS；None 表示全部取用
#                 三個資料集都使用預設的每類 400 張，結果才能互相比較，請勿個別覆寫
# note          : GUI 下拉選單顯示的說明
DATASETS = {
    # 水果 33 類，100x100，旋轉中水果的連續影格 (需分群切分避免洩漏)
    "fruit": SimpleNamespace(
        url="https://www.kaggle.com/datasets/sshikamaru/fruit-recognition",
        classes=None,
        note="水果 33 類 (每類取 400 張，約 13,200 張)",
    ),
    # 花卉 5 類 (daisy / dandelion / rose / sunflower / tulip)，原始共 4,317 張，約 320x240 的一般照片
    # 每類 733~1,052 張，取 400 張後共 2,000 張，剛好達到作業下限
    "flowers": SimpleNamespace(
        url="https://www.kaggle.com/datasets/alxmamaev/flowers-recognition",
        classes=None,
        note="花卉 5 類 (每類取 400 張，共 2,000 張)",
    ),
    # 蔬菜 15 類 (Bean / Broccoli / Cabbage / Carrot ...)，每類 1,400 張，共 21,000 張，224x224
    # 原始資料已分 train / validation / test，下載後會合併再依 70/20/10 重新切分
    "vegetable": SimpleNamespace(
        url="https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset",
        classes=None,
        note="蔬菜 15 類 (每類取 400 張，共 6,000 張)",
    ),
}
# 預設下載的資料集
ACTIVE = "fruit"


def get_dataset(name=None):
    return DATASETS[name or ACTIVE]
