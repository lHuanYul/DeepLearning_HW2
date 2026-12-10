"""資料前處理與批次載入。

為了縮短訓練時間，所有圖片只在開始時讀取、縮放一次，以 uint8 張量存在記憶體 (有 GPU 時直接放在 GPU)；
之後每個 epoch 不必重新解碼 JPEG，資料增強也改為整批 (batch) 一起做：
    縮放 → [訓練集] 隨機水平翻轉、隨機旋轉 ±ROTATION 度、亮度 / 對比 / 飽和度 ±COLOR_JITTER → 正規化
效果與 torchvision 的 RandomHorizontalFlip / RandomRotation / ColorJitter 相同，但不再是逐張處理。
"""
import math
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets

import config as cfg


# ──────────────────────────────── 讀圖 (只做一次) ────────────────────────────────
def _load_image(path):
    """讀圖 → 縮放為 IMAGE_SIZE x IMAGE_SIZE → uint8 張量 (C, H, W)。"""
    mode = "L" if cfg.IN_CHANNELS == 1 else "RGB"
    with Image.open(path) as im:
        im = im.convert(mode).resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), Image.BILINEAR)
        t = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
    return t.view(cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, cfg.IN_CHANNELS).permute(2, 0, 1).contiguous()


def _load_all(samples):
    """多執行緒讀取所有圖片 (PIL 解碼時會釋放 GIL)，回傳 (uint8 圖片張量 N×C×H×W, 標籤張量 N)。"""
    with ThreadPoolExecutor(max_workers=8) as ex:
        images = list(ex.map(_load_image, [p for p, _ in samples]))
    return torch.stack(images), torch.tensor([y for _, y in samples], dtype=torch.long)


# ──────────────────────────────── 整批資料增強與正規化 ────────────────────────────────
def _gray(x):
    """RGB → 灰階 (ITU-R 601-2，與 torchvision 相同的權重)，保留通道維度。"""
    if x.shape[1] == 1:
        return x
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def augment(x):
    """x：0~1 浮點數 (N, C, H, W)。每張圖獨立抽隨機參數。"""
    n, dev = x.shape[0], x.device
    # 隨機水平翻轉 (機率 0.5)
    flip = torch.rand(n, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    # 隨機旋轉 ±ROTATION 度，旋轉後露出的角落補黑 (與 RandomRotation 預設相同)
    if cfg.ROTATION:
        a = (torch.rand(n, device=dev) * 2 - 1) * math.radians(cfg.ROTATION)
        cos, sin, zero = a.cos(), a.sin(), torch.zeros_like(a)
        theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # 亮度 / 對比 / 飽和度各乘上 [1 - j, 1 + j] 的隨機倍率
    j = cfg.COLOR_JITTER
    if j:
        def factor():
            return (1 + (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * j)
        x = (x * factor()).clamp(0, 1)
        mean = _gray(x).mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mean) * factor() + mean).clamp(0, 1)
        if x.shape[1] == 3:
            g = _gray(x)
            x = ((x - g) * factor() + g).clamp(0, 1)
    return x


def _normalize(x):
    c = x.shape[1]
    mean = torch.tensor(cfg.NORMALIZE_MEAN[:c], device=x.device).view(1, c, 1, 1)
    std = torch.tensor(cfg.NORMALIZE_STD[:c], device=x.device).view(1, c, 1, 1)
    return (x - mean) / std


def prepare(images, train):
    """uint8 圖片 → (訓練集才做資料增強) → 正規化後的浮點數張量。"""
    x = images.float() / 255
    if train and cfg.AUGMENT:
        x = augment(x)
    return _normalize(x)


# ──────────────────────────────── Dataset / Loader ────────────────────────────────
class TensorImageDataset:
    """記憶體中的圖片集。dataset[i] 回傳 (正規化後的 CPU 張量 (C,H,W), 標籤)，供繪圖使用。"""

    def __init__(self, images, labels, train):
        self.images, self.labels, self.train = images, labels, train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = prepare(self.images[i:i + 1], self.train)[0].cpu()
        return x, int(self.labels[i])


class BatchLoader:
    """取代 DataLoader：每次取出一批，整批做資料增強與正規化。shuffle=True 時每個 epoch 重新打亂。"""

    def __init__(self, dataset, batch_size, shuffle):
        self.dataset, self.batch_size, self.shuffle = dataset, batch_size, shuffle

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        ds = self.dataset
        n = len(ds)
        # 以全域 torch 亂數產生順序，torch.manual_seed 即可重現
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        order = order.to(ds.images.device)
        for s in range(0, n, self.batch_size):
            idx = order[s:s + self.batch_size]
            yield prepare(ds.images[idx], ds.train), ds.labels[idx]


def _split_indices(n):
    g = torch.Generator().manual_seed(cfg.SEED)
    idx = torch.randperm(n, generator=g).tolist()
    n_train = int(n * cfg.SPLIT_RATIO[0])
    n_val = int(n * cfg.SPLIT_RATIO[1])
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def build_datasets(device="cpu"):
    """回傳 (train_ds, val_ds, test_ds, class_names)。"""
    root = cfg.DATA_DIR
    if not root.exists():
        raise FileNotFoundError(f"找不到資料集：{root}，請先執行資料下載程式。")

    # 方式 A：已切好
    if (root / "train").is_dir():
        folders = [datasets.ImageFolder(root / s) for s in ("train", "val", "test")]
        classes = folders[0].classes
        splits = [f.samples for f in folders]
    # 方式 B：自動切分 70/20/10
    else:
        full = datasets.ImageFolder(root)
        classes = full.classes
        splits = [[full.samples[i] for i in part] for part in _split_indices(len(full))]

    out = []
    for samples, train in zip(splits, (True, False, False)):
        images, labels = _load_all(samples)
        out.append(TensorImageDataset(images.to(device), labels.to(device), train))
    return (*out, classes)


def build_loaders(device="cpu"):
    """回傳 (train_loader, val_loader, test_loader, class_names)。圖片會一次讀進 device 的記憶體。"""
    train_ds, val_ds, test_ds, classes = build_datasets(device)
    bs = cfg.BATCH_SIZE
    train_loader = BatchLoader(train_ds, bs, shuffle=True)
    val_loader = BatchLoader(val_ds, bs, shuffle=False)
    test_loader = BatchLoader(test_ds, bs, shuffle=False)
    print(f"類別 ({len(classes)}): {classes}")
    print(f"訓練 {len(train_ds)} / 驗證 {len(val_ds)} / 測試 {len(test_ds)} 張")
    return train_loader, val_loader, test_loader, classes
