"""資料前處理與 DataLoader 建立。"""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import config as cfg


def get_transforms(train):
    size = (cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
    t = [transforms.Resize(size)]
    if train and cfg.AUGMENT:
        t += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.2, 0.2, 0.2),
        ]
    if cfg.IN_CHANNELS == 1:
        t.append(transforms.Grayscale(1))
    t.append(transforms.ToTensor())
    mean = cfg.NORMALIZE_MEAN[:cfg.IN_CHANNELS]
    std = cfg.NORMALIZE_STD[:cfg.IN_CHANNELS]
    t.append(transforms.Normalize(mean, std))
    return transforms.Compose(t)


def _split_indices(n):
    g = torch.Generator().manual_seed(cfg.SEED)
    idx = torch.randperm(n, generator=g).tolist()
    n_train = int(n * cfg.SPLIT_RATIO[0])
    n_val = int(n * cfg.SPLIT_RATIO[1])
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def build_datasets():
    """回傳 (train_ds, val_ds, test_ds, class_names)。"""
    root = cfg.DATA_DIR
    if not root.exists():
        raise FileNotFoundError(f"找不到資料集：{root}，請先執行資料下載程式。")

    # 方式 A：已切好
    if (root / "train").is_dir():
        train_ds = datasets.ImageFolder(root / "train", get_transforms(True))
        val_ds = datasets.ImageFolder(root / "val", get_transforms(False))
        test_ds = datasets.ImageFolder(root / "test", get_transforms(False))
        classes = train_ds.classes
    # 方式 B：自動切分 70/20/10
    else:
        full_train = datasets.ImageFolder(root, get_transforms(True))
        full_eval = datasets.ImageFolder(root, get_transforms(False))
        tr, va, te = _split_indices(len(full_train))
        train_ds = Subset(full_train, tr)
        val_ds = Subset(full_eval, va)
        test_ds = Subset(full_eval, te)
        classes = full_train.classes
    return train_ds, val_ds, test_ds, classes


def build_loaders():
    """回傳 (train_loader, val_loader, test_loader, class_names)。"""
    train_ds, val_ds, test_ds, classes = build_datasets()
    kw = dict(batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS,
              pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)
    print(f"類別 ({len(classes)}): {classes}")
    print(f"訓練 {len(train_ds)} / 驗證 {len(val_ds)} / 測試 {len(test_ds)} 張")
    return train_loader, val_loader, test_loader, classes
