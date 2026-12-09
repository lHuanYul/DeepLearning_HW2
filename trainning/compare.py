"""作業第 3 點：比較不同損失函數、不同優化器 (學習法則)、不同架構 (可調參數個數) 的效率。"""
import csv
from contextlib import contextmanager

import torch

import config as cfg
import engine
import visualize as viz
from model import CNN, count_params

HEADERS = ["設定", "可調參數", "Epochs 回合數", "訓練時間(s)", "s/epoch 每回合秒數",
           "Train Acc 訓練準確率", "Val Acc 驗證準確率", "Val Loss 驗證損失", "Test Acc 測試準確率"]

# 比較項目的中文名稱 (表格與圖例顯示為「英文 中文」)
ZH_NAMES = {
    # 損失函數
    "cross_entropy": "交叉熵",
    "label_smoothing": "標籤平滑",
    "focal": "焦點損失",
    "multi_margin": "多類別間隔",
    "nll": "負對數似然",
    # 優化器
    "sgd": "隨機梯度下降",
    "adam": "自適應矩估計",
    "rmsprop": "均方根傳播",
    "adamw": "解耦權重衰減 Adam",
    "adagrad": "自適應梯度",
    # 架構
    "baseline": "基準",
    "tiny": "精簡",
    "kernel5x5": "5x5 卷積核",
    "wide": "加寬",
    "flatten+fc512": "攤平 + 大全連接層",
}


def zh(name):
    """'adam' → 'adam 自適應矩估計'；沒有對照時維持原名。"""
    return f"{name} {ZH_NAMES[name]}" if name in ZH_NAMES else name


@contextmanager
def override_config(**overrides):
    """暫時覆寫 config 中的架構參數 (建立模型時讀取)，離開後還原。"""
    old = {k: getattr(cfg, k) for k in overrides}
    for k, v in overrides.items():
        setattr(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(cfg, k, v)


def describe_arch():
    """以目前 config 產生簡短架構描述，例如 conv[16, 32x2, 48x2] k3 | gap | fc[256, 128]"""
    convs = ", ".join(f"{b['filters']}x{b['num_convs']}" if b["num_convs"] > 1 else str(b["filters"])
                      for b in cfg.CONV_BLOCKS)
    ks = sorted({b["kernel_size"] for b in cfg.CONV_BLOCKS})
    k = "/".join(f"k{x}" for x in ks)
    fc = ", ".join(map(str, cfg.DENSE_UNITS)) or "-"
    bn = "" if cfg.USE_BATCHNORM else " | no BN"
    return f"conv[{convs}] {k} | {cfg.FLATTEN_MODE} | fc[{fc}]{bn}"


def _run_one(num_classes, loaders, device, loss_name, opt_name):
    torch.manual_seed(cfg.SEED)
    train_loader, val_loader, test_loader = loaders
    model = CNN(num_classes).to(device)
    criterion = engine.build_loss(loss_name)
    optimizer = engine.build_optimizer(model, opt_name)
    h = engine.fit(model, train_loader, val_loader, criterion, optimizer, device,
                   # 顯示每個 epoch 進度
                   epochs=cfg.COMPARE_EPOCHS, verbose=True)
    y, p, _ = engine.predict(model, test_loader, device)
    h["test_acc"] = (y == p).float().mean().item()
    h["params"] = count_params(model)[1]
    return h


def _row(label, h):
    best = min(range(len(h["val_loss"])), key=h["val_loss"].__getitem__)
    return [label, f"{h['params']:,}", h["epochs_run"], f"{h['time']:.1f}",
            f"{h['time'] / h['epochs_run']:.2f}",
            f"{h['train_acc'][best]:.4f}", f"{h['val_acc'][best]:.4f}",
            f"{h['val_loss'][best]:.4f}", f"{h['test_acc']:.4f}"]


def _save(rows, title, name, headers=HEADERS):
    print(f"\n{title}")
    print(" | ".join(headers))
    for r in rows:
        print(" | ".join(map(str, r)))
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(cfg.OUTPUT_DIR / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([headers, *rows])
    viz.show_table(rows, headers, title, f"{name}.png")


def compare_losses(num_classes, loaders, device):
    results, rows = {}, []
    for name in cfg.LOSS_OPTIONS:
        print(f"[比較損失函數] {zh(name)} (optimizer 優化器 = {cfg.OPTIMIZER}) ...")
        h = _run_one(num_classes, loaders, device, name, cfg.OPTIMIZER)
        results[zh(name)] = h
        rows.append(_row(zh(name), h))
    _save(rows, f"不同損失函數比較 (optimizer 優化器 = {zh(cfg.OPTIMIZER)})", cfg.OUTPUT_NAMES["loss_table"])
    viz.plot_compare_curves(results, "val_acc", "Val Accuracy 驗證準確率 - Loss Functions 損失函數",
                            cfg.OUTPUT_NAMES["loss_curve"])
    return results


def compare_optimizers(num_classes, loaders, device):
    results, rows = {}, []
    for name in cfg.OPTIMIZER_OPTIONS:
        print(f"[比較優化器] {zh(name)} (loss 損失函數 = {cfg.LOSS_FN}) ...")
        h = _run_one(num_classes, loaders, device, cfg.LOSS_FN, name)
        results[zh(name)] = h
        rows.append(_row(zh(name), h))
    _save(rows, f"不同學習法則比較 (loss 損失函數 = {zh(cfg.LOSS_FN)})", cfg.OUTPUT_NAMES["optimizer_table"])
    viz.plot_compare_curves(results, "val_acc", "Val Accuracy 驗證準確率 - Optimizers 優化器",
                            cfg.OUTPUT_NAMES["optimizer_curve"])
    viz.plot_compare_curves(results, "train_loss", "Train Loss 訓練損失 - Optimizers 優化器",
                            cfg.OUTPUT_NAMES["optimizer_loss"])
    return results


def compare_architectures(num_classes, loaders, device):
    results, rows = {}, []
    for name, overrides in cfg.ARCH_OPTIONS:
        with override_config(**overrides):
            desc = describe_arch()
            print(f"[比較架構] {zh(name)}: {desc} (loss 損失函數 = {cfg.LOSS_FN}, optimizer 優化器 = {cfg.OPTIMIZER}) ...")
            h = _run_one(num_classes, loaders, device, cfg.LOSS_FN, cfg.OPTIMIZER)
        results[zh(name)] = h
        rows.append([*_row(zh(name), h)[:1], desc, *_row(zh(name), h)[1:]])
    # 依參數量排序
    rows.sort(key=lambda r: int(r[2].replace(",", "")))
    headers = [HEADERS[0], "架構", *HEADERS[1:]]
    _save(rows, f"不同架構 / 可調參數個數比較 (loss 損失函數 = {zh(cfg.LOSS_FN)}, "
                f"optimizer 優化器 = {zh(cfg.OPTIMIZER)})",
          cfg.OUTPUT_NAMES["arch_table"], headers)
    viz.plot_compare_curves(results, "val_acc", "Val Accuracy 驗證準確率 - Architectures 架構",
                            cfg.OUTPUT_NAMES["arch_curve"])
    viz.plot_params_vs_acc(results, cfg.OUTPUT_NAMES["arch_params"])
    return results


def run_all(num_classes, loaders, device):
    compare_losses(num_classes, loaders, device)
    compare_optimizers(num_classes, loaders, device)
    compare_architectures(num_classes, loaders, device)
