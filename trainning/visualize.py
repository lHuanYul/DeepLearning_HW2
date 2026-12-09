"""所有繪圖功能：訓練圖片樣本、學習曲線、混淆矩陣、預測結果、比較表。"""
import random

import matplotlib.pyplot as plt
import numpy as np
import torch

import arch_diagram
import config as cfg

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 曲線圖 y 軸名稱 (英文 + 中文)
METRIC_LABELS = {
    "train_acc": "Train Accuracy 訓練準確率",
    "val_acc": "Val Accuracy 驗證準確率",
    "train_loss": "Train Loss 訓練損失",
    "val_loss": "Val Loss 驗證損失",
}


def _finish(fig, name):
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(cfg.OUTPUT_DIR / name, dpi=150)
    if cfg.SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def _denorm(img):
    """Tensor(C,H,W) 正規化後 → numpy(H,W,C) 0~1。"""
    c = img.shape[0]
    mean = torch.tensor(cfg.NORMALIZE_MEAN[:c]).view(c, 1, 1)
    std = torch.tensor(cfg.NORMALIZE_STD[:c]).view(c, 1, 1)
    img = (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    return img.squeeze(-1) if c == 1 else img


def show_samples(dataset, classes, name=cfg.OUTPUT_NAMES["samples"]):
    """訓練前隨機顯示 5x5 訓練圖片。"""
    r, c = cfg.SAMPLE_GRID
    idx = random.sample(range(len(dataset)), min(r * c, len(dataset)))
    fig, axes = plt.subplots(r, c, figsize=(c * 2, r * 2))
    for ax, i in zip(axes.flat, idx):
        img, label = dataset[i]
        ax.imshow(_denorm(img), cmap="gray" if cfg.IN_CHANNELS == 1 else None)
        ax.set_title(classes[label], fontsize=8)
        ax.axis("off")
    fig.suptitle("Random Training Samples 隨機訓練圖片")
    _finish(fig, name)


def show_architecture(num_classes, name=cfg.OUTPUT_NAMES["architecture"]):
    """網路模型架構圖 (各層尺寸、卷積核、神經元、參數數)。"""
    layers = arch_diagram.build_layers(cfg, num_classes)
    fig = plt.figure(figsize=arch_diagram.figure_size(layers))
    arch_diagram.draw(fig, cfg, num_classes)
    _finish(fig, name)


def plot_history(history, name=cfg.OUTPUT_NAMES["history"]):
    """訓練集與驗證集的 accuracy / loss 曲線。"""
    ep = range(1, len(history["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(ep, history["train_acc"], label="train 訓練集")
    a1.plot(ep, history["val_acc"], label="val 驗證集")
    a1.set(title="Accuracy 準確率", xlabel="Epoch 訓練回合", ylabel="Accuracy 準確率")
    a1.legend()
    a2.plot(ep, history["train_loss"], label="train 訓練集")
    a2.plot(ep, history["val_loss"], label="val 驗證集")
    a2.set(title="Loss 損失", xlabel="Epoch 訓練回合", ylabel="Loss 損失")
    a2.legend()
    _finish(fig, name)


def plot_confusion_matrix(cm, classes, name=cfg.OUTPUT_NAMES["confusion"]):
    cm = cm.numpy()
    fig, ax = plt.subplots(figsize=(1 + len(classes) * 0.8, 1 + len(classes) * 0.8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="Predicted 預測類別", ylabel="True 真實類別", title="Confusion Matrix 混淆矩陣 (Test 測試集)")
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    _finish(fig, name)


def show_predictions(dataset, y_true, y_pred, probs, classes, name=cfg.OUTPUT_NAMES["predictions"]):
    """測試集隨機圖片的預測結果，綠色=正確、紅色=錯誤。"""
    r, c = cfg.PRED_GRID
    idx = random.sample(range(len(dataset)), min(r * c, len(dataset)))
    fig, axes = plt.subplots(r, c, figsize=(c * 2.2, r * 2.4))
    for ax, i in zip(axes.flat, idx):
        img, _ = dataset[i]
        t, p = y_true[i].item(), y_pred[i].item()
        ax.imshow(_denorm(img), cmap="gray" if cfg.IN_CHANNELS == 1 else None)
        ax.set_title(f"真實 T: {classes[t]}\n預測 P: {classes[p]} ({probs[i, p]:.2f})",
                     fontsize=7, color="green" if t == p else "red")
        ax.axis("off")
    fig.suptitle("Test Predictions 測試集預測結果 (綠 = 正確、紅 = 錯誤)")
    _finish(fig, name)


def show_table(rows, headers, title, name):
    """將比較結果畫成表格圖片 (方便放入報告)；欄寬依內容長度自動調整。"""
    # 中文字約佔兩個英數字寬
    def width(text):
        return sum(2 if ord(ch) > 0x2E80 else 1 for ch in str(text))

    chars = [max(width(h), *(width(r[i]) for r in rows)) + 2 for i, h in enumerate(headers)]
    total = sum(chars)
    fig_w = max(8, total * 0.085)
    fig, ax = plt.subplots(figsize=(fig_w, 0.9 + 0.32 * (len(rows) + 1)))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center",
                   colWidths=[c / total for c in chars])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.4)
    for (r, _), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#e8eef7")
            cell.set_text_props(weight="bold")
    ax.set_title(title)
    _finish(fig, name)


def plot_compare_curves(results, key, title, name):
    """比較實驗中各組的驗證曲線疊圖。"""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, h in results.items():
        ax.plot(range(1, len(h[key]) + 1), h[key], label=label)
    ax.set(title=title, xlabel="Epoch 訓練回合", ylabel=METRIC_LABELS.get(key, key))
    ax.legend()
    _finish(fig, name)


def plot_params_vs_acc(results, name):
    """架構比較：可調參數個數 vs 測試準確率 / 每 epoch 訓練時間。"""
    labels = list(results)
    params = [results[k]["params"] for k in labels]
    acc = [results[k]["test_acc"] for k in labels]
    spe = [results[k]["time"] / results[k]["epochs_run"] for k in labels]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, ys, ylabel in ((a1, acc, "Test Accuracy 測試準確率"), (a2, spe, "Seconds / epoch 每 epoch 秒數")):
        ax.scatter(params, ys, s=60, zorder=3)
        for x, y, lb in zip(params, ys, labels):
            ax.annotate(lb, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.set_xscale("log")
        # 預留邊界，避免點旁的名稱超出圖框
        ax.margins(x=0.3, y=0.15)
        ax.set(xlabel="Trainable parameters 可調參數個數 (log scale 對數刻度)", ylabel=ylabel,
               title=f"Parameters 參數量 vs {ylabel}")
        ax.grid(alpha=0.3)
    _finish(fig, name)
