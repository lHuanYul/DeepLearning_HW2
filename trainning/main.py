"""
CNN 物件分類主程式
流程：載入資料 → 顯示 5x5 訓練圖片 → 顯示模型架構 → 訓練 →
      accuracy/loss 曲線 → 測試集評估與預測 → (選用) 損失函數/優化器比較
"""
import json
import random
import time

import numpy as np
import torch

import config as cfg
import compare
import engine
import visualize as viz
from dataset import build_loaders
from model import CNN, summary


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    start = time.time()
    set_seed(cfg.SEED)
    # 輸入尺寸固定，讓 cuDNN 自動挑選最快的卷積演算法
    torch.backends.cudnn.benchmark = True
    device = engine.get_device()
    print(f"運算裝置 Device: {device}")
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 資料
    train_loader, val_loader, test_loader, classes = build_loaders(device)
    num_classes = len(classes)

    # 2. 訓練前：隨機顯示 5x5 訓練圖片 + 模型架構
    viz.show_samples(train_loader.dataset, classes)
    model = CNN(num_classes).to(device)
    arch = summary(model)
    (cfg.OUTPUT_DIR / cfg.OUTPUT_NAMES["summary"]).write_text(arch, encoding="utf-8")
    viz.show_architecture(num_classes)

    # 3. 訓練
    criterion = engine.build_loss()
    optimizer = engine.build_optimizer(model)
    history = engine.fit(model, train_loader, val_loader, criterion, optimizer, device)
    torch.save(model.state_dict(), cfg.OUTPUT_DIR / cfg.OUTPUT_NAMES["model"])
    print(f"訓練時間 {history['time']:.1f}s，共 {history['epochs_run']} epochs")

    # 4. 訓練後：accuracy / loss 曲線
    viz.plot_history(history)

    # 5. 模型評估
    test_loss, test_acc = engine.run_epoch(model, test_loader, criterion, device)
    print(f"\n測試損失 Test loss {test_loss:.4f} | 測試準確率 Test acc {test_acc:.4f}")
    y_true, y_pred, probs = engine.predict(model, test_loader, device)
    cm, report = engine.classification_report(y_true, y_pred, classes)
    report += "\n\n" + engine.top_confusions(cm, classes)
    print(report)
    (cfg.OUTPUT_DIR / cfg.OUTPUT_NAMES["report"]).write_text(
        f"測試損失 Test loss {test_loss:.4f}\n測試準確率 Test acc {test_acc:.4f}\n\n{report}", encoding="utf-8")
    viz.plot_confusion_matrix(cm, classes)

    # 6. 測試集預測結果
    viz.show_predictions(test_loader.dataset, y_true, y_pred, probs, classes)
    # 錯誤樣本 (依信心度排序) 與卷積層特徵圖：找出模型的弱點、看卷積層學到什麼
    viz.show_errors(test_loader.dataset, y_true, y_pred, probs, classes)
    viz.plot_feature_maps(model, test_loader.dataset, device)

    # 7. 比較不同損失函數 / 學習法則
    if cfg.RUN_COMPARISON:
        compare.run_all(num_classes, (train_loader, val_loader, test_loader), device)

    # 本次執行的重點數據 (跨資料集比較用；GUI 不顯示 .json)
    tp = cm.diag().float()
    precision, recall = tp / cm.sum(0).clamp(min=1), tp / cm.sum(1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    total = time.time() - start
    metrics = {
        "num_classes": num_classes,
        "split": [len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset)],
        "device": str(device),
        "test_acc": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "macro_f1": round(f1.mean().item(), 4),
        "best_val_acc": round(max(history["val_acc"]), 4),
        "epochs_run": history["epochs_run"],
        "converge_epoch": compare.converge_epoch(history["val_acc"]),
        "train_time_s": round(history["time"], 1),
        "total_time_s": round(total, 1),
        "run_comparison": cfg.RUN_COMPARISON,
    }
    (cfg.OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n全部完成，總耗時 {total / 60:.1f} 分鐘")


if __name__ == "__main__":
    main()
