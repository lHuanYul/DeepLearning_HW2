"""
CNN 物件分類主程式
流程：載入資料 → 顯示 5x5 訓練圖片 → 顯示模型架構 → 訓練 →
      accuracy/loss 曲線 → 測試集評估與預測 → (選用) 損失函數/優化器比較
"""
import random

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
    set_seed(cfg.SEED)
    device = engine.get_device()
    print(f"運算裝置 Device: {device}")
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 資料
    train_loader, val_loader, test_loader, classes = build_loaders()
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
    print(report)
    (cfg.OUTPUT_DIR / cfg.OUTPUT_NAMES["report"]).write_text(
        f"測試損失 Test loss {test_loss:.4f}\n測試準確率 Test acc {test_acc:.4f}\n\n{report}", encoding="utf-8")
    viz.plot_confusion_matrix(cm, classes)

    # 6. 測試集預測結果
    viz.show_predictions(test_loader.dataset, y_true, y_pred, probs, classes)

    # 7. 比較不同損失函數 / 學習法則
    if cfg.RUN_COMPARISON:
        compare.run_all(num_classes, (train_loader, val_loader, test_loader), device)


if __name__ == "__main__":
    main()
