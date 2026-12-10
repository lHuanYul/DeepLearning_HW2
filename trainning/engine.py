"""損失函數 / 優化器 / 學習率排程的建立，以及訓練、評估迴圈。"""
import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as cfg


# ──────────────────────────────── 工廠函式 ────────────────────────────────
class _NLLFromLogits(nn.Module):
    """NLLLoss 需要 log-probabilities，模型輸出為 logits，故先做 log_softmax。"""

    def forward(self, logits, target):
        return F.nll_loss(F.log_softmax(logits, dim=1), target)


class _FocalLoss(nn.Module):
    """Focal Loss：降低易分類樣本的權重，讓模型專注於難分類樣本。gamma=0 時等同 CrossEntropy。"""

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1)
        return (-(1 - logp.exp()) ** self.gamma * logp).mean()


def get_device():
    """依 config.DEVICE 選擇運算裝置；指定 GPU 但無法使用時改用 CPU 並說明原因。"""
    if cfg.DEVICE == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"使用 GPU：{torch.cuda.get_device_name(dev)} (PyTorch {torch.__version__})")
        return dev
    if cfg.DEVICE == "cuda":
        # 目前安裝的是 CPU 版 (版本尾碼 +cpu) 或沒有 NVIDIA GPU
        reason = ("目前安裝的是 CPU 版 PyTorch，請至 GUI「套件安裝」分頁切換為 GPU 版"
                  if torch.version.cuda is None else "找不到可用的 NVIDIA GPU")
        print(f"⚠ 指定使用 GPU，但{reason}；改用 CPU 訓練。")
    return torch.device("cpu")


def build_loss(name=None):
    name = name or cfg.LOSS_FN
    return {
        "cross_entropy": lambda: nn.CrossEntropyLoss(),
        "label_smoothing": lambda: nn.CrossEntropyLoss(label_smoothing=0.1),
        # 數學上與 cross_entropy 相同
        "nll": lambda: _NLLFromLogits(),
        "focal": lambda: _FocalLoss(gamma=2.0),
        "multi_margin": lambda: nn.MultiMarginLoss(),
    }[name]()


def build_optimizer(model, name=None):
    name = name or cfg.OPTIMIZER
    p, lr, wd = model.parameters(), cfg.LEARNING_RATE, cfg.WEIGHT_DECAY
    if name == "sgd":
        # SGD 用較大學習率才收斂得動
        return torch.optim.SGD(p, lr=lr * 10, momentum=cfg.MOMENTUM, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(p, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(p, lr=lr, weight_decay=wd * 100)
    if name == "rmsprop":
        return torch.optim.RMSprop(p, lr=lr, momentum=cfg.MOMENTUM, weight_decay=wd)
    if name == "adagrad":
        return torch.optim.Adagrad(p, lr=lr * 10, weight_decay=wd)
    raise ValueError(f"未知的 optimizer：{name}")


def build_scheduler(optimizer, epochs):
    s = cfg.LR_SCHEDULER
    if s == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, cfg.STEP_SIZE, cfg.GAMMA)
    if s == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    if s == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=cfg.GAMMA, patience=cfg.PATIENCE_LR)
    return None


# ──────────────────────────────── 訓練 / 評估 ────────────────────────────────
def run_epoch(model, loader, criterion, device, optimizer=None):
    """optimizer 給定時為訓練模式，否則為評估模式。回傳 (loss, acc)。"""
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def fit(model, train_loader, val_loader, criterion, optimizer, device,
        epochs=None, verbose=True):
    """完整訓練流程，含學習率排程與 early stopping，結束時載回最佳權重。"""
    epochs = epochs or cfg.EPOCHS
    scheduler = build_scheduler(optimizer, epochs)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, wait = float("inf"), None, 0
    start = time.time()

    for ep in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(va_loss)
        elif scheduler is not None:
            scheduler.step()

        if verbose:
            lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch 回合 {ep:3d}/{epochs} | 訓練 train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                  f"驗證 val loss {va_loss:.4f} acc {va_acc:.4f} | 學習率 lr {lr:.2e}")

        if va_loss < best_loss:
            best_loss, best_state, wait = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if cfg.EARLY_STOPPING_PATIENCE and wait >= cfg.EARLY_STOPPING_PATIENCE:
                if verbose:
                    print(f"提早停止 Early stopping at epoch {ep}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["time"] = time.time() - start
    history["epochs_run"] = len(history["train_loss"])
    return history


@torch.no_grad()
def predict(model, loader, device):
    """回傳 (y_true, y_pred, probs) 三個 tensor (CPU)。"""
    model.eval()
    ys, preds, probs = [], [], []
    for x, y in loader:
        logits = model(x.to(device))
        p = logits.softmax(1).cpu()
        ys.append(y.cpu())
        probs.append(p)
        preds.append(p.argmax(1))
    return torch.cat(ys), torch.cat(preds), torch.cat(probs)


def classification_report(y_true, y_pred, classes):
    """回傳 (混淆矩陣, 報告字串)，含每類 precision / recall / F1。"""
    k = len(classes)
    cm = torch.zeros(k, k, dtype=torch.long)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    tp = cm.diag().float()
    precision = tp / cm.sum(0).clamp(min=1)
    recall = tp / cm.sum(1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)

    # 第一欄寬度與數值欄寬度 (以等寬字型的顯示寬度計算，中文佔 2 格)
    w = max(20, max(len(c) for c in classes) + 2)
    n = 18
    head = ["precision 精確率", "recall 召回率", "f1 F1分數", "support 樣本數"]
    lines = [pad("class 類別", w) + "".join(pad(h, n, right=True) for h in head)]
    for i, c in enumerate(classes):
        lines.append(pad(c, w) + "".join(pad(v, n, right=True) for v in (
            f"{precision[i]:.4f}", f"{recall[i]:.4f}", f"{f1[i]:.4f}", f"{cm[i].sum():d}")))
    acc = tp.sum().item() / cm.sum().item()
    lines.append(pad("accuracy 準確率", w) + pad("", n * 2) +
                 pad(f"{acc:.4f}", n, right=True) + pad(f"{cm.sum():d}", n, right=True))
    lines.append(pad("macro avg 宏平均", w) + "".join(pad(v, n, right=True) for v in (
        f"{precision.mean():.4f}", f"{recall.mean():.4f}", f"{f1.mean():.4f}", f"{cm.sum():d}")))
    return cm, "\n".join(lines)


def top_confusions(cm, classes, k=None):
    """混淆矩陣中「真實 A → 預測 B」次數最多的前 k 組 (不含對角線)，回傳報告字串。"""
    k = k or cfg.TOP_CONFUSIONS
    off = cm.clone()
    off.fill_diagonal_(0)
    pairs = [(off[i, j].item(), i, j) for i in range(len(classes)) for j in range(len(classes)) if off[i, j] > 0]
    pairs.sort(reverse=True)
    lines = [f"最常混淆的類別 Top {k} confusions (真實 true → 預測 pred)"]
    if not pairs:
        lines.append("  (測試集沒有預測錯誤)")
    for n, i, j in pairs[:k]:
        lines.append(f"  {classes[i]} → {classes[j]}：{n} 張 (佔 {classes[i]} 測試圖的 {n / cm[i].sum().item():.1%})")
    return "\n".join(lines)


def text_width(text):
    """等寬字型下的顯示寬度：中文等全形字佔 2 格。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in str(text))


def pad(text, width, right=False):
    """依顯示寬度補空白對齊 (str.ljust 會把中文算成 1 格而對不齊)。"""
    text = str(text)
    fill = " " * max(0, width - text_width(text))
    return fill + text if right else text + fill
