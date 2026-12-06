"""依 config 動態建立 CNN 模型，並提供模型架構摘要。"""
import torch
import torch.nn as nn

import config as cfg
from engine import pad

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": lambda: nn.LeakyReLU(0.1),
    "elu": nn.ELU,
    "gelu": nn.GELU,
}


def _act():
    return _ACTIVATIONS[cfg.ACTIVATION]()


class ConvBlock(nn.Sequential):
    """[Conv → (BN) → Act] x num_convs → Pool → (Dropout)"""

    def __init__(self, in_ch, filters, kernel_size, num_convs=1,
                 pool="max", pool_size=2, dropout=0.0):
        layers = []
        padding = kernel_size // 2 if cfg.CONV_PADDING == "same" else 0
        for i in range(num_convs):
            layers.append(nn.Conv2d(in_ch if i == 0 else filters, filters,
                                    kernel_size, padding=padding,
                                    bias=not cfg.USE_BATCHNORM))
            if cfg.USE_BATCHNORM:
                layers.append(nn.BatchNorm2d(filters))
            layers.append(_act())
        if pool == "max":
            layers.append(nn.MaxPool2d(pool_size))
        elif pool == "avg":
            layers.append(nn.AvgPool2d(pool_size))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        super().__init__(*layers)


class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        blocks, in_ch = [], cfg.IN_CHANNELS
        for b in cfg.CONV_BLOCKS:
            blocks.append(ConvBlock(in_ch, **b))
            in_ch = b["filters"]
        self.features = nn.Sequential(*blocks)

        if cfg.FLATTEN_MODE == "gap":
            self.flatten = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
            flat_dim = in_ch
        else:
            self.flatten = nn.Flatten()
            with torch.no_grad():
                dummy = torch.zeros(1, cfg.IN_CHANNELS, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
                flat_dim = self.features(dummy).numel()

        dense, in_f = [], flat_dim
        for units in cfg.DENSE_UNITS:
            dense += [nn.Linear(in_f, units), _act(), nn.Dropout(cfg.DENSE_DROPOUT)]
            in_f = units
        # 輸出層 (logits)
        dense.append(nn.Linear(in_f, num_classes))
        self.classifier = nn.Sequential(*dense)

    def forward(self, x):
        return self.classifier(self.flatten(self.features(x)))


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def summary(model, input_size=None):
    """列印每層輸出尺寸、卷積核尺寸/個數、神經元數、參數數 (類似 Keras model.summary)。"""
    if input_size is None:
        input_size = (1, cfg.IN_CHANNELS, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
    rows, hooks = [], []

    def hook(module, _inp, out):
        if isinstance(module, nn.Conv2d):
            detail = f"卷積核 kernel {module.kernel_size[0]}x{module.kernel_size[1]}, 個數 filters {module.out_channels}"
        elif isinstance(module, nn.Linear):
            detail = f"神經元 neurons {module.out_features}"
        elif isinstance(module, (nn.MaxPool2d, nn.AvgPool2d)):
            k = module.kernel_size
            detail = f"池化 pool {k}x{k}" if isinstance(k, int) else f"池化 pool {k}"
        elif isinstance(module, (nn.Dropout, nn.Dropout2d)):
            detail = f"丟棄率 p={module.p}"
        else:
            detail = ""
        params = sum(p.numel() for p in module.parameters(recurse=False))
        rows.append((module.__class__.__name__, tuple(out.shape[1:]), detail, params))

    for m in model.modules():
        # 只掛葉節點
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(hook))

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(*input_size, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()

    line = "=" * 112
    # 各欄寬度 (以顯示寬度計算，中文佔 2 格)
    widths = (20, 26, 44, 16)
    head = ("Layer 層", "Output Shape 輸出尺寸", "Detail 說明", "Params 參數")
    text = [line, f"{'#':>3}  " + "".join(pad(h, wd, right=j == 3) for j, (h, wd) in enumerate(zip(head, widths))),
            line]
    for i, (name, shape, detail, params) in enumerate(rows, 1):
        cells = (name, str(shape), detail, f"{params:,}")
        text.append(f"{i:>3}  " + "".join(pad(v, wd, right=j == 3) for j, (v, wd) in enumerate(zip(cells, widths))))
    total, trainable = count_params(model)
    text += [line,
             pad("Total params 總參數:", 34) + f"{total:,}",
             pad("Trainable params 可調參數:", 34) + f"{trainable:,}",
             pad("Non-trainable params 不可調參數:", 34) + f"{total - trainable:,}",
             line]
    out = "\n".join(text)
    print(out)
    return out
