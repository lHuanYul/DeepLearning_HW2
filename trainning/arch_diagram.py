"""
網路模型架構圖：只依 config 計算各層輸出尺寸與參數數 (不需 torch)，以 matplotlib 繪製立體方塊圖。
訓練程式 (存成 PNG) 與 GUI (嵌入視窗) 共用此模組。
"""
import math

from matplotlib import rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

# 中文字型 (GUI 直接呼叫本模組繪圖時也能正確顯示中文)
rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

COLORS = {
    "input":   "#9aa5b1",
    "conv":    "#4c8bf5",
    "pool":    "#f29d38",
    "flatten": "#a970d6",
    "dense":   "#3fb37f",
    "output":  "#e0525a",
}
LEGEND = {"input": "Input 輸入", "conv": "Conv 卷積 (+BN+Act)", "pool": "Pooling 池化",
          "flatten": "Flatten / GAP 攤平", "dense": "Dense 全連接 (+Act+Dropout)", "output": "Output 輸出"}


# ──────────────────────────────── 各層規格 ────────────────────────────────
def build_layers(cfg, num_classes):
    """回傳 list[dict]：type, name, shape (H,W,C) 或 (N,), params, detail。"""
    act = cfg.ACTIVATION
    h = w = cfg.IMAGE_SIZE
    c = cfg.IN_CHANNELS
    layers = [dict(type="input", name="Input", shape=(h, w, c), params=0, detail="")]

    for bi, b in enumerate(cfg.CONV_BLOCKS, 1):
        k, f = b["kernel_size"], b["filters"]
        for ci in range(b.get("num_convs", 1)):
            if cfg.CONV_PADDING != "same":
                h, w = h - k + 1, w - k + 1
            # BN: gamma+beta；否則 bias
            params = k * k * c * f + (2 * f if cfg.USE_BATCHNORM else f)
            extra = "+BN" if cfg.USE_BATCHNORM else ""
            layers.append(dict(type="conv", name=f"Conv{bi}_{ci + 1}", shape=(h, w, f), params=params,
                               detail=f"{k}x{k}, {f} 個卷積核 filters{extra}+{act}"))
            c = f
        pool = b.get("pool")
        if pool:
            p = b.get("pool_size", 2)
            h, w = h // p, w // p
            drop = f", 丟棄率 drop {b['dropout']}" if b.get("dropout", 0) > 0 else ""
            layers.append(dict(type="pool", name=f"{pool.capitalize()}Pool{bi}", shape=(h, w, c),
                               params=0, detail=f"{p}x{p}{drop}"))

    if cfg.FLATTEN_MODE == "gap":
        n = c
        layers.append(dict(type="flatten", name="GAP", shape=(n,), params=0, detail="全域平均池化 global avg pool"))
    else:
        n = h * w * c
        layers.append(dict(type="flatten", name="Flatten", shape=(n,), params=0, detail=""))

    for i, units in enumerate(cfg.DENSE_UNITS, 1):
        layers.append(dict(type="dense", name=f"Dense{i}", shape=(units,), params=n * units + units,
                           detail=f"{units} 個神經元 neurons, {act}, 丟棄率 drop {cfg.DENSE_DROPOUT}"))
        n = units
    layers.append(dict(type="output", name="Output", shape=(num_classes,),
                       params=n * num_classes + num_classes, detail=f"{num_classes} 類別 classes (softmax)"))
    return layers


def total_params(layers):
    return sum(l["params"] for l in layers)


def _fmt_shape(shape):
    return "x".join(map(str, shape))


# ──────────────────────────────── 繪圖 ────────────────────────────────
def _shade(hex_color, factor):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    f = lambda v: max(0, min(255, int(v * factor)))
    return f"#{f(r):02x}{f(g):02x}{f(b):02x}"


def _box_size(layer):
    """方塊尺寸 (寬, 高, 景深)：取對數縮放，避免大小差距過大。"""
    if len(layer["shape"]) == 3:
        hh, _, cc = layer["shape"]
        width = 0.25 + 0.09 * math.log2(max(cc, 1))
        height = 0.8 + 0.45 * math.log2(max(hh, 1))
        return width, height, height * 0.28
    n = layer["shape"][0]
    return 0.3, 0.8 + 0.4 * math.log2(max(n, 1)), 0.12


def _draw_box(ax, x, w, h, d, color):
    y0, y1 = -h / 2, h / 2
    ax.add_patch(Rectangle((x, y0), w, h, fc=color, ec="#333", lw=0.6, zorder=3))
    ax.add_patch(Polygon([(x, y1), (x + w, y1), (x + w + d, y1 + d), (x + d, y1 + d)],
                         fc=_shade(color, 1.25), ec="#333", lw=0.6, zorder=2))
    ax.add_patch(Polygon([(x + w, y0), (x + w + d, y0 + d), (x + w + d, y1 + d), (x + w, y1)],
                         fc=_shade(color, 0.75), ec="#333", lw=0.6, zorder=2))


def figure_size(layers):
    return (max(10, 1.15 * len(layers)), 6)


def draw(fig, cfg, num_classes, title="CNN Architecture 網路架構", dark=False):
    """在給定的 matplotlib Figure 上繪製架構圖，回傳 layers 規格。
    dark=True 為暗色背景 (GUI 使用)；匯出給報告的 PNG 維持白底。"""
    layers = build_layers(cfg, num_classes)
    # 文字與箭頭顏色依背景切換
    fg, arrow = ("#e3e5e8", "#949ba4") if dark else ("black", "#555")
    fig.clear()
    ax = fig.add_subplot(111)
    ax.set_axis_off()

    gap = 0.9
    sizes = [_box_size(l) for l in layers]
    # 方塊最高點 (含頂面景深)
    top = max(h / 2 + d for _, h, d in sizes)
    bottom = -max(h / 2 for _, h, _ in sizes)
    x = 0.0
    centers = []
    for i, (layer, (w, h, d)) in enumerate(zip(layers, sizes)):
        _draw_box(ax, x, w, h, d, COLORS[layer["type"]])
        cx = x + (w + d) / 2
        centers.append((x, x + w + d))
        # 名稱與尺寸：上下交錯排列避免重疊
        label = f"{layer['name']}\n{_fmt_shape(layer['shape'])}"
        if layer["params"]:
            label += f"\n{layer['params']:,} 參數"
        if i % 2 == 0:
            ax.text(cx, bottom - 0.35, label, ha="center", va="top", fontsize=7.5, color=fg, zorder=4)
        else:
            ax.text(cx, top + 0.35, label, ha="center", va="bottom", fontsize=7.5, color=fg, zorder=4)
        if layer["detail"] and layer["type"] in ("conv", "pool"):
            ax.text(x + w / 2, 0, layer["detail"].split(",")[0], ha="center", va="center",
                    rotation=90, fontsize=6.5, color="white", zorder=4)
        x += w + d + gap

    # 層間箭頭
    for (_, right), (left, _) in zip(centers, centers[1:]):
        ax.annotate("", xy=(left - 0.05, 0), xytext=(right + 0.05, 0),
                    arrowprops=dict(arrowstyle="->", color=arrow, lw=0.8), zorder=1)

    ax.set_aspect("equal", adjustable="datalim")
    ax.update_datalim([(-0.6, bottom - 2.6), (x - gap + 0.6, top + 2.4)])
    ax.autoscale_view()

    used = list(dict.fromkeys(l["type"] for l in layers))
    handles = [Line2D([0], [0], marker="s", ls="", ms=10, mfc=COLORS[t], mec="#333", label=LEGEND[t])
               for t in used]
    ax.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
              fontsize=8, bbox_to_anchor=(0.5, -0.02), labelcolor=fg)
    n_conv = sum(l["type"] == "conv" for l in layers)
    n_dense = len(cfg.DENSE_UNITS)
    ax.set_title(f"{title}   |   {n_conv} conv layers 卷積層, {n_dense} dense layers 全連接層   |   "
                 f"Total params 總參數: {total_params(layers):,}", fontsize=11, color=fg)
    return layers
