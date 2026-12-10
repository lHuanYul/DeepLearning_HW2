"""
自動下載 Kaggle 資料集並整理成訓練用格式 (下載地址見 address.py)。

    python download/download.py                 # 下載 config.ACTIVE 指定的資料集
    python download/download.py --dataset fruit
    python download/download.py --dataset flowers  # 第二種資料集：花卉 5 類
    python download/download.py --dataset vegetable  # 第三種資料集：蔬菜 15 類
    python download/download.py --force         # 重新下載並重新整理

流程：
    1. (選用) 使用 download/.kaggle/kaggle.json 作為 Kaggle 憑證，公開資料集可略過
    2. kagglehub 下載至 download/dataset/raw/<owner>/<name>
    3. 掃描所有圖片，以「上一層資料夾名稱」作為類別，合併原有分割後
       依 70/20/10 重新切分 → download/dataset/{train,val,test}/<類別>/
       預設以「相似圖片群」為單位切分 (config.SPLIT_METHOD)，避免連續影格造成資料洩漏
"""
import argparse
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

# 讓同資料夾的 config.py (而非 trainning/config.py) 優先被匯入
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as M  # noqa: E402


# ──────────────────────────────── 下載 ────────────────────────────────
def parse_handle(url_or_handle):
    """'https://www.kaggle.com/datasets/owner/name' 或 'owner/name' → 'owner/name'"""
    s = url_or_handle.strip()
    if "://" in s:
        parts = urlparse(s).path.strip("/").split("/")
        if "datasets" in parts:
            parts = parts[parts.index("datasets") + 1:]
        s = "/".join(parts[:2])
    s = s.strip("/")
    if s.count("/") != 1:
        raise ValueError(f"無法解析 Kaggle 資料集：{url_or_handle}")
    return s


def setup_credentials(token_file=M.paths.token):
    """使用官方格式的 .kaggle/kaggle.json ({"username","key"})：
    將 KAGGLE_CONFIG_DIR 指向其所在資料夾，kagglehub / kaggle CLI 皆會自動讀取。"""
    token_file = Path(token_file)
    if not token_file.exists():
        print(f"找不到 {token_file}，以匿名方式下載 (公開資料集可用)。")
        return False
    raw = json.loads(token_file.read_text(encoding="utf-8"))
    if not (raw.get("username") and raw.get("key")):
        raise ValueError(f"kaggle.json 格式錯誤，需包含 username / key：{token_file}")
    os.environ["KAGGLE_CONFIG_DIR"] = str(token_file.parent)
    print(f"使用 Kaggle 憑證：{token_file}")
    return True


def download(url_or_handle, force=False):
    import kagglehub

    handle = parse_handle(url_or_handle)
    dest = M.paths.raw / handle
    if dest.exists() and any(dest.iterdir()) and not force:
        print(f"已存在原始資料，略過下載：{dest}")
        return dest
    if force and dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"下載資料集：{handle}")
    path = kagglehub.dataset_download(handle, output_dir=str(dest), force_download=force)
    print(f"下載完成：{path}")
    return Path(path)


# ──────────────────────────────── 整理 ────────────────────────────────
def collect_images(src, allowed_classes=None):
    """以上一層資料夾名稱為類別，回傳 {類別: [圖片路徑, ...]}。"""
    by_class = defaultdict(list)
    skipped = 0
    for p in Path(src).rglob("*"):
        if not p.is_file() or p.suffix.lower() not in M.IMAGE_EXTS:
            continue
        label = p.parent.name
        if label.lower() in M.SPLIT_DIR_NAMES or p.parent == Path(src):
            # 未分類 (例如沒有標籤的 test 圖片)
            skipped += 1
            continue
        if allowed_classes and label not in allowed_classes:
            continue
        by_class[label].append(p)
    if skipped:
        print(f"略過 {skipped} 張未分類圖片 (所在資料夾非類別名稱)")
    return by_class


def select_classes(by_class):
    classes = {c: sorted(v) for c, v in by_class.items() if len(v) >= M.MIN_PER_CLASS}
    dropped = set(by_class) - set(classes)
    if dropped:
        print(f"捨棄圖片少於 {M.MIN_PER_CLASS} 張的類別：{sorted(dropped)}")
    if M.MAX_CLASSES:
        keep = sorted(classes, key=lambda c: -len(classes[c]))[:M.MAX_CLASSES]
        classes = {c: classes[c] for c in keep}
    return dict(sorted(classes.items()))


# ──────────────────────────────── 避免資料洩漏的切分 ────────────────────────────────
def _features(files):
    """縮圖後攤平成向量 (0~1)，用於計算圖片間的相似度。"""
    import numpy as np
    from PIL import Image
    size = (M.DEDUP_SIZE, M.DEDUP_SIZE)
    return np.stack([np.asarray(Image.open(f).convert("RGB").resize(size), dtype=np.float32).ravel() / 255
                     for f in files])


def _rms_distance(a, b):
    """a (n,d)、b (m,d) 兩兩之間的 RMS 像素差 (n,m)。"""
    import numpy as np
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0) / a.shape[1])


def group_near_duplicates(feats, threshold):
    """距離小於 threshold 的圖片連成同一群 (union-find 連通元件)，回傳每張圖的群編號。"""
    import numpy as np
    n = len(feats)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    dist = _rms_distance(feats, feats)
    for i, j in zip(*np.nonzero(np.triu(dist < threshold, k=1))):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [remap[r] for r in roots]


def split_by_groups(groups, ratio, rng):
    """以群為單位分配：大群先分，每次放進「距離目標張數最缺」的集合。回傳三個索引 list。"""
    members = defaultdict(list)
    for idx, g in enumerate(groups):
        members[g].append(idx)
    order = list(members.values())
    rng.shuffle(order)
    order.sort(key=len, reverse=True)
    n = len(groups)
    targets = [n * r for r in ratio]
    parts = [[], [], []]
    for grp in order:
        k = max(range(3), key=lambda i: targets[i] - len(parts[i]))
        parts[k].extend(grp)
    return parts


def _group_split_adaptive(feats, rng, min_fraction=0.5):
    """依 DEDUP_THRESHOLD 分群切分；若群太少導致某集合張數不到目標的 min_fraction，
    逐步降低門檻 (最低為原本的 1/4) 再試。回傳 (parts, 使用的門檻, 群數)；全部失敗回傳 (None, None, 0)。"""
    n = len(feats)
    th = M.DEDUP_THRESHOLD
    while th >= M.DEDUP_THRESHOLD / 4 - 1e-9:
        groups = group_near_duplicates(feats, th)
        parts = split_by_groups(groups, M.SPLIT_RATIO, rng)
        if all(len(p) >= min_fraction * n * r for p, r in zip(parts, M.SPLIT_RATIO)):
            return parts, th, len(set(groups))
        th *= 0.8
    return None, None, 0


def split_random(n, ratio, rng):
    idx = list(range(n))
    rng.shuffle(idx)
    n_train, n_val = round(n * ratio[0]), round(n * ratio[1])
    return [idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]]


def subsample(parts, max_total, rng):
    """每類總數超過 max_total 時，各集合依 SPLIT_RATIO 比例在「集合內」隨機抽樣 (不影響切分的獨立性)。"""
    if not max_total or sum(map(len, parts)) <= max_total:
        return parts
    out = []
    for part, r in zip(parts, M.SPLIT_RATIO):
        k = min(len(part), max(1, round(max_total * r)))
        out.append(rng.sample(part, k))
    return out


def _place(src, dst):
    """同磁碟優先用硬連結 (不佔額外空間)，失敗再複製。"""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def organize(src, dst=M.paths.dataset, allowed_classes=None, max_per_class=M.MAX_PER_CLASS, name=None):
    import numpy as np

    by_class = select_classes(collect_images(src, allowed_classes))
    if not by_class:
        raise RuntimeError(f"在 {src} 找不到已分類的圖片")
    rng = random.Random(M.SEED)
    method = M.SPLIT_METHOD
    print(f"切分方式：{method}" + (f" (相似門檻 {M.DEDUP_THRESHOLD})" if method == "group" else ""))

    names = ("train", "val", "test")
    # 只清除舊的切分結果，保留同資料夾下的 raw/ 原始下載
    for n in names:
        if (dst / n).exists():
            shutil.rmtree(dst / n)
    counts = {n: {} for n in names}
    n_groups, leak_val, leak_test = {}, [], []
    for c, files in by_class.items():
        feats = _features(files)
        if method == "group":
            parts, th, n_groups[c] = _group_split_adaptive(feats, rng)
            if parts is None:
                print(f"⚠ {c}: 無法以相似群切分，改用隨機切分")
                parts = split_random(len(files), M.SPLIT_RATIO, rng)
            elif th < M.DEDUP_THRESHOLD:
                print(f"  {c}: 門檻 {M.DEDUP_THRESHOLD} 群數不足，自動降為 {th:.3f} ({n_groups[c]} 群)")
        else:
            parts = split_random(len(files), M.SPLIT_RATIO, rng)
        parts = subsample(parts, max_per_class, rng)

        # 洩漏檢查：驗證 / 測試圖與「最相似訓練圖」的距離 (越接近 0 代表越像重複圖)
        tr = feats[parts[0]]
        leak_val.append(float(np.median(_rms_distance(feats[parts[1]], tr).min(1))))
        leak_test.append(float(np.median(_rms_distance(feats[parts[2]], tr).min(1))))

        for split, part in zip(names, parts):
            out = dst / split / c
            out.mkdir(parents=True, exist_ok=True)
            for i, idx in enumerate(sorted(part)):
                f = files[idx]
                # 重新命名避免不同來源檔名衝突
                _place(f, out / f"{i:05d}{f.suffix.lower()}")
            counts[split][c] = len(part)

    info = {
        "dataset": name,
        "source": str(src),
        "max_per_class": max_per_class,
        "split_method": method,
        "dedup_threshold": M.DEDUP_THRESHOLD if method == "group" else None,
        "classes": list(by_class),
        "num_classes": len(by_class),
        "total": sum(sum(v.values()) for v in counts.values()),
        "split": {k: sum(v.values()) for k, v in counts.items()},
        "leak_check": {
            "val_to_train_rms_median": round(float(np.mean(leak_val)), 4),
            "test_to_train_rms_median": round(float(np.mean(leak_test)), 4),
            "test_to_train_rms_min_class": round(float(np.min(leak_test)), 4),
        },
        "per_class": {c: {**{s: counts[s][c] for s in names}, **({"groups": n_groups[c]} if c in n_groups else {})}
                      for c in by_class},
    }
    M.paths.info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def report(info):
    print("\n" + "=" * 60)
    print(f"整理完成 → {M.paths.dataset}" + (f"  (資料集 {info['dataset']})" if info.get("dataset") else ""))
    print(f"類別數 {info['num_classes']}，總張數 {info['total']}")
    s = info["split"]
    print(f"訓練 {s['train']} / 驗證 {s['val']} / 測試 {s['test']}")
    for c, v in info["per_class"].items():
        g = f"  ({v['groups']} 群)" if "groups" in v else ""
        print(f"  {c:<24} 訓練 train {v['train']:>5}  驗證 val {v['val']:>5}  測試 test {v['test']:>5}{g}")
    lk = info["leak_check"]
    print(f"洩漏檢查 (與最相似訓練圖的 RMS 距離中位數，越大越獨立；同一張重複圖約 0.01)：")
    print(f"  驗證 {lk['val_to_train_rms_median']:.3f} / 測試 {lk['test_to_train_rms_median']:.3f}"
          f" (最低類別 {lk['test_to_train_rms_min_class']:.3f})")
    ok = True
    if info["num_classes"] < M.REQUIRE_MIN_CLASSES:
        print(f"⚠ 類別數少於作業要求的 {M.REQUIRE_MIN_CLASSES} 類")
        ok = False
    if info["total"] < M.REQUIRE_MIN_IMAGES:
        print(f"⚠ 總張數少於作業要求的 {M.REQUIRE_MIN_IMAGES} 張")
        ok = False
    if ok:
        print(f"✔ 符合作業要求 (≥{M.REQUIRE_MIN_CLASSES} 類、≥{M.REQUIRE_MIN_IMAGES} 張)")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="下載並整理 Kaggle 資料集")
    parser.add_argument("--dataset", default=M.ACTIVE, choices=list(M.DATASETS),
                        help=f"資料集名稱 (預設 {M.ACTIVE})")
    parser.add_argument("--force", action="store_true", help="重新下載")
    args = parser.parse_args()

    ds = M.get_dataset(args.dataset)
    setup_credentials()
    raw = download(ds.url, force=args.force)
    info = organize(raw, allowed_classes=ds.classes,
                    max_per_class=getattr(ds, "max_per_class", M.MAX_PER_CLASS), name=args.dataset)
    report(info)


if __name__ == "__main__":
    main()
