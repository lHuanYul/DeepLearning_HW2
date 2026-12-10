"""
依序對多個資料集執行「整理資料 → 完整訓練流程」，並產生跨資料集比較表。

    python trainning/run_datasets.py                        # fruit、flowers、vegetable 全部
    python trainning/run_datasets.py --datasets flowers vegetable
    python trainning/run_datasets.py --no-compare           # 只跑主訓練，不跑比較實驗

三個資料集使用完全相同的設定 (每類 400 張、70/20/10 分群切分、64x64、同一個模型與超參數、同一個亂數種子)，
差別只在資料本身，因此準確率的差異反映的是資料集的難度。
每個資料集的完整輸出會移到 outputs/<資料集>/ 分類存放，最後在 outputs/ 最上層產生：
    延伸3_資料集比較表.csv / .png        各資料集的主訓練結果、訓練時間、洩漏檢查
    延伸3_資料集比較實驗表.csv / .png    比較實驗 (3-1 ~ 3-3) 每個設定在各資料集的測試準確率
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HW2_SHOW_PLOTS", "0")
os.environ.setdefault("MPLBACKEND", "Agg")

import config as cfg  # noqa: E402
import visualize as viz  # noqa: E402

ROOT = cfg.ROOT_DIR
DOWNLOAD_SCRIPT = ROOT / "download" / "download.py"
TRAIN_SCRIPT = ROOT / "trainning" / "main.py"
DATASET_INFO = cfg.DATA_DIR / "dataset_info.json"
SUMMARY_PREFIX = "延伸3_"


def _dataset_names():
    sys.path.insert(0, str(ROOT / "download"))
    import address
    return list(address.DATASETS)


def run(cmd, env=None):
    print("\n> " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, env={**os.environ, **(env or {})}, check=True)


def archive(name):
    """把 outputs/ 最上層的檔案 (本次結果) 移到 outputs/<name>/，最上層只留跨資料集比較表。"""
    dst = cfg.OUTPUT_DIR / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in cfg.OUTPUT_DIR.iterdir():
        if p.is_file() and not p.name.startswith(SUMMARY_PREFIX):
            shutil.move(p, dst / p.name)
    shutil.copy2(DATASET_INFO, dst / "dataset_info.json")


def _read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summarize(names):
    headers = ["資料集", "類別數", "訓練 / 驗證 / 測試", "隨機猜測準確率", "Test Acc 測試準確率", "Macro F1",
               "最佳 Val Acc", "Epochs 回合數", f"達 {cfg.CONVERGE_ACC:.0%} 的 epoch", "主訓練時間(s)",
               "全部流程(分)", "洩漏檢查 RMS"]
    rows, exp = [], {}
    for name in names:
        d = cfg.OUTPUT_DIR / name
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        info = json.loads((d / "dataset_info.json").read_text(encoding="utf-8"))
        k = m["num_classes"]
        rows.append([name, k, " / ".join(f"{x:,}" for x in m["split"]), f"{1 / k:.4f}",
                     f"{m['test_acc']:.4f}", f"{m['macro_f1']:.4f}", f"{m['best_val_acc']:.4f}",
                     m["epochs_run"], m["converge_epoch"], m["train_time_s"], f"{m['total_time_s'] / 60:.1f}",
                     f"{info['leak_check']['test_to_train_rms_median']:.3f}"])
        # 比較實驗：每個設定的測試準確率
        for group, key in (("損失函數", "loss_table"), ("學習法則", "optimizer_table"), ("架構", "arch_table")):
            for r in _read_csv(d / f"{cfg.OUTPUT_NAMES[key]}.csv"):
                exp.setdefault((group, r["設定"]), {})[name] = r["Test Acc 測試準確率"]

    title = "不同資料集比較 (相同模型、超參數、每類 400 張)"
    _save(rows, headers, title, f"{SUMMARY_PREFIX}資料集比較表")
    if exp:
        exp_rows = [[g, s, *(v.get(n, "-") for n in names)] for (g, s), v in exp.items()]
        _save(exp_rows, ["比較項目", "設定", *(f"{n} Test Acc" for n in names)],
              f"比較實驗在各資料集的測試準確率 (每組 {cfg.COMPARE_EPOCHS} epochs)",
              f"{SUMMARY_PREFIX}資料集比較實驗表")


def _save(rows, headers, title, name):
    with open(cfg.OUTPUT_DIR / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([headers, *rows])
    viz.show_table(rows, headers, title, f"{name}.png")
    print(f"\n{title}\n" + " | ".join(headers))
    for r in rows:
        print(" | ".join(map(str, r)))


def main():
    all_names = _dataset_names()
    parser = argparse.ArgumentParser(description="依序訓練多個資料集並產生比較表")
    parser.add_argument("--datasets", nargs="+", default=all_names, choices=all_names)
    parser.add_argument("--no-compare", action="store_true", help="不執行比較實驗 (3-1 ~ 3-3、多種子)")
    parser.add_argument("--summary-only", action="store_true", help="不訓練，只用 outputs/<資料集>/ 重新產生比較表")
    args = parser.parse_args()

    if not args.summary_only:
        env = {"HW2_RUN_COMPARISON": "0" if args.no_compare else "1"}
        for name in args.datasets:
            t = time.time()
            run([sys.executable, "-u", DOWNLOAD_SCRIPT, "--dataset", name])
            run([sys.executable, "-u", TRAIN_SCRIPT], env)
            archive(name)
            print(f"\n=== {name} 完成，耗時 {(time.time() - t) / 60:.1f} 分鐘 ===", flush=True)
    summarize([n for n in args.datasets if (cfg.OUTPUT_DIR / n / "metrics.json").exists()])


if __name__ == "__main__":
    main()
