"""
HW2 主視窗 (tkinter，Python 內建，未安裝任何套件也能開啟)
分頁：
    1. 套件安裝：列出 requirements.txt 套件狀態，一鍵安裝未安裝的套件
    2. 模型訓練：啟動 / 停止 trainning/main.py，即時顯示輸出
    3. 模型架構：依 config.py 即時繪製網路架構圖與各層參數表
    4. 結果檢視：瀏覽 outputs/ 中的圖表與報告
"""
import ctypes
import importlib.util
import math
import os
import sys
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from . import installer
from .runner import ProcessRunner

ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = ROOT / "trainning" / "main.py"
DOWNLOAD_SCRIPT = ROOT / "download" / "download.py"
DATASET_INFO = ROOT / "download" / "dataset" / "dataset_info.json"
ADDRESS_FILE = ROOT / "download" / "address.py"
CONFIG_FILE = ROOT / "trainning" / "config.py"
ARCH_FILE = ROOT / "trainning" / "arch_diagram.py"
OUTPUT_DIR = ROOT / "outputs"
POLL_MS = 100

# 暗色主題配色
C = {
    "bg": "#1e1f22",        # 視窗底色
    "surface": "#2b2d31",   # 按鈕、分頁、表頭
    "field": "#141517",     # 輸入框、表格、文字區
    "border": "#3f4248",
    "hover": "#383a40",
    "select": "#2f5fa8",    # 選取列
    "accent": "#4c8bf5",
    "fg": "#e3e5e8",        # 主要文字
    "muted": "#949ba4",     # 次要文字
    "disabled": "#5c6169",
    "ok": "#3fb950",
    "err": "#f85149",
}
# 訓練分頁的運算裝置選項 → trainning/config.py 的 DEVICE (經由環境變數 HW2_DEVICE)
DEVICES = {"自動": "auto", "CPU": "cpu", "GPU": "cuda"}


class DarkScrolledText(ScrolledText):
    """ScrolledText 的捲軸是 Windows 原生元件無法變色，換成可套用暗色主題的 ttk 捲軸。"""

    def __init__(self, master=None, **kw):
        kw.setdefault("bg", C["field"])
        kw.setdefault("fg", C["fg"])
        kw.setdefault("insertbackground", C["fg"])
        kw.setdefault("relief", "flat")
        kw.setdefault("highlightthickness", 0)
        super().__init__(master, **kw)
        self.frame.configure(bg=C["field"])
        self.vbar.destroy()
        self.vbar = ttk.Scrollbar(self.frame, orient="vertical", command=self.yview)
        # ScrolledText 的 str() 會回傳外框路徑，所以用 self._w 指定文字區本身
        self.vbar.pack(side="right", fill="y", before=self._w)
        self.configure(yscrollcommand=self.vbar.set)


def _make_log(parent):
    return DarkScrolledText(parent, height=12, font=("Consolas", 9), state="disabled")


def _append(log, text):
    log.configure(state="normal")
    log.insert("end", text)
    log.see("end")
    log.configure(state="disabled")


def _clear(log):
    log.configure(state="normal")
    log.delete("1.0", "end")
    log.configure(state="disabled")


def _open(path):
    if os.name == "nt":
        os.startfile(path)
    else:
        messagebox.showinfo("路徑", str(path))


# ──────────────────────────────── 分頁 1：套件安裝 ────────────────────────────────
class PackageTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=10)
        self.app = app
        self.runner = ProcessRunner()
        self.missing = []

        top = ttk.Frame(self)
        top.pack(fill="x")
        self.summary = ttk.Label(top, font=("", 11, "bold"))
        self.summary.pack(side="left")
        self.btn_all = ttk.Button(top, text="全部安裝 / 更新 (-r)", command=self.install_all)
        self.btn_all.pack(side="right", padx=4)
        self.btn_install = ttk.Button(top, text="一鍵安裝未安裝套件", command=self.install_missing)
        self.btn_install.pack(side="right", padx=4)
        self.btn_refresh = ttk.Button(top, text="重新檢查", command=self.refresh)
        self.btn_refresh.pack(side="right", padx=4)

        # PyTorch CPU / GPU 版選擇
        box = ttk.LabelFrame(self, text="PyTorch 版本", padding=8)
        box.pack(fill="x", pady=(8, 0))
        self.gpu_name, self.gpu_cuda = installer.detect_gpu()
        gpu_text = (f"偵測到 GPU：{self.gpu_name} (驅動支援 CUDA {self.gpu_cuda or '?'})" if self.gpu_name
                    else "未偵測到 NVIDIA GPU，建議使用 CPU 版")
        self.torch_info = ttk.Label(box)
        self.torch_info.pack(anchor="w")
        ttk.Label(box, text=gpu_text, foreground=C["muted"]).pack(anchor="w", pady=(2, 6))
        row = ttk.Frame(box)
        row.pack(fill="x")
        _, current = installer.torch_build()
        # 預設：已安裝的版本；未安裝時有 GPU 選 GPU 版，否則 CPU 版
        self.var_build = tk.StringVar(value=current or ("gpu" if self.gpu_name else "cpu"))
        for key, (label, _url) in installer.TORCH_BUILDS.items():
            ttk.Radiobutton(row, text=label, value=key, variable=self.var_build,
                            command=self._update_buttons).pack(side="left", padx=(0, 16))
        self.btn_switch = ttk.Button(row, text="切換為所選版本", command=self.switch_torch)
        self.btn_switch.pack(side="left")
        ttk.Label(row, text="(一鍵安裝時，torch / torchvision 也會安裝所選版本)",
                  foreground=C["muted"]).pack(side="left", padx=10)

        cols = ("name", "spec", "version", "status")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=8)
        for c, title, w in zip(cols, ("套件", "需求", "已安裝版本", "狀態"), (160, 200, 140, 100)):
            self.tree.heading(c, text=title)
            self.tree.column(c, width=app.px(w), anchor="w" if c != "status" else "center")
        self.tree.tag_configure("ok", foreground=C["ok"])
        self.tree.tag_configure("missing", foreground=C["err"])
        self.tree.pack(fill="x", pady=8)

        ttk.Label(self, text="安裝輸出：").pack(anchor="w")
        self.log = _make_log(self)
        self.log.pack(fill="both", expand=True)

        ttk.Label(self, text=f"Python：{sys.executable}", foreground=C["muted"]).pack(anchor="w", pady=(6, 0))
        self.refresh()

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        pkgs = installer.check_packages()
        self.missing = [p for p in pkgs if not p.installed]
        for p in pkgs:
            self.tree.insert("", "end", tags=("ok" if p.installed else "missing",),
                             values=(p.name, p.spec, p.version or "-",
                                     "✔ 已安裝" if p.installed else "✘ 未安裝"))
        if not pkgs:
            self.summary.configure(text="找不到 requirements.txt 或內容為空", foreground=C["err"])
        elif self.missing:
            names = ", ".join(p.name for p in self.missing)
            self.summary.configure(text=f"未安裝 {len(self.missing)} 個：{names}", foreground=C["err"])
        else:
            self.summary.configure(text=f"全部 {len(pkgs)} 個套件皆已安裝", foreground=C["ok"])
        version, build = installer.torch_build()
        if version is None:
            self.torch_info.configure(text="目前：尚未安裝 PyTorch", foreground=C["err"])
        else:
            label = installer.TORCH_BUILDS[build][0]
            self.torch_info.configure(text=f"目前：torch {version} ({label})", foreground=C["ok"])
        self._update_buttons()
        self.app.on_packages_changed(not self.missing)

    def _update_buttons(self):
        busy = self.runner.running
        self.btn_install.configure(state="disabled" if busy or not self.missing else "normal")
        self.btn_all.configure(state="disabled" if busy else "normal")
        self.btn_refresh.configure(state="disabled" if busy else "normal")
        # 已是所選版本時不需切換
        _, current = installer.torch_build()
        same = current == self.var_build.get()
        self.btn_switch.configure(state="disabled" if busy or same else "normal")

    def install_missing(self):
        self._run(installer.install_command([p.spec for p in self.missing], build=self.var_build.get()))

    def install_all(self):
        self._run(installer.install_all_command(build=self.var_build.get()))

    def switch_torch(self):
        build = self.var_build.get()
        label = installer.TORCH_BUILDS[build][0]
        if build == "gpu" and not self.gpu_name:
            if not messagebox.askyesno("PyTorch 版本", "未偵測到 NVIDIA GPU，GPU 版將無法使用 GPU。仍要安裝嗎？"):
                return
        if self.app.train.runner.running:
            messagebox.showwarning("PyTorch 版本", "訓練進行中，請先停止訓練再切換。")
            return
        if messagebox.askyesno("PyTorch 版本", f"將移除目前的 torch / torchvision 並安裝 {label}。\n"
                                             "GPU 版下載約 3 GB，需要數分鐘。是否繼續？"):
            self._run(installer.switch_torch_command(build))

    def _run(self, cmd):
        _clear(self.log)
        _append(self.log, "> " + " ".join(cmd) + "\n\n")
        self.runner.start(cmd, cwd=ROOT)
        self._update_buttons()
        self.app.set_status("套件安裝中...")
        self._poll()

    def _poll(self):
        for kind, data in self.runner.drain():
            if kind == "line":
                _append(self.log, data)
            else:
                ok = data == 0
                _append(self.log, f"\n{'安裝完成' if ok else f'安裝失敗 (exit code {data})'}\n")
                self.app.set_status("安裝完成" if ok else "安裝失敗")
                self.refresh()
                return
        self.after(POLL_MS, self._poll)


# ──────────────────────────────── 分頁 2：模型訓練 ────────────────────────────────
class TrainTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=10)
        self.app = app
        self.runner = ProcessRunner()
        self.ready = False
        # "download" / "train"
        self.task = None

        opts = ttk.LabelFrame(self, text="選項", padding=8)
        opts.pack(fill="x")
        self.var_compare = tk.BooleanVar(value=True)
        self.var_show = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="執行比較實驗 (損失函數 / 優化器 / 架構)",
                        variable=self.var_compare).pack(side="left", padx=4)
        ttk.Checkbutton(opts, text="彈出圖表視窗 (需手動關閉才會繼續)",
                        variable=self.var_show).pack(side="left", padx=12)
        # 運算裝置：自動 = 有可用 GPU 就用 GPU (需安裝 GPU 版 PyTorch)
        ttk.Label(opts, text="運算裝置：").pack(side="left", padx=(12, 0))
        self.var_device = tk.StringVar(value="自動")
        ttk.Combobox(opts, textvariable=self.var_device, values=list(DEVICES), state="readonly",
                     width=6).pack(side="left")
        ttk.Button(opts, text="開啟設定檔 config.py", command=self.open_config).pack(side="right")

        btns = ttk.Frame(self)
        btns.pack(fill="x", pady=8)
        # 資料集清單來自 download/address.py；下拉選單顯示「名稱 - 說明」
        self.datasets = self._load_datasets()
        self.var_dataset = tk.StringVar(value=next(
            (label for label, key in self.datasets.items() if key == self._active_dataset), ""))
        ttk.Combobox(btns, textvariable=self.var_dataset, values=list(self.datasets), state="readonly",
                     width=36).pack(side="left", padx=(0, 6))
        self.btn_download = ttk.Button(btns, text="⬇ 下載資料集", command=self.download)
        self.btn_download.pack(side="left", padx=(0, 6))
        self.btn_start = ttk.Button(btns, text="▶ 開始訓練", command=self.start)
        self.btn_start.pack(side="left")
        self.btn_stop = ttk.Button(btns, text="■ 停止", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        self.hint = ttk.Label(btns, foreground=C["err"])
        self.hint.pack(side="left", padx=10)

        self.log = _make_log(self)
        self.log.pack(fill="both", expand=True)

    def set_ready(self, ready):
        self.ready = ready
        self._update_hint()
        self._update_buttons()

    def _update_hint(self):
        if not self.ready:
            text = "尚有套件未安裝，請先至「套件安裝」分頁安裝"
        elif not DATASET_INFO.exists():
            text = "尚未下載資料集，請先按「下載資料集」"
        else:
            import json
            info = json.loads(DATASET_INFO.read_text(encoding="utf-8"))
            name = f"{info['dataset']}，" if info.get("dataset") else ""
            text = f"資料集：{name}{info['num_classes']} 類、{info['total']} 張"
        self.hint.configure(text=text, foreground=C["ok"] if "資料集：" in text else C["err"])

    def _update_buttons(self):
        busy = self.runner.running
        can_train = self.ready and not busy and DATASET_INFO.exists()
        self.btn_start.configure(state="normal" if can_train else "disabled")
        self.btn_download.configure(state="normal" if self.ready and not busy else "disabled")
        self.btn_stop.configure(state="normal" if busy else "disabled")

    def _load_datasets(self):
        """讀取 address.py 的 DATASETS，回傳 {顯示文字: 資料集名稱}。"""
        try:
            mod = _load_module("hw2_address", ADDRESS_FILE)
        except Exception:
            self._active_dataset = None
            return {}
        self._active_dataset = mod.ACTIVE
        return {f"{k} - {getattr(v, 'note', '')}".rstrip(" -"): k for k, v in mod.DATASETS.items()}

    def download(self):
        cmd = [sys.executable, "-u", str(DOWNLOAD_SCRIPT)]
        key = self.datasets.get(self.var_dataset.get())
        if key:
            cmd += ["--dataset", key]
        self._launch("download", cmd, {}, f"下載資料集 {key or ''} 中...")

    def open_config(self):
        _open(CONFIG_FILE)

    def start(self):
        env = {
            "HW2_RUN_COMPARISON": "1" if self.var_compare.get() else "0",
            "HW2_SHOW_PLOTS": "1" if self.var_show.get() else "0",
            "HW2_DEVICE": DEVICES[self.var_device.get()],
        }
        if not self.var_show.get():
            env["MPLBACKEND"] = "Agg"
        self._launch("train", [sys.executable, "-u", str(TRAIN_SCRIPT)], env, "訓練中...")

    def _launch(self, task, cmd, env, status):
        self.task = task
        _clear(self.log)
        _append(self.log, "> " + " ".join(cmd) + "\n\n")
        self.runner.start(cmd, cwd=ROOT, env=env)
        self._update_buttons()
        self.app.set_status(status)
        self._poll()

    def stop(self):
        self.runner.stop()

    def _poll(self):
        for kind, data in self.runner.drain():
            if kind == "line":
                _append(self.log, data)
            else:
                name = "下載" if self.task == "download" else "訓練"
                msg = f"{name}完成" if data == 0 else f"{name}結束 (exit code {data})"
                _append(self.log, f"\n{msg}\n")
                self.app.set_status(msg)
                self._update_hint()
                self._update_buttons()
                # 類別數可能改變，重新繪製架構圖
                if self.task == "download":
                    self.app.arch.reset_classes()
                else:
                    self.app.results.refresh()
                return
        self.after(POLL_MS, self._poll)


# ──────────────────────────────── 分頁 3：模型架構 ────────────────────────────────
def _load_module(name, path):
    """每次重新從檔案載入模組，讓修改 config.py 後按「重新載入」即可生效。"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _detect_num_classes(cfg, default=5):
    """由資料集資料夾推算類別數，找不到資料時使用預設值。"""
    root = Path(cfg.DATA_DIR)
    base = root / "train" if (root / "train").is_dir() else root
    if base.is_dir():
        n = sum(1 for d in base.iterdir() if d.is_dir())
        if n:
            return n
    return default


class ArchTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=10)
        self.app = app
        self.figure = self.canvas = None

        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.btn_reload = ttk.Button(bar, text="⟳ 重新載入 config.py", command=self.reload)
        self.btn_reload.pack(side="left")
        ttk.Button(bar, text="開啟設定檔", command=lambda: _open(CONFIG_FILE)).pack(side="left", padx=6)
        ttk.Label(bar, text="類別數：").pack(side="left", padx=(16, 0))
        self.var_classes = tk.IntVar(value=5)
        ttk.Spinbox(bar, from_=2, to=1000, width=6, textvariable=self.var_classes,
                    command=self.reload).pack(side="left")
        self.btn_save = ttk.Button(bar, text="匯出 PNG 至 outputs", command=self.save_png, state="disabled")
        self.btn_save.pack(side="right")
        self.info = ttk.Label(bar, font=("", 10, "bold"))
        self.info.pack(side="left", padx=16)

        paned = ttk.PanedWindow(self, orient="vertical")
        paned.pack(fill="both", expand=True, pady=(8, 0))
        self.fig_frame = ttk.Frame(paned)
        table_frame = ttk.Frame(paned)
        paned.add(self.fig_frame, weight=3)
        paned.add(table_frame, weight=2)

        cols = ("idx", "name", "shape", "detail", "params")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings")
        for c, title, w, anchor in zip(cols, ("#", "層", "輸出尺寸", "說明", "參數數"),
                                       (40, 130, 130, 330, 110), ("e", "w", "w", "w", "e")):
            self.tree.heading(c, text=title)
            self.tree.column(c, width=app.px(w), anchor=anchor, stretch=c == "detail")
        sb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        self.msg = ttk.Label(self.fig_frame, foreground=C["err"])
        self._class_initialized = False

    def reload(self):
        try:
            cfg = _load_module("hw2_config", CONFIG_FILE)
            # 需要 matplotlib
            arch = _load_module("hw2_arch_diagram", ARCH_FILE)
        except ImportError as e:
            self._show_msg(f"無法繪製架構圖：{e}\n請先至「套件安裝」分頁安裝套件。")
            return
        # config.py 語法錯誤等
        except Exception as e:
            self._show_msg(f"讀取 config.py 失敗：{type(e).__name__}: {e}")
            return

        if not self._class_initialized:
            self.var_classes.set(_detect_num_classes(cfg))
            self._class_initialized = True
        try:
            num_classes = max(2, int(self.var_classes.get()))
        except (tk.TclError, ValueError):
            num_classes = 5

        self._ensure_canvas()
        layers = arch.draw(self.figure, cfg, num_classes, dark=True)
        self.figure.tight_layout()
        self.canvas.draw_idle()
        self._arch, self._cfg, self._num_classes = arch, cfg, num_classes

        self.tree.delete(*self.tree.get_children())
        for i, l in enumerate(layers, 1):
            self.tree.insert("", "end", values=(i, l["name"], "x".join(map(str, l["shape"])),
                                                l["detail"], f"{l['params']:,}"))
        total = arch.total_params(layers)
        self.tree.insert("", "end", values=("", "Total", "", "", f"{total:,}"))
        self.info.configure(text=f"總參數 {total:,}")
        self.btn_save.configure(state="normal")

    def reset_classes(self):
        self._class_initialized = False
        self.reload()

    def _ensure_canvas(self):
        if self.canvas is not None:
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        self.msg.pack_forget()
        self.figure = Figure(figsize=(10, 4), dpi=100, facecolor=C["bg"])
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.fig_frame)
        toolbar = NavigationToolbar2Tk(self.canvas, self.fig_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        # 視窗縮放時重新排版
        self.canvas.mpl_connect("resize_event", lambda e: (self.figure.tight_layout(), self.canvas.draw_idle()))

    def _show_msg(self, text):
        self.msg.configure(text=text)
        if self.canvas is None:
            self.msg.pack(pady=20)
        else:
            messagebox.showerror("模型架構", text)

    def save_png(self):
        from matplotlib.figure import Figure
        layers = self._arch.build_layers(self._cfg, self._num_classes)
        fig = Figure(figsize=self._arch.figure_size(layers))
        self._arch.draw(fig, self._cfg, self._num_classes)
        fig.tight_layout()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / self._cfg.OUTPUT_NAMES["architecture"]
        fig.savefig(path, dpi=150)
        self.app.set_status(f"已儲存 {path}")
        self.app.results.refresh()


# ──────────────────────────────── 分頁 4：結果檢視 ────────────────────────────────
class ResultTab(ttk.Frame):
    EXTS = (".png", ".jpg", ".txt", ".csv")

    def __init__(self, master, app):
        super().__init__(master, padding=10)
        self.app = app
        # 保留參照，避免圖片被回收
        self._img = None

        left = ttk.Frame(self)
        left.pack(side="left", fill="y")
        ttk.Button(left, text="重新整理", command=self.refresh).pack(fill="x")
        ttk.Button(left, text="開啟資料夾", command=self.open_folder).pack(fill="x", pady=4)
        self.listbox = tk.Listbox(left, width=42, activestyle="none", relief="flat", highlightthickness=0)
        self.listbox.pack(fill="y", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        self.view = ttk.Frame(self)
        self.view.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self.canvas = tk.Canvas(self.view, bg=C["field"], highlightthickness=0)
        self.text = DarkScrolledText(self.view, font=("Consolas", 10), state="disabled")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.on_select())
        self.refresh()

    def refresh(self):
        self.listbox.delete(0, "end")
        # 先列 outputs/ 最上層 (最近一次訓練、跨資料集比較表)，再列 outputs/<資料集>/ 子資料夾
        top = sorted(p for p in OUTPUT_DIR.glob("*") if p.suffix.lower() in self.EXTS) \
            if OUTPUT_DIR.exists() else []
        sub = sorted((p for p in OUTPUT_DIR.glob("*/*") if p.suffix.lower() in self.EXTS),
                     key=lambda p: (p.parent.name, p.name)) if OUTPUT_DIR.exists() else []
        self.files = top + sub
        for p in self.files:
            self.listbox.insert("end", p.relative_to(OUTPUT_DIR).as_posix())
        if not self.files:
            self.listbox.insert("end", "(尚無輸出，請先訓練)")

    def open_folder(self):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(OUTPUT_DIR)

    def on_select(self, _event=None):
        sel = self.listbox.curselection()
        if not sel or not self.files:
            return
        path = self.files[sel[0]]
        if path.suffix.lower() in (".png", ".jpg"):
            self._show_image(path)
        else:
            self._show_text(path)

    def _show_text(self, path):
        self.canvas.pack_forget()
        self.text.pack(fill="both", expand=True)
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", path.read_text(encoding="utf-8-sig", errors="replace"))
        self.text.configure(state="disabled")

    def _show_image(self, path):
        self.text.pack_forget()
        self.canvas.pack(fill="both", expand=True)
        self.update_idletasks()
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        # 有 Pillow 時可平滑縮放
        try:
            from PIL import Image, ImageTk
            img = Image.open(path)
            img.thumbnail((cw, ch), Image.LANCZOS)
            self._img = ImageTk.PhotoImage(img)
        # 沒有 Pillow 時用 tk 內建 (只能整數倍縮小)
        except ImportError:
            img = tk.PhotoImage(file=str(path))
            factor = max(1, math.ceil(max(img.width() / cw, img.height() / ch)))
            self._img = img.subsample(factor)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._img, anchor="center")


# ──────────────────────────────── 主視窗 ────────────────────────────────
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("HW2 - CNN 物件分類")
        # 相對 100% 縮放的倍率 (150% → 1.5)
        self.scale = self.winfo_fpixels("1i") / 96
        self.geometry(f"{self.px(1100)}x{self.px(760)}")
        self.minsize(self.px(820), self.px(580))
        self._setup_style()
        self.configure(bg=C["bg"])
        self.after(0, self._dark_title_bar)

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=6, pady=6)
        # 先建立訓練與結果分頁，套件分頁初始化時會通知訓練分頁是否可執行
        self.train = TrainTab(nb, self)
        self.results = ResultTab(nb, self)
        self.arch = ArchTab(nb, self)
        self.packages = PackageTab(nb, self)
        nb.add(self.packages, text="  套件安裝  ")
        nb.add(self.train, text="  模型訓練  ")
        nb.add(self.arch, text="  模型架構  ")
        nb.add(self.results, text="  結果檢視  ")
        if not self.packages.missing:
            nb.select(self.train)

        self.status = ttk.Label(self, text="就緒", style="Status.TLabel", anchor="w", padding=(8, 3))
        self.status.pack(fill="x", side="bottom")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def px(self, value):
        """將以 100% 縮放設計的像素值換算為目前螢幕的實際像素。"""
        return int(value * self.scale)

    def _setup_style(self):
        style = ttk.Style(self)
        # clam 主題的顏色可完全自訂 (vista 為 Windows 原生外觀，無法改成暗色)
        style.theme_use("clam")
        # 使用清晰的微軟正黑體 UI 字型
        if os.name == "nt":
            for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
                tkfont.nametofont(name).configure(family="Microsoft JhengHei UI", size=10)
        line = tkfont.nametofont("TkDefaultFont").metrics("linespace")

        # 傳統 tk 元件 (Listbox、Text、matplotlib 工具列) 的預設顏色，需在建立元件前設定
        for key, value in (("*Background", C["bg"]), ("*Foreground", C["fg"]),
                           ("*activeBackground", C["hover"]), ("*activeForeground", C["fg"]),
                           ("*selectBackground", C["select"]), ("*selectForeground", C["fg"]),
                           ("*highlightBackground", C["bg"]), ("*troughColor", C["field"]),
                           ("*selectColor", C["field"]), ("*Listbox.background", C["field"]),
                           ("*TCombobox*Listbox.background", C["field"]),
                           ("*TCombobox*Listbox.foreground", C["fg"]),
                           ("*TCombobox*Listbox.selectBackground", C["select"])):
            self.option_add(key, value)

        # 所有 ttk 元件的共同設定
        style.configure(".", background=C["bg"], foreground=C["fg"], fieldbackground=C["field"],
                        bordercolor=C["border"], lightcolor=C["bg"], darkcolor=C["bg"],
                        troughcolor=C["field"], selectbackground=C["select"], selectforeground=C["fg"],
                        insertcolor=C["fg"], arrowcolor=C["fg"], focuscolor=C["accent"])
        style.map(".", foreground=[("disabled", C["disabled"])])

        style.configure("TButton", background=C["surface"], bordercolor=C["border"],
                        lightcolor=C["surface"], darkcolor=C["surface"], padding=(self.px(10), self.px(3)))
        style.map("TButton",
                  background=[("disabled", C["bg"]), ("pressed", C["select"]), ("active", C["hover"])],
                  lightcolor=[("pressed", C["select"]), ("active", C["hover"])],
                  darkcolor=[("pressed", C["select"]), ("active", C["hover"])],
                  bordercolor=[("focus", C["accent"])])

        for widget in ("TCheckbutton", "TRadiobutton"):
            style.configure(widget, indicatorbackground=C["field"], indicatorforeground=C["fg"],
                            upperbordercolor=C["muted"], lowerbordercolor=C["muted"],
                            indicatorsize=self.px(13), indicatormargin=(0, 0, self.px(6), 0))
            style.map(widget, background=[("active", C["bg"])],
                      indicatorbackground=[("selected", C["accent"]), ("active", C["hover"])])

        for widget in ("TCombobox", "TSpinbox", "TEntry"):
            style.configure(widget, fieldbackground=C["field"], background=C["surface"],
                            lightcolor=C["field"], darkcolor=C["field"], arrowsize=self.px(12))
            style.map(widget, fieldbackground=[("readonly", C["field"])],
                      foreground=[("readonly", C["fg"])], bordercolor=[("focus", C["accent"])])

        style.configure("TLabelframe", bordercolor=C["border"])
        style.configure("TLabelframe.Label", foreground=C["muted"])

        style.configure("TNotebook", bordercolor=C["border"], tabmargins=(self.px(2), self.px(4), 0, 0))
        style.configure("TNotebook.Tab", background=C["surface"], foreground=C["muted"],
                        lightcolor=C["surface"], bordercolor=C["border"],
                        padding=(self.px(10), self.px(4)))
        style.map("TNotebook.Tab", background=[("selected", C["bg"]), ("active", C["hover"])],
                  foreground=[("selected", C["fg"])], lightcolor=[("selected", C["accent"])])

        style.configure("Treeview", background=C["field"], fieldbackground=C["field"],
                        foreground=C["fg"], bordercolor=C["border"], rowheight=int(line * 1.5))
        style.map("Treeview", background=[("selected", C["select"])], foreground=[("selected", C["fg"])])
        style.configure("Treeview.Heading", background=C["surface"], foreground=C["fg"],
                        lightcolor=C["surface"], darkcolor=C["surface"], bordercolor=C["border"])
        style.map("Treeview.Heading", background=[("active", C["hover"])])

        # 捲軸滑塊用較亮的灰色，在深色背景上才看得到
        thumb = "#4e525a"
        style.configure("TScrollbar", background=thumb, troughcolor=C["field"],
                        bordercolor=C["field"], lightcolor=thumb, darkcolor=thumb,
                        arrowcolor=C["muted"], arrowsize=self.px(14), gripcount=0)
        style.map("TScrollbar", background=[("active", "#62666f")],
                  lightcolor=[("active", "#62666f")], darkcolor=[("active", "#62666f")])
        style.configure("TPanedwindow", background=C["border"])
        style.configure("Status.TLabel", background=C["surface"], foreground=C["muted"])

    def _dark_title_bar(self):
        """Windows 10 / 11 的標題列也改為暗色 (DWMWA_USE_IMMERSIVE_DARK_MODE)。"""
        if os.name != "nt":
            return
        try:
            hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
            on = ctypes.c_int(1)
            # 20：Windows 10 2004 以後；19：更早的 Windows 10
            for attr in (20, 19):
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(on),
                                                              ctypes.sizeof(on)) == 0:
                    break
        except (AttributeError, OSError):
            pass

    def set_status(self, text):
        self.status.configure(text=text)

    def on_packages_changed(self, all_installed):
        self.train.set_ready(all_installed)
        if hasattr(self, "arch"):
            self.arch.reload()

    def on_close(self):
        busy = [r for r in (self.packages.runner, self.train.runner) if r.running]
        if busy and not messagebox.askyesno("離開", "仍有程序執行中，確定要結束嗎？"):
            return
        for r in busy:
            r.stop()
        self.destroy()


def enable_high_dpi():
    """宣告程式支援高 DPI，避免 Windows 將視窗點陣放大造成模糊；須在建立 Tk 之前呼叫。"""
    if os.name != "nt":
        return
    try:
        # System DPI aware (Win 8.1+)
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        try:
            # 舊版 Windows
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def run():
    enable_high_dpi()
    App().mainloop()
