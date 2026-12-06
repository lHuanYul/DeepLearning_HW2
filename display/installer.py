"""讀取 requirements.txt、檢查套件安裝狀態、產生 pip 安裝指令 (可選 PyTorch CPU / GPU 版)。

切換 PyTorch 版本 (先移除再安裝，GUI 會呼叫)：
    python -m display.installer --torch cpu
    python -m display.installer --torch gpu
"""
import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / "requirements.txt"

# PyTorch 各版本的下載來源 (官方 wheel 索引)
#   GPU 版的 CUDA 版本不可高於顯示卡驅動支援的版本 (nvidia-smi 右上角 CUDA Version)
#   其他 CUDA 版本見 https://pytorch.org/get-started/locally/
TORCH_BUILDS = {
    "cpu": ("CPU 版", "https://download.pytorch.org/whl/cpu"),
    "gpu": ("GPU 版 (CUDA 13.2)", "https://download.pytorch.org/whl/cu132"),
}
# 需依 CPU / GPU 版本從上方索引安裝的套件 (版本必須互相對應)
TORCH_PACKAGES = ("torch", "torchvision")
PYPI = "https://pypi.org/simple"


@dataclass
class Package:
    # pip 套件名稱
    name: str
    # requirements.txt 中的完整寫法 (可能含版本限制)
    spec: str
    # 已安裝版本，None 表示未安裝
    version: str | None

    @property
    def installed(self):
        return self.version is not None


def read_requirements(path=REQUIREMENTS):
    specs = []
    if not path.exists():
        return specs
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            specs.append(line)
    return specs


def _installed_version(name):
    try:
        # 以發行名稱查詢，不受 import 名稱差異影響 (如 pillow → PIL)
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_packages(path=REQUIREMENTS):
    pkgs = []
    for spec in read_requirements(path):
        name = re.split(r"[<>=!~\[; @]", spec, maxsplit=1)[0]
        pkgs.append(Package(name, spec, _installed_version(name)))
    return pkgs


def missing_packages(path=REQUIREMENTS):
    return [p for p in check_packages(path) if not p.installed]


def _pkg_name(spec):
    return re.split(r"[<>=!~\[; @]", spec, maxsplit=1)[0].lower()


def _torch_index_args(build, specs):
    """有安裝 torch / torchvision 時，多加入所選版本的索引；
    同版號時 pip 會優先選帶 +cpu / +cu132 標記的版本，因此會裝到所選版本。"""
    if build in TORCH_BUILDS and any(_pkg_name(s) in TORCH_PACKAGES for s in specs):
        return ["--extra-index-url", TORCH_BUILDS[build][1]]
    return []


def install_command(specs, build=None):
    """安裝指定套件；用 sys.executable 確保裝到目前執行的 Python 環境。"""
    return [sys.executable, "-m", "pip", "install", *specs, *_torch_index_args(build, specs)]


def install_all_command(path=REQUIREMENTS, build=None):
    return [sys.executable, "-m", "pip", "install", "-r", str(path),
            *_torch_index_args(build, read_requirements(path))]


# ──────────────────────────────── PyTorch CPU / GPU 版 ────────────────────────────────
def torch_build():
    """回傳 (已安裝的 torch 版本, "cpu" / "gpu" / None)；未安裝時為 (None, None)。"""
    version = _installed_version("torch")
    if version is None:
        return None, None
    # 版本尾碼：+cpu 為 CPU 版、+cuXXX 為 GPU 版；Windows 從 PyPI 安裝的無尾碼版本為 CPU 版
    local = version.partition("+")[2]
    return version, "gpu" if local.startswith("cu") else "cpu"


def detect_gpu():
    """以 nvidia-smi 偵測 NVIDIA 顯示卡，回傳 (名稱, 驅動支援的 CUDA 版本)；沒有則為 (None, None)。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None, None
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        name = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=10, creationflags=flags).stdout.strip().splitlines()
        info = subprocess.run([exe], capture_output=True, text=True, timeout=10, creationflags=flags).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    cuda = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", info)
    return (name[0] if name else None), (cuda.group(1) if cuda else None)


def switch_torch_command(build):
    """切換 CPU / GPU 版 (由 GUI 以子程序執行，輸出會即時顯示)。"""
    return [sys.executable, "-u", "-m", "display.installer", "--torch", build]


def _switch_torch(build):
    """先移除舊版 torch / torchvision，再從所選版本的索引安裝；
    其他相依套件 (numpy 等) 仍從 PyPI 取得，已安裝的不會重裝。"""
    label, index = TORCH_BUILDS[build]
    pip = [sys.executable, "-m", "pip"]
    steps = [
        [*pip, "uninstall", "-y", *TORCH_PACKAGES],
        [*pip, "install", *TORCH_PACKAGES, "--index-url", index, "--extra-index-url", PYPI],
    ]
    print(f"切換為 PyTorch {label}：{index}", flush=True)
    for cmd in steps:
        print("\n> " + " ".join(cmd), flush=True)
        code = subprocess.call(cmd)
        if code:
            return code
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="切換 PyTorch CPU / GPU 版")
    parser.add_argument("--torch", choices=list(TORCH_BUILDS), required=True)
    sys.exit(_switch_torch(parser.parse_args().torch))
