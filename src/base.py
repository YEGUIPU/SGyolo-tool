# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""运行底座：统一解析 envs310 解释器、模型目录、SAM2 权重、pnnx 及项目数据路径。

本工具是绿色免安装的：GUI(本 package) 用 envs310 的 python 直接跑（其内已装
PySide6/ultralytics/torch/sam2/dxcam）。所有重型引擎（训练/转换/自动标注/推理）
都以 subprocess 调用 envs310 python 独立运行，GUI 不 import ultralytics。
"""
import json
import os
import subprocess
import sys

# ---- 源码 / 工具根目录解析（兼容：直接 run.py 运行 与 PyInstaller 打包后的 exe 运行） ----
# 开发态：SRC_DIR 为 src 目录，TOOL_DIR 为其父（工具根）。
# 冻结态(exe)：TOOL_DIR 为 exe 所在目录，SRC_DIR 为同目录下的 src\（真实源码，供子进程引擎使用），
#             assets/envs310/workspace 等资源同样放在 exe 同目录，据此统一定位。
if getattr(sys, "frozen", False):
    TOOL_DIR = os.path.dirname(os.path.abspath(sys.executable))
    SRC_DIR = os.path.join(TOOL_DIR, "src")
else:
    SRC_DIR = os.path.dirname(os.path.abspath(__file__))
    TOOL_DIR = os.path.dirname(SRC_DIR)   # 工具根目录（envs310/adb/assets/workspace 都在此）

# ---- 运行底座候选：本工具内置 env（已随工具打包，完全自包含） ----
_ENV_CANDIDATES = [
    os.path.join(TOOL_DIR, "runtime", "envs310", "python.exe"),
    os.path.join(TOOL_DIR, "envs310", "python.exe"),
    os.path.join(TOOL_DIR, "app", "envs310", "python.exe"),
]

def find_env_python():
    for c in _ENV_CANDIDATES:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(
        "未找到内置运行环境 %s，请使用「启动工具.bat」或完整解压工具后再运行。"
        % os.path.join(TOOL_DIR, "envs310", "python.exe"))


ENV_PYTHON = find_env_python()


def script(name):
    """返回 src 目录下某个引擎脚本的绝对路径（脚本统一收拢在源码目录）。"""
    if os.path.isabs(name):
        return name
    return os.path.join(SRC_DIR, name)

# ---- 数据/资源目录 ----
DATA_DIR = os.path.join(TOOL_DIR, "data")
JSON_DIR = os.path.join(DATA_DIR, "JSON目录")
PROJECTS_FILE = os.path.join(JSON_DIR, "projects.json")
LABELS_FILE = os.path.join(JSON_DIR, "labels.json")
COLORS_FILE = os.path.join(JSON_DIR, "labels_colors.json")
SNAPSHOT_DIR = os.path.join(DATA_DIR, "自动标注目录")  # 兼容原工具习惯
ASSETS_DIR = os.path.join(TOOL_DIR, "assets")

# ---- 工具自有工作区（无需手动新建/选择项目） ----
# 图片/标注在 images·labels，数据集在 datasets/<名>_NNN，训练产物在 models/<名>_NNN
WORKSPACE = os.path.join(TOOL_DIR, "workspace")
WORKSPACE_IMAGES = os.path.join(WORKSPACE, "images")
WORKSPACE_LABELS = os.path.join(WORKSPACE, "labels")
WORKSPACE_DATASETS = os.path.join(WORKSPACE, "datasets")
WORKSPACE_MODELS = os.path.join(WORKSPACE, "models")

# Ultralytics 持久配置目录（settings.json / 字体缓存）：
# 不要用每次训练的 out/.config（Train_NNN 每次新建 → 重复下载字体+重建 settings）。
# 固定复用同一目录，保证训练/推理全离线、零联网。
ULTRA_CONFIG_DIR = os.path.join(WORKSPACE, ".ultralytics_config")

# ---- 基础模型 / SAM2 权重（已内置到本工具 assets） ----
MODEL_DIRS = [os.path.join(ASSETS_DIR, "models")]
_NCNN_SAM = os.path.join(ASSETS_DIR, "SAM2_weights")

def list_base_models():
    """返回内置基础模型（yolo5/8/11/26 的 n/s/m）。训练产物不自动纳入，
    需要用时在训练/推理下拉中手动选择即可。"""
    out = []
    for d in MODEL_DIRS:
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(".pt"):
                    out.append(os.path.join(d, f))
    return out


def model_basename():
    return {os.path.basename(p): p for p in list_base_models()}


# ---- 官方基础权重（AGPL-3.0，不随包分发；按需从镜像站下载） ----
# family -> (HuggingFace repo, GitHub release tag)
_BASE_MODEL_RELEASES = {
    "yolov8": ("Ultralytics/YOLOv8", "v8.3.0"),
    "yolo11": ("Ultralytics/YOLO11", "v8.3.0"),
    "yolo26": ("Ultralytics/YOLO26", "v8.4.0"),
}
_BASE_MODEL_SIZES = ("n", "s", "m")
_BASE_MODEL_NAMES = [f"{f}{s}.pt" for f in _BASE_MODEL_RELEASES for s in _BASE_MODEL_SIZES]


def list_base_model_names():
    """官方可下载的基础权重名（本地无也列出，供下拉按需下载）。"""
    return list(_BASE_MODEL_NAMES)


def _base_model_family(name):
    name = os.path.basename(name or "")
    for f in _BASE_MODEL_RELEASES:
        if name.startswith(f):
            return f
    return None


def base_model_download_urls(name):
    """该官方权重的镜像下载地址列表（hf-mirror 优先，GitHub 兜底）。"""
    name = os.path.basename(name or "")
    fam = _base_model_family(name)
    if not fam:
        return []
    repo, tag = _BASE_MODEL_RELEASES[fam]
    return [
        f"https://hf-mirror.com/{repo}/resolve/main/{name}",
        f"https://github.com/ultralytics/assets/releases/download/{tag}/{name}",
    ]


# 官方权重 SHA256（获取自 HuggingFace LFS 元数据，用于下载完整性校验；
# 校验失败自动切换到下一个下载源）
_BASE_MODEL_SHA256 = {
    "yolov8n.pt": "31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95",
    "yolov8s.pt": "268e5bb54c640c96c3510224833bc2eeacab4135c6deb41502156e39986b562d",
    "yolov8m.pt": "6c25b0b63b1a433843f06d821a9ac1deb8d5805f74f0f38772c7308c5adc55a5",
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo11s.pt": "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
    "yolo11m.pt": "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95",
    "yolo26n.pt": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolo26m.pt": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
}


def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download_base_model(name, dest_dir=None, progress_cb=None):
    """从镜像站下载官方基础权重。返回本地路径，失败返回空串。
    下载后按官方 SHA256 校验，不匹配则尝试下一镜像源。
    progress_cb(done, total) 每 64KB 回调一次，total 为 0 表示未知。"""
    import urllib.request
    name = os.path.basename(name or "")
    dest_dir = dest_dir or MODEL_DIRS[0]
    os.makedirs(dest_dir, exist_ok=True)
    target = os.path.join(dest_dir, name)
    if os.path.isfile(target):
        return target
    expected = _BASE_MODEL_SHA256.get(name, "")
    tmp = target + ".part"
    urls = base_model_download_urls(name)
    if not urls:
        return ""
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if progress_cb:
                            progress_cb(done, total)
            if expected and _sha256_file(tmp).lower() != expected:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                continue  # 校验失败 → 尝试下一个源
            os.replace(tmp, target)
            return target
        except Exception:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
    return ""


def ensure_model(weights, download=True, dest_dir=None, progress_cb=None):
    """把权重引用统一解析为本地存在的路径。
    - 传入路径且存在 → 原样返回
    - 传入官方基础权重名（本地缺失）→ 触发镜像下载（download=True 时）
    - 其余情况返回空串。失败且 download=True 时返回空串。"""
    if weights and os.path.isfile(weights):
        return weights
    if _base_model_family(weights):
        dest = dest_dir or MODEL_DIRS[0]
        target = os.path.join(dest, os.path.basename(weights))
        if os.path.isfile(target):
            return target
        if download:
            return download_base_model(os.path.basename(weights), dest_dir=dest,
                                       progress_cb=progress_cb) or ""
    return ""


def find_sam2_weight():
    """返回一个可用的 SAM2 权重（优先 small，其次 large）。"""
    for cand in ("sam2.1_hiera_small.pt", "sam2.1_hiera_base_plus.pt", "sam2.1_hiera_large.pt"):
        for d in (os.path.join(ASSETS_DIR, "SAM2_weights"), _NCNN_SAM, DATA_DIR):
            p = os.path.join(d, cand)
            if os.path.isfile(p):
                return p
    return ""


# ---- pnnx / onnxsim ----
def find_pnnx():
    env = _ENV_CANDIDATES
    for c in env:
        base = os.path.dirname(c)
        cand = os.path.join(base, "Scripts", "pnnx.exe")
        if os.path.isfile(cand):
            return cand
    cand = os.path.join(TOOL_DIR, "pnnx", "pnnx.exe")
    if os.path.isfile(cand):
        return cand
    return ""


ENV_DIR = os.path.dirname(ENV_PYTHON)
PNNX = find_pnnx()

# ---- adb 真机（使用工具内置 adb，否则回落到系统 PATH） ----
_ADB_CANDIDATES = [
    os.path.join(TOOL_DIR, "adb", "adb.exe"),
    os.path.join(TOOL_DIR, "scrcpy", "adb.exe"),
]

def find_adb():
    for c in _ADB_CANDIDATES:
        if os.path.isfile(c):
            return c
    return ""


def list_devices():
    """返回已连接 adb 设备列表 [(serial, model)]。adb 缺失或不可用时返回空。"""
    adb = find_adb()
    if not adb:
        return []
    try:
        p = subprocess.run([adb, "devices", "-l"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                           timeout=15)
        out = p.stdout or ""
    except Exception:
        return []
    devs = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            model = ""
            for tok in parts[2:]:
                if tok.startswith("model:"):
                    model = tok[len("model:"):]
            devs.append((parts[0], model))
    return devs


def adb_connect(addr):
    """通过 IP:端口 直连设备。成功返回 serial，失败返回 None。"""
    adb = find_adb()
    if not adb:
        return None
    try:
        p = subprocess.run([adb, "connect", addr], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                           timeout=20)
        out = (p.stdout or "").strip()
    except Exception:
        return None
    # 返回形如 "connected to 192.168.x.y:5555" 或 "already connected to ..."
    if "connected" in out and ":" in addr:
        return addr
    return None


def tool_version():
    try:
        return "1.0.0"
    except Exception:
        return "?"


def run_env(args, cwd=None, wait=True):
    """调用 envs310 解释器执行 args，返回 subprocess.Popen（wait=False 时立即返回）。"""
    cmd = [ENV_PYTHON] + list(args)
    kw = {}
    if cwd:
        kw["cwd"] = cwd
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if wait:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", **kw)
        return p
    p = subprocess.Popen(cmd, **kw)
    return p


def ensure_ultralytics(auto_install=True):
    """确保 ultralytics（AGPL-3.0，本工具不随包分发）可用。

    缺失时默认尝试联网安装；返回 True 可用 / False 缺失且未装。用于各引擎脚本
    在真正 import ultralytics 之前先做一次检测，规避把 AGPL 组件随包分发。
    """
    import importlib.util
    if importlib.util.find_spec("ultralytics") is not None:
        return True
    if auto_install:
        print("[信息] 未检测到 ultralytics（AGPL-3.0 组件，本工具不随包），尝试联网安装…", flush=True)
        try:
            p = subprocess.run(
                [ENV_PYTHON, "-m", "pip", "install", "ultralytics",
                 "-q", "--disable-pip-version-check"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=900)
            if p.returncode == 0 and importlib.util.find_spec("ultralytics") is not None:
                print("[信息] ultralytics 安装成功。", flush=True)
                return True
        except Exception:
            pass
    print("[错误] 未找到 ultralytics。请联网后手动安装：", flush=True)
    print("       %s -m pip install ultralytics" % ENV_PYTHON, flush=True)
    return False


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(JSON_DIR, exist_ok=True)
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    for sub in (WORKSPACE, WORKSPACE_IMAGES, WORKSPACE_LABELS,
                WORKSPACE_DATASETS, WORKSPACE_MODELS):
        os.makedirs(sub, exist_ok=True)
    for p in (PROJECTS_FILE, LABELS_FILE, COLORS_FILE):
        if not os.path.isfile(p):
            _write_default(p)


def incremented_dir(parent, base):
    """返回 parent/<base>_001 · <base>_002 …（自动递增，绝不覆盖）。"""
    os.makedirs(parent, exist_ok=True)
    n = 1
    while True:
        cand = os.path.join(parent, "%s_%03d" % (base, n))
        if not os.path.exists(cand):
            return cand
        n += 1


def incremented_file(parent, base, ext):
    """返回 parent/<base>_001<ext> · …（自动递增，绝不覆盖）。"""
    os.makedirs(parent, exist_ok=True)
    n = 1
    while True:
        cand = os.path.join(parent, "%s_%03d%s" % (base, n, ext))
        if not os.path.exists(cand):
            return cand
        n += 1


def _write_default(path):
    name = os.path.basename(path)
    if name == "projects.json":
        content = []
    elif name == "labels.json":
        content = []
    elif name == "labels_colors.json":
        content = {}
    else:
        content = {}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(content, fh, ensure_ascii=False, indent=2)


def load_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)