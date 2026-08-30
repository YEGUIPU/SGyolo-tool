# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置 —— YOLO 一体化工具

设计要点：
  * 主程序（GUI）打包进 exe；引擎脚本以子进程跑 envs310 里的 Python，
    因此 torch / ultralytics / cv2 等重型依赖一律 EXCLUDE，不进 exe。
  * 赞助码图片走 assets/sponsor/ 外部目录，运行时读取，不需要打包，
    换图不必重新打包。
"""
from PyInstaller.utils.hooks import collect_submodules

hiddenimports = [
    "psutil",
    "yaml",
    "win32api",
    "win32con",
    "win32gui",
    "win32ui",
    "charset_normalizer",
    "numpy",
]
hiddenimports += collect_submodules("label")

# 重型依赖：留给 envs310 的子进程引擎，绝不打进 exe
excludes = [
    "torch", "torchvision", "torchaudio",
    "ultralytics", "ultralytics_thop",
    "cv2", "PIL", "onnx", "onnxruntime", "sam2",
    "scipy", "matplotlib", "pandas",
]

a = Analysis(
    ["src/run.py"],
    pathex=["src"],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SGyolo-一体化工具",
    icon="assets/logo/logo.ico",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # GUI 子系统，不弹控制台
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SGyolo-一体化工具",
)
