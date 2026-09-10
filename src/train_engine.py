#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""训练引擎（由 envs310 python 独立运行）。

用法：
  python train_engine.py --data data.yaml --out OUT --weights base.pt
                 [--imgsz 640] [--epochs 50] [--batch 8] [--device cpu|cuda]
                 [--resume OUT/dataset 工程 或 项目名] [--name run名]

退出码 0 成功；非 0 失败。成功 stdout 输出 TRAINED_PT=<best.pt 路径>
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base


def log(msg):
    print(msg, flush=True)


# 离线缺字体时的补充来源（Arial.ttf / Arial.Unicode.ttf）：
# check_font 会在 USER_CONFIG_DIR 找不到字体时联网下载。为保持离线，先从
# 本机已装字体 / 历史 .config 缓存里拷一份到 USER_CONFIG_DIR，杜绝联网。
_FONT_NAMES = ("Arial.Unicode.ttf", "Arial.ttf")


def _seed_fonts():
    import shutil
    from matplotlib import font_manager
    from ultralytics.utils import USER_CONFIG_DIR

    os.makedirs(USER_CONFIG_DIR, exist_ok=True)
    newly = []
    for name in _FONT_NAMES:
        dest = os.path.join(USER_CONFIG_DIR, name)
        if os.path.isfile(dest):
            continue
        src = _find_local_font(font_manager, name)
        if src:
            try:
                shutil.copyfile(src, dest)
                newly.append(name)
            except OSError:
                pass
    if newly:
        log("[信息] 已本地预置字体（离线免下载）%s → %s" % (", ".join(newly), USER_CONFIG_DIR))


def _find_local_font(font_manager, name):
    # 1) 历史缓存：workspace/models/<Train>/... .config/Ultralytics/xxx.ttf
    for root in (base.WORKSPACE_MODELS, base.WORKSPACE_DATASETS):
        try:
            for f in glob.glob(os.path.join(root, "**", ".config", "Ultralytics", name), recursive=True):
                if os.path.isfile(f) and os.path.getsize(f) > 1000:
                    return f
        except Exception:
            pass
    # 2) 系统已装字体（Windows 常见 Arial / 等宽字体）
    try:
        for s in font_manager.findSystemFonts():
            if os.path.basename(s).lower() == name.lower() and os.path.getsize(s) > 1000:
                return s
    except Exception:
        pass
    # 3) 同族任意已装字体作为后备（保证离线至少有一份字体可用）
    try:
        base_name = name.split(".")[0].lower()
        for s in font_manager.findSystemFonts():
            b = os.path.basename(s).lower()
            if b.startswith(base_name) and os.path.getsize(s) > 1000:
                return s
    except Exception:
        pass
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description="ultralytics 训练引擎（离线）")
    ap.add_argument("--data", required=True, help="data.yaml")
    ap.add_argument("--out", required=True, help="输出根目录")
    ap.add_argument("--weights", help="基础权重 .pt（未续训时必填）")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=-1,
                    help="早停耐心轮数：验证指标连续 N 轮无提升即提前停止（防止过拟合）。-1/0=不传(用 ultralytics 默认 100)；建议设为总轮数 10%~30%，如 epochs=50 时设 10~15")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=0, help="数据加载线程数（Windows 下建议 0，多核可调高）")
    ap.add_argument("--name", default="train", help="本次运行目录名")
    ap.add_argument("--resume", default="", help="续训：上一次训练工程目录 或 'auto'")
    ap.add_argument("--stopfile", default="", help="停止信号文件：存在时在当前轮结束后停止并保存模型")
    # ---- 数据增强（可覆盖 ultralytics 默认；缺省 None=用 ultralytics 内置默认值）----
    ap.add_argument("--hsv-h", type=float, default=None)
    ap.add_argument("--hsv-s", type=float, default=None)
    ap.add_argument("--hsv-v", type=float, default=None)
    ap.add_argument("--degrees", type=float, default=None, help="旋转（度）")
    ap.add_argument("--translate", type=float, default=None, help="平移比例")
    ap.add_argument("--scale", type=float, default=None, help="缩放比例")
    ap.add_argument("--shear", type=float, default=None, help="剪切（度）")
    ap.add_argument("--perspective", type=float, default=None, help="透视畸变")
    ap.add_argument("--flipud", type=float, default=None, help="垂直翻转概率")
    ap.add_argument("--fliplr", type=float, default=None, help="水平翻转概率")
    ap.add_argument("--mosaic", type=float, default=None, help="马赛克增强概率")
    ap.add_argument("--mixup", type=float, default=None, help="MixUp 混合比例")
    ap.add_argument("--close-mosaic", type=int, default=None, help="结束前 N 轮关闭 mosaic")
    a = ap.parse_args(argv)

    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "offline"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["ULTRALYTICS_HUB_API_KEY"] = "None"
    os.environ["HF_HUB_OFFLINE"] = "1"
    # 持久配置目录：settings.json 与字体缓存固定在此，训练全程零联网、可复用。
    os.environ["YOLO_CONFIG_DIR"] = base.ULTRA_CONFIG_DIR
    os.makedirs(base.ULTRA_CONFIG_DIR, exist_ok=True)

    if not os.path.isfile(a.data):
        log("[错误] data.yaml 不存在: %s" % a.data)
        return 1
    os.makedirs(a.out, exist_ok=True)

    if not base.ensure_ultralytics():
        return 1
    from ultralytics import YOLO

    _seed_fonts()

    # 优雅停止：GUI 点击停止只写入 stopfile（哨兵文件，Windows 下不能对子进程发 SIGINT）。
    # 在每个轮次结束后检查该文件；存在则置 trainer.stop=True，ultralytics 会完成本轮验证、
    # 保存 best.pt 后在轮末退出 —— 即"等当前轮跑完再停"，模型不中断不损坏。
    stopfile = a.stopfile
    _stop_req = {"flag": False}


    def _check_stop(trainer):
        if _stop_req["flag"]:
            return
        if stopfile and os.path.isfile(stopfile):
            _stop_req["flag"] = True
            log("[信息] 收到停止信号：将在当前轮次结束后停止并保存 best.pt …")
            try:
                trainer.stop = True
            except Exception:
                pass

    # device=auto → 交给 ultralytics 自动选择（有 GPU 用 GPU，否则 CPU）
    dev = "" if a.device in ("auto", "自动检测") else a.device

    # 数据增强：仅收集 GUI 显式传入的非 None 项，其余用 ultralytics 内置默认，避免强改默认行为。
    aug = {}
    for cli, key in [("hsv_h", "hsv_h"), ("hsv_s", "hsv_s"), ("hsv_v", "hsv_v"),
                     ("degrees", "degrees"), ("translate", "translate"), ("scale", "scale"),
                     ("shear", "shear"), ("perspective", "perspective"), ("flipud", "flipud"),
                     ("fliplr", "fliplr"), ("mosaic", "mosaic"), ("mixup", "mixup"),
                     ("close_mosaic", "close_mosaic")]:
        v = getattr(a, cli, None)
        if v is not None:
            aug[key] = v

    # 续训：优先用已训练工程里的 last.pt/best.pt
    resume_pt = None
    ra = (a.resume or "").strip().lower()
    if ra == "auto":
        # auto = 自动找最近的训练工程权重（workspace/models/Train_*/weights/last.pt 或 best.pt）
        models_root = os.path.dirname(os.path.abspath(a.out))
        for wname in ("last.pt", "best.pt"):
            hits = glob.glob(os.path.join(models_root, "Train_*", "weights", wname))
            if hits:
                resume_pt = max(hits, key=os.path.getmtime)
                log("[信息] 续训(auto)，使用最近工程权重: %s" % resume_pt)
                break
    elif a.resume and ra not in ("0", "false", "none", "null"):
        cand = a.resume
        if not os.path.isfile(cand):
            for pat in (os.path.join(a.resume, "weights", "last.pt"),
                        os.path.join(a.resume, "weights", "best.pt")):
                if os.path.isfile(pat):
                    cand = pat
                    break
        if not os.path.isfile(cand):
            hits = glob.glob(os.path.join(a.out, "**", "last.pt"), recursive=True)
            if hits:
                cand = max(hits, key=os.path.getmtime)
        if os.path.isfile(cand):
            resume_pt = cand
            log("[信息] 续训，使用上次权重: %s" % resume_pt)

    if resume_pt:
        model = YOLO(resume_pt)
        model.add_callback("on_train_epoch_end", _check_stop)
        log("[信息] 续训模式开始（data=%s epochs=%s）" % (a.data, a.epochs))
        patience_kw = {} if a.patience < 1 else {"patience": a.patience}
        result = model.train(
            data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            device=dev, project=a.out, name=a.name, exist_ok=True,
            resume=True, plots=False, verbose=True, val=True, workers=a.workers, **aug, **patience_kw)
    else:
        if not a.weights:
            log("[错误] 未续训时必须提供 --weights（基础权重）")
            return 1
        w = base.ensure_model(a.weights, download=False)
        if not w:
            log("[错误] 权重不存在: %s。可在 GUI 下拉选择官方权重自动下载，或手动放入 %s"
                % (a.weights, base.MODEL_DIRS[0]))
            return 1
        a.weights = w
        model = YOLO(a.weights)
        model.add_callback("on_train_epoch_end", _check_stop)
        log("[信息] 从头训练：weights=%s data=%s epochs=%s imgsz=%s batch=%s device=%s" % (
            a.weights, a.data, a.epochs, a.imgsz, a.batch, a.device))
        result = model.train(
            data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            device=dev, project=a.out, name=a.name, exist_ok=True,
            plots=False, verbose=True, save=True, val=True, workers=a.workers, **aug)

    # 清理停止信号文件，避免残留影响下次训练
    if stopfile and os.path.exists(stopfile):
        try:
            os.remove(stopfile)
        except OSError:
            pass

    best = None
    if hasattr(result, "save_dir") and result.save_dir:
        cand = os.path.join(str(result.save_dir), "weights", "best.pt")
        if os.path.isfile(cand):
            best = cand
    if not best:
        hits = glob.glob(os.path.join(a.out, "**", "weights", "best.pt"), recursive=True)
        if hits:
            best = max(hits, key=os.path.getmtime)
    if not best:
        log("[错误] 未找到训练产物 best.pt")
        return 1

    log("[完成] 训练完成，best.pt=%s" % best)
    print("TRAINED_PT=%s" % best, flush=True)
    print("SAVE_DIR=%s" % (result.save_dir if hasattr(result, "save_dir") else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())