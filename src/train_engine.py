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


def main(argv=None):
    ap = argparse.ArgumentParser(description="ultralytics 训练引擎（离线）")
    ap.add_argument("--data", required=True, help="data.yaml")
    ap.add_argument("--out", required=True, help="输出根目录")
    ap.add_argument("--weights", help="基础权重 .pt（未续训时必填）")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="train", help="本次运行目录名")
    ap.add_argument("--resume", default="", help="续训：上一次训练工程目录 或 'auto'")
    a = ap.parse_args(argv)

    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "offline"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["ULTRALYTICS_HUB_API_KEY"] = "None"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["YOLO_CONFIG_DIR"] = os.path.join(a.out, ".config")

    if not os.path.isfile(a.data):
        log("[错误] data.yaml 不存在: %s" % a.data)
        return 1
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, ".config"), exist_ok=True)

    if not base.ensure_ultralytics():
        return 1
    from ultralytics import YOLO

    # device=auto → 交给 ultralytics 自动选择（有 GPU 用 GPU，否则 CPU）
    dev = "" if a.device in ("auto", "自动检测") else a.device

    # 续训：优先用已训练工程里的 last.pt/best.pt
    resume_pt = None
    if a.resume and a.resume not in ("auto", "0", "False", "none", "None"):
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
        log("[信息] 续训模式开始（data=%s epochs=%s）" % (a.data, a.epochs))
        result = model.train(
            data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            device=dev, project=a.out, name=a.name, exist_ok=True,
            resume=True, plots=False, verbose=True, val=True, workers=0)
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
        log("[信息] 从头训练：weights=%s data=%s epochs=%s imgsz=%s batch=%s device=%s" % (
            a.weights, a.data, a.epochs, a.imgsz, a.batch, a.device))
        result = model.train(
            data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            device=dev, project=a.out, name=a.name, exist_ok=True,
            plots=False, verbose=True, save=True, val=True, workers=0)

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