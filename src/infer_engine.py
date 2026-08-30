#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""推理引擎（由 envs310 独立运行）：对单张/整个目录的图片跑检测，绘制并保存可视化图。

用法：
  python infer_engine.py --src IMG或目录 --weights model.pt --out OUT
                [--conf 0.25] [--imgsz 640] [--device cpu]

退出码 0 成功。成功后输出 INFER_N=<图像数>。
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
    ap = argparse.ArgumentParser(description="推理引擎（离线）")
    ap.add_argument("--src", required=True, help="图片文件或目录")
    ap.add_argument("--weights", required=True, help=".pt / .onnx / ncnn 目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)

    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["HF_HUB_OFFLINE"] = "1"

    if not os.path.exists(a.src):
        log("[错误] src 不存在: %s" % a.src)
        return 1
    if not os.path.exists(a.weights):
        log("[错误] 模型不存在: %s" % a.weights)
        return 1
    os.makedirs(a.out, exist_ok=True)

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if os.path.isfile(a.src):
        imgs = [a.src]
    else:
        imgs = sorted(f for f in glob.glob(os.path.join(a.src, "**", "*.*"), recursive=True)
                      if f.lower().endswith(exts))
    if not imgs:
        log("[错误] 没有可推理的图片")
        return 1

    if not base.ensure_ultralytics():
        return 1
    from ultralytics import YOLO
    log("[加载] 模型 %s ..." % a.weights)
    model = YOLO(a.weights)

    n = 0
    for idx, img in enumerate(imgs, 1):
        try:
            r = model.predict(img, conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                              device=a.device, save=False)[0]
        except Exception as e:
            log("[警告] %s 推理失败: %s" % (os.path.basename(img), e))
            continue
        vis = r.plot()  # BGR 图
        out_p = os.path.join(a.out, os.path.splitext(os.path.basename(img))[0] + "_pred.jpg")
        import cv2
        cv2.imwrite(out_p, vis)
        n += 1
        if idx % 10 == 0 or idx == len(imgs):
            log("[进度] %d/%d" % (idx, len(imgs)))
    log("[完成] 推理 %d 张 → %s" % (n, a.out))
    print("INFER_N=%d" % n, flush=True)
    print("INFER_OUT=%s" % a.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())