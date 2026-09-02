#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""实时浮窗检测引擎（envs310 独立常驻进程）：只加载一次模型，逐帧从 stdin 收图片路径，
把检测框以 JSON 行写回 stdout，供主窗口在 PC 透明悬浮窗上直接绘制。帧间不重载权重。

协议（每帧一行，UTF-8）：
  stdin  <- <图片绝对路径>
  stdout -> {"ok":true,"n":N,"w":W,"h":H,"boxes":[[cls,conf,x1,y1,x2,y2],...]}
  stdout -> {"ok":false,"err":"..."}
  stdin  <- QUIT   -> 退出码 0
"""
import argparse
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base


def main(argv=None):
    ap = argparse.ArgumentParser(description="实时浮窗检测常驻进程")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["HF_HUB_OFFLINE"] = "1"

    # 只把结果写 stdout；其余(ultralytics 日志/progress)一律静音，保证 stdout 每行都是合法 JSON
    logging.getLogger("ultralytics").setLevel(logging.CRITICAL)
    logging.getLogger("ultralytics").addHandler(logging.NullHandler())
    logging.getLogger("ultralytics").propagate = False

    from ultralytics import YOLO
    if not base.ensure_ultralytics():
        sys.stdout.write(json.dumps({"ok": False, "err": "未安装 ultralytics，请先联网安装"}) + "\n")
        sys.stdout.flush()
        return 1
    # 设备自动选择：优先 CUDA GPU（推理快数倍，怪物框才跟得上）；无 GPU 回退 CPU
    import torch
    if a.device == "auto":
        a.device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(a.weights)
    sys.stderr.write("[OK] 已加载 %s\n" % a.weights)
    sys.stderr.write("[OK] 推理设备 = %s\n" % a.device)
    sys.stderr.flush()

    # 从模型自身读类名（训练模型的 data.yaml 不在权重同目录，靠侧文件常加载失败）
    names = {}
    try:
        nm = getattr(model, "names", None)
        if nm:
            for k, v in nm.items():
                try:
                    names[int(k)] = str(v)
                except Exception:
                    continue
    except Exception:
        pass
    # 协议首行：元数据（类名）。EngineProc 在 __init__ 先读这一行来取真实类名。
    sys.stdout.write(json.dumps({"meta": True, "names": names}, ensure_ascii=False) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        p = line.strip()
        if not p:
            continue
        if p.upper() == "QUIT":
            return 0
        if not os.path.isfile(p):
            out = {"ok": False, "err": "no file"}
        else:
            t0 = time.time()
            try:
                r = model.predict(p, conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                                  device=a.device, save=False, verbose=False)[0]
                shp = r.orig_shape
                boxes = []
                if r.boxes is not None and len(r.boxes) > 0:
                    for row in r.boxes.data.cpu().numpy():
                        x1, y1, x2, y2, conf, cid = row.tolist()
                        boxes.append([int(cid), round(float(conf), 4),
                                      round(float(x1), 1), round(float(y1), 1),
                                      round(float(x2), 1), round(float(y2), 1)])
                out = {"ok": True, "n": len(boxes), "w": int(shp[1]), "h": int(shp[0]),
                       "boxes": boxes}
                sys.stderr.write("[FRAME] t=%.0f ms  n=%d\n" % ((time.time() - t0) * 1000, len(boxes)))
                sys.stderr.flush()
            except Exception as e:
                out = {"ok": False, "err": str(e)}
        try:
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())