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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base


def main(argv=None):
    ap = argparse.ArgumentParser(description="实时浮窗检测常驻进程")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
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
    model = YOLO(a.weights)
    sys.stderr.write("[OK] 已加载 %s\n" % a.weights)
    sys.stderr.flush()

    for line in sys.stdin:
        p = line.strip()
        if not p:
            continue
        if p.upper() == "QUIT":
            return 0
        if not os.path.isfile(p):
            out = {"ok": False, "err": "no file"}
        else:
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