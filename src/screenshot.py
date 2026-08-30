#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""截图 worker（由 envs310 独立运行，依赖 dxcam）。
截取屏幕 region 存为 png。region 缺省则全屏。
用法： python screenshot.py --out DIR [--left L --top T --right R --bottom B] [--name 图片名]
退出码 0 成功；成功 stdout 输出 SHOT_PATH=<图片路径>。
"""
import argparse
import os
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="保存目录")
    ap.add_argument("--left", type=int)
    ap.add_argument("--top", type=int)
    ap.add_argument("--right", type=int)
    ap.add_argument("--bottom", type=int)
    ap.add_argument("--name", default="")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    try:
        import dxcam
    except Exception as e:
        print("[错误] 缺少 dxcam: %s" % e, flush=True)
        return 1

    cam = dxcam.create(output_color="RGB")
    if cam is None:
        print("[错误] 无法创建 dxcam 相机（请确认没有其他实例占用）", flush=True)
        return 1
    region = None
    if a.left is not None and a.top is not None and a.right is not None and a.bottom is not None:
        l, r = min(a.left, a.right), max(a.left, a.right)
        t, b = min(a.top, a.bottom), max(a.top, a.bottom)
        if r - l >= 2 and b - t >= 2:
            region = (l, t, r, b)
    frame = cam.grab(region=region)
    if frame is None:
        print("[错误] 截图失败：抓帧为空", flush=True)
        return 1

    name = a.name or ("cap_%d.png" % int(time.time() * 1000))
    out = os.path.join(a.out, name)
    try:
        from PIL import Image
        Image.fromarray(frame).save(out)
    except Exception:
        import cv2
        cv2.imwrite(out, frame)
    print("[完成] 已保存截图: %s  (%dx%d)" % (out, frame.shape[1], frame.shape[0]), flush=True)
    print("SHOT_PATH=%s" % out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())