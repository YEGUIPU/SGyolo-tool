#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""真机(adb)识别引擎：拉取安卓设备屏幕截图 → 本机 YOLO 推理 → 结果可视化保存。

方案：不依赖设备端编译推理程序，而是用内置 adb 截取设备当前屏幕送回电脑，
用本机 ultralytics 推理后把结果图画出来，可选把结果图 push 回手机相册。
数据只走本机，完全离线。

三种子命令：
  python adb_engine.py list                      # 列出已连接设备
  python adb_engine.py shot --out OUT [--device S] [--loop N] [--interval S]
                                                # 仅真机截屏采集（不做推理）
  python adb_engine.py cap --device SERIAL --weights model.pt --out OUT
                [--conf 0.25] [--imgsz 640] [--device cpu]
                [--loop N]      # N>=1 次数；0 = 无限（配合 GUI 停止按钮）
                [--interval S]  # 连续识别间隔秒
                [--back 0|1]    # 1 = 把结果图 push 回手机相册
                [--frame NAME]  # 固定帧名基础（缺省用时间戳）

退出码 0 成功；非 0 失败。
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base

# ============ 真机实时检测：驱动 SGOCR 设备端浮窗标注 ============
# SGOCR（包名 com.sgocr.ncnn，自家工程 app_qt/src/main/.../OcrHttpServer.kt）
# 内嵌 HTTP 服务 0.0.0.0:9530，通过 adb reverse 后从本机访问。
#   POST /live_config  {"yolo":1,"draw":1,"capture":"mp|root|shizuku|assistant","models":"all",
#                       "start":true|false,"stop":true|false}  启动/停止设备端实时检测+悬浮窗画框
#   POST /import_model {"path":"/sdcard/Download/x.zip","name":"..","version":"","imgsz":640,
#                       "config":"","set_default":true}           导入 ncnn 模型包(zip)
#   GET  /health /list_yolo ...                                 状态与模型查询
SGOCR_PORT = 9530
SGOCR_PKG = "com.sgocr.ncnn"
_HTTP_BASE = "http://127.0.0.1:%d" % SGOCR_PORT


def _http_json(method, path, obj=None, timeout=20):
    data = None
    headers = {}
    if obj is not None:
        data = json.dumps(obj).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(_HTTP_BASE + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", "replace")
    return json.loads(raw) if raw else {}

TOOL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADB_CANDIDATES = [
    os.path.join(TOOL_DIR, "adb", "adb.exe"),
    os.path.join(TOOL_DIR, "scrcpy", "adb.exe"),
]
PHONE_DIR = "/sdcard/Pictures/yolo_cap"   # 推回相册的目标目录（英文路径更稳）


def log(msg):
    print(msg, flush=True)


def find_adb():
    for c in ADB_CANDIDATES:
        if os.path.isfile(c):
            return c
    return ""


def list_devices():
    adb = find_adb()
    if not adb:
        log("[错误] 未找到内置 adb，请完整解压工具后再试。")
        return []
    try:
        p = subprocess.run([adb, "devices", "-l"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                           timeout=15)
        out = p.stdout or ""
    except Exception as e:
        log("[错误] 无法执行 adb: %s" % e)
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


def _dev_cmd(adb, dev):
    if dev:
        return [adb, "-s", dev]
    return [adb]


def screencap(adb, dev, png_path):
    cmd = _dev_cmd(adb, dev) + ["exec-out", "screencap", "-p"]
    with open(png_path, "wb") as fh:
        subprocess.run(cmd, stdout=fh, stderr=subprocess.DEVNULL)


def push_back(adb, dev, local, remote):
    cmd = _dev_cmd(adb, dev) + ["push", local, remote]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=60)
        return True
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="真机(adb)识别引擎（离线）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("list", help="列出已连接设备")
    sp.set_defaults(func=_cmd_list)

    shot = sub.add_parser("shot", help="仅真机截屏采集（不做推理）")
    shot.add_argument("--device", default="")
    shot.add_argument("--out", required=True)
    shot.add_argument("--name", default="")
    shot.add_argument("--loop", type=int, default=1)
    shot.add_argument("--interval", type=float, default=1.0)
    shot.set_defaults(func=_cmd_shot)

    cap = sub.add_parser("cap", help="截图识别")
    cap.add_argument("--device", default="", help="设备 serial（缺省用唯一设备）")
    cap.add_argument("--weights", required=True)
    cap.add_argument("--out", required=True)
    cap.add_argument("--conf", type=float, default=0.25)
    cap.add_argument("--imgsz", type=int, default=640)
    cap.add_argument("--run-device", default="cpu")
    cap.add_argument("--loop", type=int, default=1)
    cap.add_argument("--interval", type=float, default=3.0)
    cap.add_argument("--back", type=int, default=0)
    cap.add_argument("--frame", default="")
    cap.set_defaults(func=_cmd_cap)

    overlay = sub.add_parser("overlay", help="真机实时检测：驱动 SGOCR 设备端悬浮窗标注（不用截图到电脑）")
    overlay.add_argument("--device", default="", help="设备 serial（缺省用唯一设备）")
    overlay.add_argument("--model", default="", help="本机 ncnn 模型 zip（可选；不传则用设备上已有默认模型）")
    overlay.add_argument("--capture", default="", help="截图后端：mp/root/shizuku/assistant（缺省用设备当前）")
    overlay.add_argument("--stop", action="store_true", help="停止设备端实时检测")
    overlay.set_defaults(func=_cmd_overlay)

    a = ap.parse_args(argv)
    return a.func(a)


def _cmd_list(a):
    devs = list_devices()
    if not devs:
        log("[提示] 未检测到已连接设备。请先用 adb 或数据线连接手机/模拟器并开启 USB 调试。")
        print("DEV_COUNT=0", flush=True)
        return 0
    for serial, model in devs:
        log("DEVICE %s\t%s" % (serial, model))
    print("DEV_COUNT=%d" % len(devs), flush=True)
    return 0


def _cmd_shot(a):
    """真机采集：仅截屏保存，不做推理。"""
    adb = find_adb()
    devs = list_devices()
    if not devs:
        log("[错误] 未检测到已连接设备。请连接手机/模拟器并开启 USB 调试后重试。")
        return 1
    dev = a.device
    if not dev:
        dev = devs[0][0]
        log("[信息] 自动选择设备: %s" % dev)
    if dev not in [s for s, _ in devs]:
        log("[错误] 指定的设备 %s 不在已连接列表" % dev)
        return 1
    os.makedirs(a.out, exist_ok=True)
    log("[开始] 真机截屏采集 设备=%s  次数=%s  间隔 %.1fs" % (
        dev, ("无限(由GUI停止)" if a.loop == 0 else "共%d次" % a.loop), a.interval))
    i = 0
    while a.loop == 0 or i < a.loop:
        i += 1
        name = a.name or ("adb_%d.png" % int(time.time() * 1000))
        p = os.path.join(a.out, name)
        try:
            screencap(adb, dev, p)
        except Exception as e:
            log("[错误] 第%d张截图失败: %s" % (i, e))
            return 1
        log("[保存] %s" % p)
        print("SHOT_PATH=%s" % p, flush=True)
        if a.loop != 0 and i >= a.loop:
            break
        if a.interval > 0:
            time.sleep(a.interval)
    log("[完成] 真机采集 %d 张 → %s" % (i, a.out))
    print("SHOT_N=%d" % i, flush=True)
    return 0


def _cmd_cap(a):
    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["HF_HUB_OFFLINE"] = "1"

    adb = find_adb()
    devs = list_devices()
    if not devs:
        log("[错误] 未检测到已连接设备。请连接手机/模拟器并开启 USB 调试后重试。")
        return 1
    dev = a.device
    if not dev:
        dev = devs[0][0]
        log("[信息] 自动选择设备: %s" % dev)
    if dev not in [s for s, _ in devs]:
        log("[错误] 指定的设备 %s 不在已连接列表 %s" % (dev, [s for s, _ in devs]))
        return 1

    if not os.path.isfile(a.weights):
        log("[错误] 模型不存在: %s" % a.weights)
        return 1
    os.makedirs(a.out, exist_ok=True)

    if not base.ensure_ultralytics():
        return 1
    from ultralytics import YOLO
    log("[加载] 模型 %s ..." % os.path.basename(a.weights))
    model = YOLO(a.weights)
    names = model.names

    frame_base = a.frame or time.strftime("%H%M%S")
    frame = 0
    cap_png = os.path.join(a.out, "_screen.png")
    log("[开始] 真机识别 设备=%s  模式=%s" % (
        dev, ("无限(由GUI停止)" if a.loop == 0 else "共%d次" % a.loop)))
    log("连续间隔 %.1f 秒，推回相册=%d" % (a.interval, a.back))
    if a.back:
        subprocess.run(_dev_cmd(adb, dev) + ["shell", "mkdir", "-p", PHONE_DIR],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 预创建推回目录一次
    try:
        screencap(adb, dev, cap_png)
    except Exception as e:
        log("[错误] 截图失败: %s" % e)
        return 1

    n = 0
    while a.loop == 0 or frame < a.loop:
        frame += 1
        try:
            screencap(adb, dev, cap_png)
        except Exception as e:
            log("[警告] 第%d帧截图失败: %s" % (frame, e))
            time.sleep(a.interval)
            continue
        try:
            r = model.predict(cap_png, conf=a.conf, imgsz=a.imgsz,
                              device=a.run_device, save=False)[0]
        except Exception as e:
            log("[警告] 第%d帧推理失败: %s" % (frame, e))
            time.sleep(a.interval)
            continue

        boxes = r.boxes
        cnt = 0 if boxes is None else len(boxes)
        # 输出检测摘要
        dets = []
        if boxes is not None and len(boxes) > 0:
            data = boxes.data.cpu().numpy()  # N x (x1,y1,x2,y2,conf,cls)
            for row in data:
                x1, y1, x2, y2, conf, cls = row.tolist()
                cname = names.get(int(cls), str(int(cls)))
                dets.append("%s %.2f(%.0f,%.0f,%.0f,%.0f)" % (
                    cname, conf, x1, y1, x2, y2))
        log("[帧%d] 目标 %d 个 | %s" % (frame, cnt, "  ".join(dets)))

        out_name = "cap#%s#%03d#%d_pred.jpg" % (frame_base, frame, cnt)
        out_p = os.path.join(a.out, out_name)
        vis = r.plot()
        import cv2
        cv2.imwrite(out_p, vis)
        n += 1
        log("[保存] %s" % out_p)
        if a.back:
            push_back(adb, dev, out_p, PHONE_DIR + "/" + out_name)
            log("[推回] -> %s/%s" % (PHONE_DIR, out_name))

        if a.loop != 0 and frame >= a.loop:
            break
        if a.loop == 0:
            time.sleep(a.interval)
        elif a.interval > 0:
            time.sleep(a.interval)

    log("[完成] 真机识别 %d 帧 → %s" % (n, a.out))
    print("CAP_N=%d" % n, flush=True)
    return 0


def _cmd_overlay(a):
    """真机实时检测：驱动自家 SGOCR 在设备端悬浮窗标注，不截图到电脑。
    链路：adb reverse → 拉起/校验 SGOCR HTTP(9530) → 可导入 ncnn zip → live_config start/stop。
    """
    st = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    adb = find_adb()
    devs = list_devices()
    if not devs:
        log("[错误] 未检测到已连接设备。请连接手机/模拟器并开启 USB 调试后重试。")
        return 1
    dev = a.device
    if not dev:
        dev = devs[0][0]
        log("[信息] 自动选择设备: %s" % dev)
    if dev not in [s for s, _ in devs]:
        log("[错误] 指定的设备 %s 不在已连接列表" % dev)
        return 1

    # 1) adb reverse：把设备端 9530 映射到本机 127.0.0.1:9530
    subprocess.run(_dev_cmd(adb, dev) + ["reverse", "tcp:%d" % SGOCR_PORT, "tcp:%d" % SGOCR_PORT],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=st)
    # 2) 尝试拉起 SGOCR 的 HTTP 服务（可外部冷启动）；不再起 MainActivity 以免抢焦点
    subprocess.run(_dev_cmd(adb, dev) + ["shell", "am", "startservice", "-n", "%s/.OcrHttpService" % SGOCR_PKG],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=st)
    time.sleep(0.8)

    health = None
    for _ in range(3):
        try:
            health = _http_json("GET", "/health")
            break
        except Exception:
            time.sleep(1.0)
    if health is None:
        log("[错误] 无法连接设备端 SGOCR HTTP 服务(%d)。请先在手机/模拟器上打开「SGOCR」应用，并确保已授予悬浮窗/存储/截图所需权限后重试。" % SGOCR_PORT)
        return 1
    log("[SGOCR] 设备端服务在线 port=%s" % health.get("port", SGOCR_PORT))

    if a.stop:
        try:
            r = _http_json("POST", "/live_config", {"stop": True})
            log("[停止] 已发送停止指令 running=%s" % r.get("running"))
        except Exception as e:
            log("[错误] 停止指令发送失败: %s" % e)
            return 1
        return 0

    # 3) 需要导入 ncnn 模型 zip？(优先用设备已有默认模型)
    if a.model:
        if not os.path.isfile(a.model):
            log("[错误] 本机模型不存在: %s" % a.model)
            return 1
        if a.model.lower().endswith(".zip"):
            bname = os.path.basename(a.model)
            remote = "/sdcard/Download/" + bname
            log("[导入] push %s -> %s" % (a.model, remote))
            if not push_back(adb, dev, a.model, remote):
                log("[错误] push 模型到设备失败")
                return 1
            imp = {"path": remote, "name": os.path.splitext(bname)[0],
                   "version": "", "imgsz": 640, "config": "", "set_default": True}
            try:
                r = _http_json("POST", "/import_model", imp)
            except Exception as e:
                log("[错误] 导入模型调用失败: %s" % e)
                return 1
            if not r.get("success"):
                log("[错误] 模型导入失败：%s" % (r.get("message") or r))
                return 1
            log("[导入] 模型已导入: %s  classes=%s  (count=%s)" % (r.get("name"), r.get("classes"), r.get("count")))
        else:
            log("[提示] %s 不是 ncnn zip，按设备当前默认模型处理（未导入）。" % os.path.basename(a.model))

    # 4) 启动设备端实时检测 + 悬浮窗画框
    lc = {"yolo": 1, "draw": 1, "models": "all", "start": True}
    if a.capture:
        lc["capture"] = a.capture
    try:
        r = _http_json("POST", "/live_config", lc)
    except Exception as e:
        log("[错误] 启动实时检测失败: %s" % e)
        return 1
    if r.get("pending"):
        log("[启动] SGOCR 缺权限，已在手机端弹出授权申请：")
        log("  %s" % (r.get("pending_msg") or "请按手机屏幕提示完成悬浮窗/截图授权，完成后自动开始"))
        return 0
    if r.get("running"):
        log("[启动] 设备端实时检测已启动 running=true capture=%s" % r.get("capture"))
        log("  YOLO=%s draw=%s model_count=%s —— 检测框已在手机悬浮窗上实时标注，不需截图到电脑。" % (
            r.get("yolo"), r.get("draw"), r.get("model_count")))
        log("  本命令即刻返回；持续检测在设备端进行，结束请在本工具点“停止”或向 SGOCR 发 /live_config stop=1。")
        return 0
    log("[错误] 实时检测未启动：%s" % json.dumps(r, ensure_ascii=False))
    return 1


if __name__ == "__main__":
    sys.exit(main())