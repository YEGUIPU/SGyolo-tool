#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""SAM / 检测框 自动标注引擎（独立子进程）。

GUI 不 import ultralytics/SAM，而是通过命令行参数调用本引擎；本引擎内才真正
import ultralytics 与 SAM2，与 GUI 严格解耦。

完全离线设计：本引擎绝不联网下载权重。用户必须提供本地检测权重(det_model)，
以及（仅 seg 模式需要）本地 SAM 权重或使用内置的 sam2.1_hiera_small 权重。
输入图片与权重都在本机。

两种标注模式（--mode）：
  fast（推荐，可到一秒数张）：只用 YOLO 检测出边界框，直接写标签，不跑分割。
       对「单类、每张一个目标」的简单图足够快，输出即可用于训练。
  seg（精确，但慢）：YOLO 检测 + SAM2 分割，输出贴合物体的掩码。
       CPU 下每张约 7~10 秒，边缘精确，适合需要语义分割的训练集。
  fast 模式不需要 SAM 权重；seg 模式可用内置 sam2.1_hiera_small 或用户自选权重。

输出：
  每张图同名 .txt 标签 + 一份 classes.txt（类别名，行号=类别 id）。
  - default --format poly：YOLO 分割格式，每行 "<cls> <poly 归一化点对>"
    （fast 模式下把检测框转成 4 点多边形；seg 模式下为 SAM 掩码多边形）
  - 若 --format bbox：输出检测框标签（fast 直接用检测框；seg 把掩码转外接框）

用法：
  python annotate_engine.py --images IMG_DIR --det DET.pt --out OUT_DIR
                            [--mode fast|seg] [--sam SAM.pt|auto]
                            [--format poly|bbox] [--conf 0.25] [--imgsz 640]
                            [--max-det 100] [--classes 0,1] [--device cpu]

退出码：0 成功；非 0 失败。成功后输出 ANNOTATED_N=<数量>。
"""
import argparse
import glob
import os
import sys

import base  # noqa: E402  （与 infer/convert/train 引擎一致，顶层导入；子进程 sys.path[0]=src）


def log(msg):
    print(msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="SAM / 检测框 自动标注引擎（离线）")
    ap.add_argument("--images", required=True, help="待标注图片所在目录")
    ap.add_argument("--det", required=True,
                    help="本地 YOLO 权重 .pt / .onnx，或 ncnn 模型目录（含 best_ncnn.param + best_ncnn.bin，自动走本地 ncnn 推理）")
    ap.add_argument("--out", required=True, help="标签输出目录")
    ap.add_argument("--mode", choices=["fast", "seg"], default="fast",
                    help="fast=仅检测框(快,免SAM); seg=YOLO+SAM2精确分割(慢)")
    ap.add_argument("--sam", default="auto",
                    help="SAM 权重 .pt；'auto'=使用内置 sam2.1_hiera_small（仅 seg 需要）")
    ap.add_argument("--format", default="poly", choices=["poly", "bbox"], help="标签格式")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--classes", default="", help="可选：仅标注这些类别，逗号分隔")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)

    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "offline"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["ULTRALYTICS_HUB_API_KEY"] = "None"

    if not os.path.isdir(a.images):
        log("[错误] 图片目录不存在: %s" % a.images)
        return 1
    # ★ 2026-09-03：--det 支持两种形态——模型文件(.pt/.onnx) 或 ncnn 模型目录(param+bin)
    det_is_ncnn_dir = os.path.isdir(a.det) and \
        os.path.exists(os.path.join(a.det, "best_ncnn.param")) and \
        os.path.exists(os.path.join(a.det, "best_ncnn.bin"))
    if not os.path.isfile(a.det) and not det_is_ncnn_dir:
        log("[错误] 检测权重不存在/不完整: %s（请提供本地 .pt/.onnx，或含 best_ncnn.param+bin 的 ncnn 目录）" % a.det)
        return 1
    if a.mode == "seg":
        if a.sam.lower() != "auto" and not os.path.isfile(a.sam):
            log("[错误] SAM 权重不存在: %s（离线模式不下载，请提供本地 .pt）" % a.sam)
            return 1
    os.makedirs(a.out, exist_ok=True)

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    imgs = [f.replace("\\", "/") for f in
            glob.glob(os.path.join(a.images, "**", "*.*"), recursive=True)
            if f.lower().endswith(exts)]
    imgs.sort()
    if not imgs:
        log("[错误] 图片目录下没有图片文件")
        return 1
    log("[信息] 找到 %d 张图片 → %s 模式自动标注…" % (len(imgs), "检测框(快速)" if a.mode == "fast" else "SAM2分割(精确)"))

    import numpy as np

    cls = None
    if a.classes.strip():
        cls = [int(x) for x in a.classes.replace("，", ",").split(",") if x.strip()]

    log("[信息] det_model=%s  模式=%s  格式=%s" % (a.det, a.mode, a.format))

    if det_is_ncnn_dir:
        # ★ 2026-09-03：ncnn 模型目录 → 本地 ncnn 推理（免 ultralytics/免 pt）
        if a.mode == "seg":
            log("[错误] ncnn 模型不支持 seg(SAM) 模式，请用 --mode fast 或提供 .pt 权重")
            return 1
        names = _ncnn_class_names(a.det)
        if names:
            with open(os.path.join(a.out, "classes.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(names))
            log("[信息] 已写出类别名 classes.txt（%d 类）" % len(names))
            # ★ 同步到数据集根 classes.txt（GUI「类别管理」面板从这里读——若 out 是 labels/，
            #   父目录含 images/ 即数据集根，自动覆盖同名文件让 GUI 立刻看到新类名）。
            try:
                parent = os.path.abspath(os.path.dirname(a.out))
                if os.path.isdir(os.path.join(parent, "images")) and \
                   os.path.abspath(a.out) != parent:
                    parent_cls = os.path.join(parent, "classes.txt")
                    if not os.path.exists(parent_cls) or \
                       open(parent_cls, encoding="utf-8").read().strip() != "\n".join(names):
                        with open(parent_cls, "w", encoding="utf-8") as fh2:
                            fh2.write("\n".join(names))
                        log("[信息] 同步类别名 → %s（GUI 类别管理面板读取此处）" % parent_cls)
            except Exception as e:
                log("[警告] 同步数据集根 classes.txt 失败: %s" % e)
        else:
            log("[警告] ncnn 目录里没有 metadata.yaml/classes.txt，类别名未知，将用 class_0..N 占位")
        labeled = _run_ncnn_fast(a, imgs, cls, names)
    else:
        if not base.ensure_ultralytics():
            return 1
        from ultralytics import YOLO
        # 类别名文件 classes.txt
        try:
            det = YOLO(a.det)
            names = list(det.names.values())
            with open(os.path.join(a.out, "classes.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(names))
            log("[信息] 已写出类别名 classes.txt（%d 类）" % len(names))
        except Exception as e:
            log("[警告] 未能读取检测模型类别名: %s" % e)
        # 跑 YOLO 检测，逐图写标签
        labeled = 0
        if a.mode == "fast":
            labeled = _run_fast(a, imgs, cls)
        else:
            labeled = _run_seg(a, imgs, cls)

    label_files = [f for f in glob.glob(os.path.join(a.out, "*.txt"))
                   if os.path.basename(f).lower() != "classes.txt"]
    log("[完成] 生成标签 %d 个 → %s" % (len(label_files), a.out))
    try:
        labeled = len(label_files)
    except Exception:
        pass
    print("ANNOTATED_N=%d" % labeled, flush=True)
    print("ANNOTATED_OUT=%s" % a.out, flush=True)
    return 0


def _ncnn_class_names(det_dir):
    """从 ncnn 模型目录读类别名：metadata.yaml 的 names 段优先，回退 classes.txt。
    迷雾大陆 zip 由 ultralytics 导出，metadata.yaml 形如：\n  names:\n    0: 射手\n    1: 怪物"""
    import re
    meta = os.path.join(det_dir, "metadata.yaml")
    if os.path.exists(meta):
        out = {}
        try:
            for line in open(meta, encoding="utf-8", errors="ignore"):
                m = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", line.rstrip("\n"))
                if m:
                    out[int(m.group(1))] = m.group(2).strip().strip('"\'')
        except Exception:
            out = {}
        if out:
            return [out[k] for k in sorted(out)]
    ctxt = os.path.join(det_dir, "classes.txt")
    if os.path.exists(ctxt):
        return [l.strip() for l in open(ctxt, encoding="utf-8") if l.strip()]
    return None


def _run_ncnn_fast(a, imgs, cls, names):
    """fast × ncnn：本地 ncnn 推理（letterbox→YOLO26 无obj 输出→NMS→标签）。

    适配 ultralytics 导出的单输出 ncnn 模型：out0 布局 (4+nc, 8400)，
    前 4 行 = cx,cy,w,h（640 输入空间像素），后 nc 行 = sigmoid 类别概率。
    输出标签与 _run_fast 完全一致（bbox=cls cx cy w h 归一化 / poly=4 点）。"""
    import ncnn
    from PIL import Image
    det_dir = a.det
    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    if net.load_param(os.path.join(det_dir, "best_ncnn.param")) != 0 or \
       net.load_model(os.path.join(det_dir, "best_ncnn.bin")) != 0:
        log("[错误] ncnn 模型加载失败: %s" % det_dir)
        return 0
    imgsz = a.imgsz or 640
    conf = a.conf
    log("[加载] ncnn 模型就绪：%s（imgsz=%d, conf=%.2f, iou=%.2f）" % (det_dir, imgsz, conf, a.iou))
    n = 0
    for idx, img in enumerate(imgs, 1):
        stem = os.path.splitext(os.path.basename(img))[0]
        try:
            im = Image.open(img).convert("RGB")
            W, H = im.size
            if W <= 0 or H <= 0:
                continue
            # letterbox 到 imgsz×imgsz（ultralytics 同款：等比缩放 + 灰边 114 居中）
            r = min(imgsz / W, imgsz / H)
            nw, nh = max(1, round(W * r)), max(1, round(H * r))
            dx, dy = (imgsz - nw) // 2, (imgsz - nh) // 2
            canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
            canvas.paste(im.resize((nw, nh), Image.LANCZOS), (dx, dy))
            mat_in = ncnn.Mat.from_pixels(canvas.tobytes(), ncnn.Mat.PixelType.PIXEL_RGB, imgsz, imgsz)
            mat_in.substract_mean_normalize([0.0, 0.0, 0.0], [1 / 255.0] * 3)
            ex = net.create_extractor()
            ex.input("in0", mat_in)
            out = ncnn.Mat()
            if ex.extract("out0", out) != 0:
                log("[跳过] %s 推理失败" % stem)
                continue
            arr = out.numpy()
            arr = arr.reshape(arr.shape[0], -1) if arr.ndim > 2 else arr
            if arr.shape[0] < 5:
                continue
            # 收集候选（640 空间）
            xs, cs, ss = [], [], []
            nc = arr.shape[0] - 4
            for i in range(arr.shape[1]):
                cx, cy, w, h = arr[0, i], arr[1, i], arr[2, i], arr[3, i]
                if w <= 0 or h <= 0:
                    continue
                cl = arr[4:, i]
                cid = int(cl.argmax())
                sc = float(cl[cid])
                if sc < conf:
                    continue
                if cls is not None and cid not in cls:
                    continue
                xs.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                cs.append(cid)
                ss.append(sc)
            keep = _ncnn_nms(xs, ss, cs, a.iou) if xs else []
            lines = []
            for k in keep:
                x1, y1, x2, y2 = xs[k]
                cid = cs[k]
                # 逆 letterbox → 原图像素，clip
                x1o = max(0.0, min(float(W), (x1 - dx) / r))
                y1o = max(0.0, min(float(H), (y1 - dy) / r))
                x2o = max(0.0, min(float(W), (x2 - dx) / r))
                y2o = max(0.0, min(float(H), (y2 - dy) / r))
                if x2o - x1o < 1.0 or y2o - y1o < 1.0:
                    continue
                cx = (x1o + x2o) / 2 / W
                cy = (y1o + y2o) / 2 / H
                bw = (x2o - x1o) / W
                bh = (y2o - y1o) / H
                if a.format == "poly":
                    xs4 = [x1o / W, x2o / W, x2o / W, x1o / W]
                    ys4 = [y1o / H, y1o / H, y2o / H, y2o / H]
                    pts = " ".join("%.6f %.6f" % p for p in zip(xs4, ys4))
                    lines.append("%d %s" % (cid, pts))
                else:
                    lines.append("%d %.6f %.6f %.6f %.6f" % (cid, cx, cy, bw, bh))
            _write_txt(os.path.join(a.out, stem + ".txt"), lines)
            if lines:
                n += 1
        except Exception as e:
            log("[跳过] %s 处理异常: %s" % (stem, e))
        if idx % 20 == 0 or idx == len(imgs):
            log("[进度] %d/%d 张，已标注 %d 张" % (idx, len(imgs), n))
    log("[完成] ncnn 检测框标注：%d 张" % n)
    return n


def _ncnn_nms(xs, ss, cs, iou_threshold):
    """按类标准 NMS（同类间按分数降序贪心抑制 IoU>threshold），返回保留下标（保持输入顺序）。"""
    import numpy as np
    if not xs:
        return []
    arr = np.array(xs, dtype=np.float64)
    sc = np.array(ss, dtype=np.float64)
    keep_all = []
    for cid in sorted(set(cs)):
        idx = [i for i, c in enumerate(cs) if c == cid]
        if not idx:
            continue
        sub = np.array(idx, dtype=int)
        o = sub[np.argsort(-sc[sub])]
        keep = []
        while o.size > 0:
            i = int(o[0])
            keep.append(i)
            if o.size == 1:
                break
            xx1 = np.maximum(arr[i, 0], arr[o[1:], 0])
            yy1 = np.maximum(arr[i, 1], arr[o[1:], 1])
            xx2 = np.minimum(arr[i, 2], arr[o[1:], 2])
            yy2 = np.minimum(arr[i, 3], arr[o[1:], 3])
            iw = np.maximum(0.0, xx2 - xx1)
            ih = np.maximum(0.0, yy2 - yy1)
            inter = iw * ih
            ai = (arr[i, 2] - arr[i, 0]) * (arr[i, 3] - arr[i, 1])
            ao = (arr[o[1:], 2] - arr[o[1:], 0]) * (arr[o[1:], 3] - arr[o[1:], 1])
            iou = inter / (ai + ao - inter + 1e-12)
            o = o[1:][iou <= iou_threshold]
        keep_all.extend(keep)
    return sorted(keep_all)


def _run_fast(a, imgs, cls):
    """fast：仅 YOLO 检测框，直接写标签。速度快，免 SAM。"""
    if not base.ensure_ultralytics():
        return 1
    from ultralytics import YOLO
    log("[加载] 检测模型…")
    det = YOLO(a.det)
    n = 0
    for idx, img in enumerate(imgs, 1):
        r = det.predict(img, conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                        max_det=a.max_det, classes=cls, device=a.device)[0]
        stem = os.path.splitext(os.path.basename(img))[0]
        lines = []
        for bi in _dedup_indexes(r.boxes.xyxy, r.boxes.cls):
            box = r.boxes.xyxy[bi]
            cid = r.boxes.cls[bi]
            x1, y1, x2, y2 = (float(t) for t in box.tolist())
            W, H = r.orig_shape[1], r.orig_shape[0]
            if W <= 0 or H <= 0:
                continue
            cx = (x1 + x2) / 2 / W
            cy = (y1 + y2) / 2 / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            if a.format == "poly":
                # 4 点矩形多边形（左上起顺时针）
                xs = [x1 / W, x2 / W, x2 / W, x1 / W]
                ys = [y1 / H, y1 / H, y2 / H, y2 / H]
                pts = " ".join("%.6f %.6f" % p for p in zip(xs, ys))
                lines.append("%d %s" % (int(cid), pts))
            else:
                lines.append("%d %.6f %.6f %.6f %.6f" % (int(cid), cx, cy, bw, bh))
        _write_txt(os.path.join(a.out, stem + ".txt"), lines)
        if lines:
            n += 1
        if idx % 20 == 0 or idx == len(imgs):
            log("[进度] %d/%d 张，已标注 %d 张" % (idx, len(imgs), n))
    log("[完成] fast 检测框标注：%d 张" % n)
    return n


def _write_txt(path, lines):
    with open(path, "w", encoding="utf-8") as fh:
        if lines:
            fh.write("\n".join(lines) + "\n")


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ba = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ba - inter + 1e-12)


def _inter_area(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _dedup_indexes(xyxys, clss, iou_threshold=0.6, contain_threshold=0.8):
    """去除重复/明显重叠的同类检测框，稳定保留先出现的框。

    YOLO 的 NMS 只按 IoU>0.45 合并"完全相同"的框，因此"大框内套的小盒"、或中等
    重叠的同类框（IoU 远低于 0.45）会存活，导致自动标注里出现重叠框/嵌套框。
    这里额外按两条规则去重：
      1) 与已保留框同类且 IoU≥iou_threshold   → 视作重复；
      2) 同类且小框面积≥contain_threshold 落在已保留大框内 → 视作嵌套重复，去掉小框。
    """
    xs = [b.tolist() for b in xyxys]
    cs = [int(c) for c in clss]
    keep = []
    for i in range(len(xs)):
        dup = False
        ai = xs[i]
        ai_area = max(1.0, (ai[2] - ai[0]) * (ai[3] - ai[1]))
        for j in keep:
            if cs[j] != cs[i]:
                continue
            bj = xs[j]
            inter = _inter_area(ai, bj)
            if inter <= 0:
                continue
            bj_area = max(1.0, (bj[2] - bj[0]) * (bj[3] - bj[1]))
            if inter / (ai_area + bj_area - inter + 1e-12) >= iou_threshold:
                dup = True
                break
            if inter / min(ai_area, bj_area) >= contain_threshold:
                dup = True
                break
        if not dup:
            keep.append(i)
    return keep


def _run_seg(a, imgs, cls):
    """seg：YOLO 检测 + SAM2 分割，输出贴合物体的多边形/掩码。精确但慢。"""
    import numpy as np
    if not base.ensure_ultralytics():
        return 1
    from ultralytics import YOLO

    log("[加载] 检测模型…")
    det = YOLO(a.det)

    # 定位 SAM 权重
    sam_ckpt = a.sam
    if sam_ckpt.lower() == "auto":
        builtin = ""
        try:
            builtin = base.find_sam2_weight()
        except Exception:
            pass
        if not builtin:
            builtin = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "assets", "SAM2_weights", "sam2.1_hiera_small.pt")
        if os.path.isfile(builtin):
            sam_ckpt = builtin
            log("[信息] 使用内置 SAM2 权重: %s" % os.path.basename(builtin))
        else:
            log("[错误] 未找到内置 SAM2 权重，请用 --sam 指定本地权重")
            return 0
    elif os.path.isfile(sam_ckpt):
        # 判断是 SAM2(.pt/safetensors/pth) 还是 ultralytics 的 SAM(sam_b.pt)
        if os.path.basename(sam_ckpt).lower().startswith("sam_b"):
            log("[警告] 检测到 sam_b.pt（ultralytics SAM1）。为获得最佳速度，建议使用内置 sam2.1_hiera_small。")
        log("[信息] 使用 SAM 权重: %s" % sam_ckpt)
    else:
        log("[错误] SAM 权重不存在: %s" % sam_ckpt)
        return 0

    predictor = _build_sam2_predictor(sam_ckpt, a.device)
    if predictor is None:
        return 0
    log("[加载] SAM2 图像分割器就绪")

    n = 0
    for idx, img in enumerate(imgs, 1):
        try:
            res = _seg_one_image(predictor, det, img, a, cls)
        except Exception as e:
            log("[警告] %s 标注失败: %s" % (os.path.basename(img), e))
            res = None
        stem = os.path.splitext(os.path.basename(img))[0]
        if res:
            _write_txt(os.path.join(a.out, stem + ".txt"), res)
            n += 1
        if idx % 5 == 0 or idx == len(imgs):
            log("[进度] %d/%d 张，已标注 %d 张" % (idx, len(imgs), n))
    log("[完成] seg SAM2 标注：%d 张" % n)
    return n


def _build_sam2_predictor(ckpt, device="cpu"):
    """构建 SAM2 图像预测器。返回 (predictor, model) 或 None。"""
    try:
        import torch
        import sam2
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        data_file = ckpt + (".safetensors" if not any(ckpt.lower().endswith(e) for e in (".pt", ".pth", ".safetensors")) else "")
        cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
        # 依据文件名选配置文件
        bn = os.path.basename(ckpt).lower()
        if "base_plus" in bn or "b+" in bn:
            cfg = "configs/sam2.1/sam2.1_hiera_b+.yaml"
        elif "large" in bn or "_l." in bn:
            cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        elif "small" in bn or "_s." in bn:
            cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
        log("[信息] SAM2 config=%s" % cfg)
        model = build_sam2(cfg, ckpt, device=device)
        return SAM2ImagePredictor(model)
    except Exception as e:
        log("[错误] SAM2 加载失败: %s" % e)
        import traceback
        traceback.print_exc()
        return None


def _seg_one_image(predictor, det, img, a, cls):
    """对单张图：YOLO 检测出框 → 逐个框用 SAM2 分割 → 生成标签行。"""
    import numpy as np

    r = det.predict(img, conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                    max_det=a.max_det, classes=cls, device=a.device)[0]
    if len(r.boxes) == 0:
        return []

    image = r.orig_img  # BGR numpy (H,W,3)
    H, W = image.shape[:2]
    if H <= 0 or W <= 0:
        return []

    predictor.set_image(image)
    lines = []
    for bi in _dedup_indexes(r.boxes.xyxy, r.boxes.cls):
        box = r.boxes.xyxy[bi]
        cid = r.boxes.cls[bi]
        x1, y1, x2, y2 = [max(0, min(v, dim)) for v, dim in
                          zip([float(t) for t in box.tolist()], [W, H, W, H])]
        if x2 <= x1 + 1 or y2 <= y1 + 1:
            continue
        masks, scores, _ = predictor.predict(
            point_coords=None, point_labels=None,
            box=np.array([[x1, y1, x2, y2]], dtype=np.float32),
            multimask_output=True,
        )
        cid = int(cid)
        if masks is None or len(masks) == 0:
            continue
        # 取分数最高掩码
        best = masks[np.argmax(scores)] if scores is not None and len(scores) else masks[0]
        best = best.astype(bool)
        ys, xs = np.where(best)
        if len(xs) < 10:
            continue
        if a.format == "bbox":
            xmin, xmax = xs.min(), xs.max()
            ymin, ymax = ys.min(), ys.max()
            cx = (xmin + xmax) / 2 / W
            cy = (ymin + ymax) / 2 / H
            bw = (xmax - xmin) / W
            bh = (ymax - ymin) / H
            lines.append("%d %.6f %.6f %.6f %.6f" % (cid, cx, cy, bw, bh))
        else:
            # 把掩码轮廓简化为多边形（approxPolyDP）
            mask_uint8 = (best * 255).astype(np.uint8)
            contours, _ = cv2_findContours(mask_uint8)
            if not contours:
                continue
            contour = max(contours, key=cv2_contourArea)
            if cv2_contourArea(contour) < 5:
                continue
            eps = 1.0
            poly = cv2_approxPolyDP(contour, eps, True)
            poly = poly.reshape(-1, 2)
            # 归一化 + 限 30 点以内（YOLO 训练常用的点数上限，超出可加大 eps 重轮廓）
            if len(poly) > 50:
                eps = max(2.0, float(cv2_arcLength(contour, True)) * 0.01)
                poly = cv2_approxPolyDP(contour, eps, True).reshape(-1, 2)
            pts = " ".join("%.4f %.4f" % (px / W, py / H) for px, py in poly[:64])
            lines.append("%d %s" % (cid, pts))
    return lines


# ---- opencv 辅助（延迟导入，避免 fast 模式拖慢启动） ----
def cv2_findContours(mask):
    import cv2
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


def cv2_contourArea(cnt):
    import cv2
    return cv2.contourArea(cnt)


def cv2_approxPolyDP(cnt, eps, closed):
    import cv2
    return cv2.approxPolyDP(cnt, eps, closed)


def cv2_arcLength(cnt, closed):
    import cv2
    return cv2.arcLength(cnt, closed)


if __name__ == "__main__":
    sys.exit(main())