#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""数据集工厂：把标注好的图片目录生成 ultralytics 训练所需的结构。

输入：
  --images  图片目录（内含 .jpg/.png 等 + 同名 .txt 标签）
  --classes classes.txt（每行一个类别名，行号=类别id）
  --out     输出数据集目录（生成 images/train, images/val, labels/train, labels/val, data.yaml）
  --val     验证集比例（默认 0.2）

输出 data.yaml 路径，供训练引擎使用。
"""
import argparse
import glob
import os
import random
import shutil


def log(m):
    print(m, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--labels", default="", help="标签目录（缺省=与图片同目录）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", type=float, default=0.2)
    a = ap.parse_args(argv)

    if not os.path.isdir(a.images):
        log("[错误] 图片目录不存在: %s" % a.images)
        return 1
    if not os.path.isfile(a.classes):
        log("[错误] classes.txt 不存在: %s" % a.classes)
        return 1

    names = [ln.strip().lstrip("\ufeff") for ln in open(a.classes, encoding="utf-8") if ln.strip()]
    if not names:
        log("[错误] classes.txt 为空，请先添加类别")
        return 1
    # 类别必须 0 开始连续
    nc = len(names)
    log("[信息] 类别(%d): %s" % (nc, ", ".join(names)))

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    imgs = sorted([f for f in glob.glob(os.path.join(a.images, "*.*"))
                   if f.lower().endswith(exts)])
    if not imgs:
        log("[错误] 图片目录没有图片文件")
        return 1

    # 过滤出有标签的图片（标签在 --labels 目录或与图同目录 .txt）
    labeled = []
    for img in imgs:
        base = os.path.splitext(img)[0]
        lab = (os.path.join(a.labels, os.path.basename(base) + ".txt")
               if a.labels else base + ".txt")
        if os.path.isfile(lab) and os.path.getsize(lab) > 0:
            labeled.append(img)
    if not labeled:
        log("[错误] 没有找到带标签的图片（标签=与图片同名的 .txt 且非空）")
        return 1
    random.seed(0)
    random.shuffle(labeled)
    n_val = max(1, int(len(labeled) * a.val))
    n_val = min(n_val, len(labeled) - 1) if len(labeled) > 1 else 0
    val_set = labeled[:n_val] if n_val else []
    train_set = labeled[n_val:] if n_val else labeled

    # 构建目录
    def make(*p):
        d = os.path.join(a.out, *p)
        os.makedirs(d, exist_ok=True)
        return d

    # 重建前排空旧的 train/val 划分，避免删除/移除的图片副本残留导致训练用了旧数据
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            d = os.path.join(a.out, split, sub)
            if os.path.isdir(d):
                shutil.rmtree(d)

    for split, lst in (("train", train_set), ("val", val_set)):
        imd = make(split, "images")
        lad = make(split, "labels")
        for img in lst:
            shutil.copy2(img, os.path.join(imd, os.path.basename(img)))
            base = os.path.splitext(img)[0]
            lab = (os.path.join(a.labels, os.path.basename(base) + ".txt")
                   if a.labels else base + ".txt")
            dst = os.path.join(lad, os.path.basename(lab))
            # 清洗 BOM，保证 ultralytics 能正确解析标签
            with open(lab, "r", encoding="utf-8-sig", errors="ignore") as fh:
                text = fh.read().lstrip("\ufeff")
            with open(dst, "w", encoding="utf-8") as fh:
                fh.write(text)

    yaml_path = os.path.join(a.out, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as fh:
        fh.write("path: %s\n" % os.path.abspath(a.out).replace("\\", "/"))
        fh.write("train: train/images\n")
        fh.write("val: val/images\n")
        fh.write("names:\n")
        for i, n in enumerate(names):
            fh.write("  %d: %s\n" % (i, n))
    log("[完成] 数据集: train=%d val=%d（共 %d 张有标签）" % (len(train_set), len(val_set), len(labeled)))
    log("[完成] data.yaml=%s" % yaml_path)
    print("DATA_YAML=%s" % yaml_path, flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())