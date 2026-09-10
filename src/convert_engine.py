#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""导出引擎（由 envs310 python 独立运行）。支持：
  .pt -> ncnn      （走 ultralytics 内置 ncnn 导出）
  .onnx -> ncnn    （onnxsim 精简 + pnnx 转换）
  .pt -> onnx      （ultralytics 导出）
产物写回 out_dir，并打包 zip。退出码 0 成功。
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    print(msg, flush=True)


def _find_pnnx():
    env_exe = sys.executable
    cand = os.path.join(os.path.dirname(env_exe), "Scripts", "pnnx.exe")
    if os.path.isfile(cand):
        return cand
    for c in (os.path.join(BASE_DIR, "pnnx", "pnnx.exe"),
              os.path.join(BASE_DIR, "runtime", "pybase", "Scripts", "pnnx.exe")):
        if os.path.isfile(c):
            return c
    return "pnnx"


def export_pt_ncnn(src, out_dir, imgsz, half=False):
    work = tempfile.mkdtemp(prefix="zw_ncnn_")
    name = os.path.splitext(os.path.basename(src))[0]
    tmp = os.path.join(work, os.path.basename(src))
    shutil.copy2(src, tmp)
    half_kw = ", half=True" if half else ""
    code = ("from ultralytics import YOLO;"
            "YOLO(r'%s').export(format='ncnn', device='cpu', imgsz=%s%s)" % (tmp, imgsz or 640, half_kw))
    log("[信息] ultralytics 导出 ncnn%s ..." % ("(fp16)" if half else ""))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, errors="replace")
    if r.stdout:
        log(r.stdout.strip()[-1200:])
    if r.returncode != 0:
        raise RuntimeError("pt->ncnn 失败:\n" + (r.stderr or "")[-1500:])
    model_dir = os.path.join(work, name + "_ncnn_model")
    param = glob.glob(os.path.join(model_dir, "*.ncnn.param")) or glob.glob(os.path.join(work, name + "*.ncnn.param"))
    binf = glob.glob(os.path.join(model_dir, "*.ncnn.bin")) or glob.glob(os.path.join(work, name + "*.ncnn.bin"))
    yamlf = glob.glob(os.path.join(model_dir, "*.yaml"))
    if not param or not binf:
        raise RuntimeError("未生成 ncnn param/bin")
    return {"param": param[0], "bin": binf[0], "yaml": yamlf[0] if yamlf else None}


def export_pt_onnx(src, out_dir, imgsz, half=False):
    work = tempfile.mkdtemp(prefix="zw_onnx_")
    name = os.path.splitext(os.path.basename(src))[0]
    tmp = os.path.join(work, os.path.basename(src))
    shutil.copy2(src, tmp)
    half_kw = ", half=True" if half else ""
    code = ("from ultralytics import YOLO;"
            "YOLO(r'%s').export(format='onnx', device='cpu', imgsz=%s, simplify=True%s)" % (tmp, imgsz or 640, half_kw))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, errors="replace")
    if r.stdout:
        log(r.stdout.strip()[-1200:])
    if r.returncode != 0 or not os.path.isfile(os.path.join(work, name + ".onnx")):
        raise RuntimeError("pt->onnx 失败:\n" + (r.stderr or "")[-1500:])
    return os.path.join(work, name + ".onnx")


def export_onnx_ncnn(pnnx, src, out_dir, shape):
    work = tempfile.mkdtemp(prefix="zw_onx2nc_")
    name = os.path.splitext(os.path.basename(src))[0]
    model = os.path.join(work, os.path.basename(src))
    shutil.copy2(src, model)
    # onnxsim
    sim = os.path.join(work, name + "_sim.onnx")
    code = ("import onnx,onnxsim;"
            "m=onnx.load(r'%s');m2,ok=onnxsim.simplify(m);onnx.save(m2,r'%s')" % (model, sim))
    sr = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, errors="replace")
    if sr.returncode == 0 and os.path.isfile(sim):
        model = sim
    log("[信息] pnnx 转换 ...")
    args = [pnnx, model]
    if shape.strip():
        args += ["inputshape=[%s]" % shape.strip()]
    r = subprocess.run(args, cwd=work, capture_output=True, text=True, errors="replace")
    if r.stdout:
        log(r.stdout.strip()[-1200:])
    if r.returncode != 0:
        raise RuntimeError("pnnx 失败:\n" + (r.stderr or "")[-1500:])
    param = glob.glob(os.path.join(work, "*.param"))
    binf = glob.glob(os.path.join(work, "*.bin"))
    if not param or not binf:
        raise RuntimeError("pnnx 未生成 param/bin")
    return {"param": param[0], "bin": binf[0], "yaml": None}


def main(argv=None):
    ap = argparse.ArgumentParser(description="导出引擎")
    ap.add_argument("src", help="源模型 .pt 或 .onnx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="ncnn", choices=["ncnn", "onnx"])
    ap.add_argument("--shape", default="", help="onnx inputshape，如 1,3,640,640")
    ap.add_argument("--imgsz", default="", help="pt 导出 imgsz")
    ap.add_argument("--fp16", action="store_true",
                    help="导出 fp16 半精度（仅 .pt 源有效：ncnn bin 体积减半，onnx 输出 FP16）")
    a = ap.parse_args(argv)

    src = os.path.normpath(a.src)
    if not os.path.isfile(src):
        log("[错误] 源模型不存在: %s" % src)
        return 1
    os.makedirs(a.out, exist_ok=True)
    ext = os.path.splitext(src)[1].lower()
    name = os.path.splitext(os.path.basename(src))[0]

    try:
        if a.target == "onnx":
            if ext != ".pt":
                log("[错误] 导出 onnx 需要 .pt 源")
                return 1
            if not base.ensure_ultralytics():
                return 1
            onnx_path = export_pt_onnx(src, a.out, a.imgsz, a.fp16)
            shutil.copy2(onnx_path, os.path.join(a.out, name + ".onnx"))
            log("[完成] onnx: %s" % os.path.join(a.out, name + ".onnx"))
        else:  # ncnn
            if ext == ".pt":
                if not base.ensure_ultralytics():
                    return 1
                files = export_pt_ncnn(src, a.out, a.imgsz, a.fp16)
            elif ext == ".onnx":
                if a.fp16:
                    log("[警告] --fp16 仅对 .pt 源生效（onnx→ncnn 走 pnnx，忽略 fp16）")
                files = export_onnx_ncnn(_find_pnnx(), src, a.out, a.shape)
            else:
                log("[错误] 仅支持 .pt / .onnx")
                return 1
            param_out = os.path.join(a.out, name + "_ncnn.param")
            bin_out = os.path.join(a.out, name + "_ncnn.bin")
            shutil.copy2(files["param"], param_out)
            shutil.copy2(files["bin"], bin_out)
            metadata = None
            if files.get("yaml"):
                # 原 ncnn 导出自带的 yaml（含类别 names），拷出并随 zip 打包，
                # 供设备端插件识别类别名，避免标注退化为 0/1/2 占位。
                metadata = os.path.join(a.out, "metadata.yaml")
                shutil.copy2(files["yaml"], metadata)
            zip_path = os.path.join(a.out, name + "_ncnn.zip")
            items = [p for p in (param_out, bin_out, metadata) if p]
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
                for it in items:
                    z.write(it, os.path.basename(it))
            log("[完成] ncnn 已输出:")
            for it in sorted(os.listdir(a.out)):
                p = os.path.join(a.out, it)
                if os.path.isfile(p):
                    log("   - %s (%s KB)" % (it, round(os.path.getsize(p) / 1024, 1)))
    except Exception as e:
        log("[错误] 导出失败: %s" % e)
        return 1
    log("[信息] 完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())