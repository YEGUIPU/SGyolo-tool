#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""YOLO 一体化工具 — 开发/直接运行入口。
用法：  envs310\\python.exe run.py
"""
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_TOOL_ROOT = os.path.dirname(_RUN_DIR)
LOG = os.path.join(_TOOL_ROOT, "crash.log")

# ---- 崩溃诊断：任何致命错误/异常都写 crash.log ----
try:
    import faulthandler
    _f = open(LOG, "w", encoding="utf-8")
    faulthandler.enable(file=_f)     # 原生崩溃(段错误/栈溢出)时转储 Python 栈
except Exception:
    pass


def _hook(t, v, tb):
    try:
        with open(LOG, "a", encoding="utf-8") as g:
            g.write("\n=== UNCAUGHT PYTHON EXCEPTION ===\n")
            traceback.print_exception(t, v, tb, file=g)
    except Exception:
        pass
    traceback.print_exception(t, v, tb)


sys.excepthook = _hook

if __name__ == "__main__":
    try:
        import app_qt
        app_qt.main()
    except Exception:
        try:
            with open(LOG, "a", encoding="utf-8") as g:
                g.write("\n=== MAIN FAILED ===\n")
                traceback.print_exc(file=g)
        except Exception:
            pass
        raise