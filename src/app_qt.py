#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""YOLO 一体化工具 — 主窗口（PySide6），四个页签：
  截图采集  项目管理 + 本机(全屏/框选/连续) + 真机(adb)采集 + 右侧大预览
  标注      手动画布(占满高度) + 右侧自动标注 + 数据集生成
  训练      模型训练 / 续训
  推理      本地推理 + 真机(adb) + 模型导出

分辨率自适配原则（重点，避免"换分辨率就乱"）：
  - 任何单列面板都可能超高，统一包一层 QScrollArea 兜底——放不下就滚动，绝不裁切。
  - 不用字节写死的 setMaximumWidth / 固定像素高度来限制内容，改为 splitter 拉伸与初始比例。
  - 画布/预览区放"中间主列"，上下满高，不参与会挤压它的垂直分割。
  - 启动时开启 DPI 平滑缩放 PassThrough，跨分辨率/跨缩放比例字体与控件平滑放大。
"""
import glob
import io
import os
import shutil
import subprocess
import sys
import threading

from PySide6.QtCore import Qt, QThread, QRect, QPoint, QTimer, Signal
from PySide6.QtGui import QFont, QColor, QPainter, QPixmap, QImage, QPen, QKeySequence, QShortcut, QCursor, QIcon
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QLabel, QPushButton, QLineEdit, QCheckBox, QListWidget, QListWidgetItem,
    QTextEdit, QFileDialog, QMessageBox, QGroupBox, QTabWidget, QSpinBox,
    QDoubleSpinBox, QComboBox, QSplitter, QScrollArea, QFrame, QSizePolicy, QInputDialog,
    QDialog, QDialogButtonBox, QMenu, QColorDialog, QProgressDialog, QSystemTrayIcon,
)

import base
import label
import window_overlay

TOOL_DIR = base.TOOL_DIR
SCRCPY_DIR = os.path.join(TOOL_DIR, "scrcpy")

# ---- 主题系统：暗色 / 亮色 两套可切换 ----
THEMES = {
    "dark": dict(
        bg="#0c121c", panel="#151f31", field="#1f2c42", border="#2b3c59",
        text="#e8eef7", muted="#95a8c6", accent="#3f7bff", accent2="#5a8fff",
        red="#e5484d", green="#37b06f", danger="#d64550", danger2="#a03338",
        hit="#273852", sel="#ffffff",
    ),
    "light": dict(
        bg="#eef2f7", panel="#ffffff", field="#eef2f7", border="#d5dde8",
        text="#1d2836", muted="#7587a0", accent="#2f6fed", accent2="#4d86ff",
        red="#d64550", green="#2fa964", danger="#d64550", danger2="#b03a42",
        hit="#ffffff", sel="#ffffff",
    ),
}
_ACTIVE = "dark"


def _apply_theme(name):
    global _ACTIVE, BG, PANEL, FIELD, ACCENT, TEXT, MUTED, BORDER, RED, GREEN
    global ACCENT2, DANGER, DANGER2, HIT, SEL
    c = THEMES[name]
    BG = c["bg"]; PANEL = c["panel"]; FIELD = c["field"]; ACCENT = c["accent"]
    TEXT = c["text"]; MUTED = c["muted"]; BORDER = c["border"]
    RED = c["red"]; GREEN = c["green"]
    ACCENT2 = c["accent2"]; DANGER = c["danger"]; DANGER2 = c["danger2"]
    HIT = c["hit"]; SEL = c["sel"]
    _ACTIVE = name


def set_theme(name):
    """切换到指定主题并返回组装好的全局样式表。"""
    _apply_theme(name or "light")
    return _style()


_apply_theme("light")

_CHECK_SVG = os.path.join(base.SRC_DIR, "label", "check_accent.svg").replace("\\", "/")

# ---- 状态记忆：主题 + 常用控件值 ----
CFG_FILE = os.path.join(TOOL_DIR, "settings.json")
CFG_KINDS = "combo", "line", "spin", "check"
# FIELDS: 名称 -> 类型；按类型读写 QComboBox.currentText / QLineEdit.text / Spin.value / QCheckBox.isChecked
_PERSIST = {
    "aa_det": "combo", "aa_sam": "line", "aa_mode": "combo", "aa_fmt": "combo",
    "aa_conf": "spin",
    "in_src": "line", "in_conf": "spin",
    "tr_data": "line", "tr_ep": "spin",
    "tr_batch": "spin", "tr_imgsz": "combo", "tr_dev": "combo",
    "cap_ip": "line", "cap_adb_loop": "spin",
    "cap_shot_mode": "combo", "cap_win": "line",
    "ds_imgdir": "line", "ds_out": "line", "ds_cls": "line", "ds_val": "spin",
    "ex_src": "line", "ex_shape": "line", "ex_target": "combo",
    "tr_export": "combo",
    "edt_cls": "line",
    "ck_auto_over": "check", "ck_autosave": "check", "ck_open": "check",
    "ck_in_open": "check", "ck_fire": "check",
}


def load_cfg():
    return base.load_json(CFG_FILE, {}) or {}


def save_cfg(data):
    try:
        base.save_json(CFG_FILE, data)
    except Exception:
        pass


def capture_state(self):
    """从已构建的窗口读取各控件的当前值，返回受控字段字典 + 主题。"""
    out = {"theme": _ACTIVE}
    for name, kind in _PERSIST.items():
        w = getattr(self, name, None)
        if w is None:
            continue
        try:
            if kind == "combo":
                out[name] = w.currentText()
            elif kind == "line":
                out[name] = w.text()
            elif kind == "spin":
                out[name] = w.value()
            elif kind == "check":
                out[name] = w.isChecked()
        except Exception:
            pass
    return out


def restore_state(self, cfg):
    """把存储的字段值写回对应的控件（组合框仅在存在同名项时恢复）。"""
    cfg = cfg or {}
    for name, kind in _PERSIST.items():
        w = getattr(self, name, None)
        if w is None or name not in cfg:
            continue
        val = cfg[name]
        try:
            if kind == "combo":
                if val and w.findText(val) >= 0:
                    w.setCurrentText(val)
            elif kind == "line":
                w.setText(str(val))
            elif kind == "spin":
                w.setValue(float(val))
            elif kind == "check":
                w.setChecked(bool(val))
        except Exception:
            pass


def _style():
    return f"""
    QWidget {{ background:{BG}; color:{TEXT}; font-family:'Microsoft YaHei UI'; font-size:13px; }}
    QMainWindow {{ background:{BG}; }}
    QTabWidget::pane {{ border:1px solid {BORDER}; top:-1px; background:{PANEL};
                        border-bottom-left-radius:8px; border-bottom-right-radius:8px; }}
    QTabWidget#tabs::tab-bar {{ left:6px; }}
    QTabBar {{ background:transparent; }}
    QTabBar::tab {{ background:transparent; color:{MUTED}; padding:8px 18px; font-size:13px;
                    font-weight:600; margin:4px 3px 0 3px;
                    border:1px solid transparent; border-top-left-radius:8px; border-top-right-radius:8px; }}
    QTabBar::tab:hover {{ color:{TEXT}; background:{FIELD}; border-color:{BORDER}; }}
    QTabBar::tab:selected {{ color:#fff;
        background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {ACCENT}, stop:1 {ACCENT2});
        border-color:{ACCENT}; }}
    #card {{ border:1px solid {BORDER}; border-radius:10px;
        background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {PANEL}, stop:1 {BG});
        border-top:2px solid {HIT}; }}
    #cardTitle {{ color:{TEXT}; font-weight:700; font-size:15px; background:transparent;
        border-bottom:1px solid {BORDER}; padding-bottom:5px; letter-spacing:0.5px; }}
    #projectPath {{ color:{ACCENT}; font-weight:700; background:transparent; }}
    #hint {{ color:{MUTED}; font-size:12px; background:transparent; }}
    #capPreview {{ color:{MUTED}; background:{BG}; }}
    #capScroll {{ background:{BG}; }}
    QGroupBox {{ border:1px solid {BORDER}; border-radius:8px; background:{PANEL};
                   margin-top:2ex; padding:10px 10px 8px 10px; }}
    QGroupBox::title {{ subcontrol-origin:content; subcontrol-position:top left;
                        left:12px; top:2px; padding:0 6px;
                        font-size:14px; font-weight:700; color:{TEXT}; }}
    QPushButton {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {FIELD}, stop:1 {PANEL});
                    color:{TEXT}; border:1px solid {BORDER}; border-radius:7px;
                    padding:5px 14px; font-size:13px; }}
    QPushButton:hover {{ color:#fff; border-color:{ACCENT};
        background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {ACCENT}, stop:1 {ACCENT2}); }}
    QPushButton:pressed {{ background:{ACCENT2}; }}
    QPushButton:disabled {{ color:{MUTED}; background:{FIELD}; border-color:{BORDER}; }}
    QPushButton[role="primary"] {{ color:#fff; font-weight:bold; border:1px solid {ACCENT};
        background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {ACCENT}, stop:1 {ACCENT2}); }}
    QPushButton[role="primary"]:hover {{ background:{ACCENT2}; }}
    QPushButton[role="primary"]:pressed {{ background:{ACCENT}; }}
    QPushButton[role="danger"] {{ color:#fff; border:1px solid {DANGER};
        background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {DANGER}, stop:1 {DANGER2}); }}
    QPushButton[mode="on"] {{ color:#fff; font-weight:bold; border:1px solid {ACCENT};
        background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {ACCENT}, stop:1 {ACCENT2}); }}
    QPushButton[mode="off"] {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {FIELD}, stop:1 {PANEL}); }}
    QPushButton[compact="1"] {{ font-size:12px; padding:1px 8px; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background:{FIELD}; color:{TEXT};
        border:1px solid {BORDER}; border-radius:6px; padding:2px 8px;
        selection-background-color:{ACCENT}; selection-color:#fff; }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
    QComboBox:open {{ border-color:{ACCENT}; }}
    QComboBox QAbstractItemView {{ background:{PANEL}; color:{TEXT}; border:1px solid {BORDER};
        selection-background-color:{ACCENT}; selection-color:#fff; }}
    QLineEdit[compact="1"], QSpinBox[compact="1"],
    QDoubleSpinBox[compact="1"], QComboBox[compact="1"] {{ font-size:12px; padding:0px 6px; }}
    QListWidget {{ background:{FIELD}; border:1px solid {BORDER}; border-radius:8px; }}
    QListWidget::item {{ padding:4px 8px; border-radius:5px; margin:1px; }}
    QListWidget::item:hover {{ background:{PANEL}; }}
    QListWidget::item:selected {{ color:#fff;
        background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {ACCENT}, stop:1 {ACCENT2}); }}
    QListWidget#capImgs {{ background:{BG}; }}
    QTextEdit {{ background:{BG}; color:{MUTED}; border:1px solid {BORDER}; border-radius:6px;
        font-family:Consolas; font-size:12px; }}
    QCheckBox {{ spacing:6px; }}
    QCheckBox::indicator {{ width:16px; height:16px; border:1.5px solid {MUTED};
        border-radius:4px; background:{PANEL}; }}
    QCheckBox::indicator:hover {{ border-color:{ACCENT}; }}
    QCheckBox::indicator:checked {{ background:{PANEL}; border-color:{ACCENT};
        image:url("{_CHECK_SVG}"); }}
    QAbstractItemView::indicator {{
        width:16px; height:16px; border:1.5px solid {MUTED};
        border-radius:4px; background:{PANEL}; }}
    QAbstractItemView::indicator:hover {{ border-color:{ACCENT}; }}
    QAbstractItemView::indicator:checked {{ background:{PANEL}; border-color:{ACCENT};
        image:url("{_CHECK_SVG}"); }}
    QSplitter::handle {{ background:{BORDER}; }}
    QScrollArea {{ border:none; background:transparent; }}
    QScrollBar:vertical {{ background:{BG}; width:10px; margin:0; }}
    QScrollBar::handle:vertical {{ background:{BORDER}; border-radius:4px; min-height:28px; }}
    QScrollBar::handle:vertical:hover {{ background:{ACCENT}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
    QScrollBar:horizontal {{ background:{BG}; height:10px; }}
    QScrollBar::handle:horizontal {{ background:{BORDER}; border-radius:4px; min-width:28px; }}
    QScrollBar::handle:horizontal:hover {{ background:{ACCENT}; }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width:0; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
    QMenu {{ background:{PANEL}; color:{TEXT}; border:1px solid {BORDER};
        border-radius:6px; padding:4px; }}
    QMenu::item {{ padding:6px 24px; border-radius:4px; }}
    QMenu::item:selected {{ background:{ACCENT}; color:#fff; }}
    QMenu::separator {{ height:1px; background:{BORDER}; margin:4px 8px; }}
    QToolTip {{ background:{PANEL}; color:{TEXT}; border:1px solid {BORDER}; }}
    QMessageBox {{ background:{PANEL}; }}
    QMessageBox QLabel {{ color:{TEXT}; }}
    QStatusBar {{ background:{PANEL}; color:{MUTED}; border-top:1px solid {BORDER}; }}
    QStatusBar::item {{ border:none; }}
    """


def _repolish(widget):
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _wrap_scroll(widget, min_w=200):
    """把 widget 包进滚动兜底（放不下→滚动，绝不裁切）。"""
    sc = QScrollArea()
    sc.setWidgetResizable(True)
    sc.setFrameShape(QFrame.Shape.NoFrame)
    sc.setWidget(widget)
    sc.setMinimumWidth(min_w)
    return sc


# ================= 通用子进程 Worker =================
class ProcWorker(QThread):
    line = Signal(str)
    done = Signal(int)

    def __init__(self, args, cwd=None):
        super().__init__()
        self.args = args
        self.cwd = cwd
        self._proc = None

    def run(self):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        creat = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            p = subprocess.Popen(self.args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", env=env,
                                 creationflags=creat, cwd=self.cwd)
            self._proc = p
            for ln in p.stdout:
                self.line.emit(ln.rstrip("\n"))
            p.stdout.close()
            p.wait()
            self.done.emit(p.returncode)
        except Exception as e:
            self.line.emit("!! 启动失败: %s" % e)
            self.done.emit(-1)

    def terminate(self):
        """真正终止底层子进程（Windows TerminateProcess，立即结束），而不是只中断 QThread。
        否则子进程（如截图/adb 引擎的循环）在界面显示停止后仍会跑完全部次数。
        子进程被杀后其 stdout 关闭，run() 的读行循环自然结束并走正常 finished 清理。"""
        p = self._proc
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass


# ================= 全屏区域选择窗口 =================
class RegionSelect(QWidget):
    chosen = Signal(int, int, int, int)  # l,t,r,b

    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        # 必须开启背景透明，否则半透明遮罩被当不透明黑底渲染 → 全屏黑，看不到桌面/被截窗口
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # 不抢焦点，选取区域时其它窗口保持激活状态（便于看清要截的内容）
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("选择截图区域 — 拖拽框选，Esc 取消")
        screen = QApplication.primaryScreen()
        if screen:
            self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._origin = None
        self._current = None

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(10, 12, 18, 150))
        if self._origin and self._current:
            r = QRect(self._origin, self._current).normalized()
            p.setPen(QPen(QColor(47, 111, 237), 2))
            p.setBrush(QColor(47, 111, 237, 70))
            p.drawRect(r)
            p.setPen(QColor(255, 255, 255))
            p.setFont(QFont("Microsoft YaHei UI", 10))
            p.drawText(r.translated(0, -24), Qt.AlignmentFlag.AlignCenter,
                       "%d x %d" % (r.width(), r.height()))

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._origin = e.position().toPoint()
            self._current = self._origin
            self.update()

    def mouseMoveEvent(self, e):
        if self._origin:
            self._current = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._origin and self._current:
            r = QRect(self._origin, self._current).normalized()
            self.close()
            if r.width() >= 4 and r.height() >= 4:
                g = self.geometry()
                self.chosen.emit(r.left() + g.x(), r.top() + g.y(),
                                 r.right() + g.x(), r.bottom() + g.y())

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self.close()


# ================= 项目管理 =================
class ProjectManager:
    def __init__(self):
        base.ensure_dirs()
        self.projects = base.load_json(base.PROJECTS_FILE, []) or []
        self.state = base.load_json(os.path.join(base.JSON_DIR, "current.json"), {}) or {}
        # 当前活动数据集目录；未创建数据集时为 ""（强制「先建空数据集→再采集/导入」）。
        # 仅当所存路径确为 数据集的子目录 datasets/<名> 且仍存在时恢复，否则视为未创建，
        # 避免把旧的 workspace 根/全局类误当活动数据集。
        cur = (self.state.get("path") or "") if self.state else ""
        is_dset = bool(cur) and os.path.isdir(cur) and \
            os.path.dirname(cur.rstrip("\\/")) == base.WORKSPACE_DATASETS
        self.current = cur if is_dset else ""

    def save_state(self):
        self.state["path"] = self.current
        base.save_json(os.path.join(base.JSON_DIR, "current.json"), self.state)

    def add(self, path):
        if path not in self.projects:
            self.projects.append(path)
            base.save_json(base.PROJECTS_FILE, self.projects)

    def remove(self, path):
        if path in self.projects:
            self.projects.remove(path)
            base.save_json(base.PROJECTS_FILE, self.projects)
        if self.current == path:
            self.current = ""
            self.save_state()

    def new_project(self, root):
        os.makedirs(root, exist_ok=True)
        for sub in ("images", "labels", "dataset", "runs"):
            os.makedirs(os.path.join(root, sub), exist_ok=True)
        self.add(root)
        self.current = root
        self.save_state()
        return root

    def proj_dir(self, name):
        return os.path.join(self.current, name)

    def images_dir(self):
        # 数据集形态：当前活动数据集 current/ 内的 images/（采集、导入、标注、打包都在此内）
        if not self.current:
            return ""
        sub = os.path.join(self.current, "images")
        return sub if os.path.isdir(sub) else self.current

    def labels_dir(self):
        if not self.current:
            return ""
        return self.proj_dir("labels")

    def dataset_dir(self):
        # 数据集固定放在工具自有工作区的 datasets/（不随图片源目录走，便于集中管理）
        return base.WORKSPACE_DATASETS

    def models_root(self):
        return base.WORKSPACE_MODELS

    def next_dataset_dir(self, name="dataset"):
        """数据集根目录下自动递增的编号目录（dataset_001, …），绝不复用覆盖。"""
        return base.incremented_dir(self.dataset_dir(), name)

    def new_dataset(self):
        """生成一个全新自包含空数据集目录（images/ + labels/ + 空 classes.txt）并设为当前。
        返回路径；失败返回空串。后续采集/导入/标注/打包都在此目录内闭环。"""
        dset_dir = base.incremented_dir(self.dataset_dir(), "dataset")
        try:
            os.makedirs(os.path.join(dset_dir, "images"), exist_ok=True)
            os.makedirs(os.path.join(dset_dir, "labels"), exist_ok=True)
            cls = os.path.join(dset_dir, "classes.txt")
            if not os.path.isfile(cls):
                with open(cls, "w", encoding="utf-8") as fh:
                    fh.write("")
        except Exception:
            return ""
        self.current = dset_dir
        self.save_state()
        return dset_dir

    def latest_dataset(self):
        """返回最近一个数据集的 data.yaml（没有则空字符串）。"""
        root = self.dataset_dir()
        if not os.path.isdir(root):
            return ""
        subs = sorted(d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d)) and
                      os.path.isfile(os.path.join(root, d, "data.yaml")))
        if not subs:
            return ""
        return os.path.join(root, subs[-1], "data.yaml")

    def next_train_dir(self):
        """生成的模型路径：models/<Train>_NNN，同样按编号递增避免覆盖。"""
        return base.incremented_dir(self.models_root(), "Train")

    def latest_trained_model(self):
        """最新一次训练产出的 best.pt（按修改时间），没有返回空字符串。"""
        root = self.models_root()
        if not os.path.isdir(root):
            return ""
        bests = glob.glob(os.path.join(root, "**", "best.pt"), recursive=True)
        if not bests:
            return ""
        bests.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return bests[0]

    def runs_dir(self):
        return self.proj_dir("runs")

    def classes_path(self):
        if not self.current:
            return ""
        return os.path.join(self.current, "classes.txt")

    def load_classes(self):
        # 类别严格按当前数据集隔离：只读本数据集 classes.txt，不回退全局，
        # 因此删除某数据集后其类别随之消失，不再残留全局默认类。
        if not self.current:
            return []
        names = []
        if os.path.isfile(self.classes_path()):
            names = [ln.strip().lstrip("\ufeff") for ln in open(self.classes_path(), encoding="utf-8")
                     if ln.strip()]
        return names

    def save_classes(self, names):
        if not self.current:
            return
        with open(self.classes_path(), "w", encoding="utf-8") as fh:
            fh.write("\n".join(names) + ("\n" if names else ""))
        g = [{"id": i, "class": n} for i, n in enumerate(names)]
        base.save_json(base.LABELS_FILE, g)

    def load_global_classes(self):
        g = base.load_json(base.LABELS_FILE, []) or []
        return [x["class"] for x in g]

    # 类别颜色：按类名持久化（永久改某类颜色，不随图片切换还原）
    def class_colors_path(self):
        if self.current and os.path.isdir(self.current):
            return os.path.join(self.current, "class_colors.json")
        return os.path.join(base.JSON_DIR, "class_colors.json")

    def load_class_colors(self):
        d = base.load_json(self.class_colors_path(), {}) or {}
        if not d:
            g = base.load_json(os.path.join(base.JSON_DIR, "class_colors.json"), {}) or {}
            if g:
                return g
        return d

    def save_class_colors(self, d):
        if not isinstance(d, dict):
            d = {}
        base.save_json(self.class_colors_path(), d)
        base.save_json(os.path.join(base.JSON_DIR, "class_colors.json"), d)

    def list_images(self):
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        d = self.images_dir()
        if not d:
            return []
        files = [f for f in glob.glob(os.path.join(d, "*.*")) if f.lower().endswith(exts)]
        # 按修改时间升序，保证列表末尾（items[-1]）就是最新一张，与预览逻辑一致。
        # 不要按文件名首字母排序——cap_/adb_/win_ 前缀不同会让最新截图排错位置
        # （如 cap_<时间戳> 被排到最上，预览却显示到最下那张），导致本机截屏不自动显示。
        return sorted(files, key=lambda p: (os.path.getmtime(p), os.path.basename(p)))

    def image_status(self):
        imgs = self.list_images()
        labels = 0
        for im in imgs:
            lab = os.path.join(self.labels_dir(), os.path.splitext(os.path.basename(im))[0] + ".txt")
            if os.path.isfile(lab) and os.path.getsize(lab) > 0:
                labels += 1
        return len(imgs), labels


def _to_img(text):
    return text.strip().strip('"').strip("'").strip()


def _btn(text, primary=False, danger=False):
    b = QPushButton(text)
    if primary:
        b.setProperty("role", "primary")
    elif danger:
        b.setProperty("role", "danger")
    return b


# 开源协议清单（关于窗口）：本工具集成/调用了以下项目，各自遵守其许可证
_LICENSES = [
    ("本工具自身代码（src/ 下 .py）", "AGPL-3.0（见包内 LICENSE.txt；基于其生成的作品须同样开源）"),
    ("PySide6（Qt for Python）", "LGPL v3（与 AGPL 聚合分发）"),
    ("ncnn / pnnx（Tencent）", "BSD-3-Clause"),
    ("PyTorch", "BSD-3-Clause"),
    ("ultralytics（已内置）", "AGPL-3.0（与主程序同为 AGPL 组件合并分发）"),
    ("SAM2（Meta）", "Apache-2.0（内置权重）"),
    ("scrcpy（Genymobile，已内置 V4.1）", "Apache-2.0（随包内 scrcpy 目录分发完整二进制）"),
    ("OpenCV (cv2)", "Apache-2.0"),
    ("Pillow (PIL)", "HPND"),
    ("dxcam", "MIT"),
    ("numpy", "BSD-3-Clause"),
]


def _card(title):
    """自制"卡片"：标题是普通 QLabel（自动换行、永不省略/裁剪），
    彻底取代原生 QGroupBox 标题的省略机制。返回 card，用 card.lay 添加内容。"""
    card = QFrame()
    card.setObjectName("card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(12, 10, 12, 12)
    lay.setSpacing(6)
    t = QLabel(title)
    t.setObjectName("cardTitle")
    t.setWordWrap(True)
    t.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
    lay.addWidget(t)
    card.lay = lay
    return card


def _now_ms():
    import time
    return int(time.time() * 1000)


class WinCapWorker(QThread):
    """窗口截屏采集：反复抓取指定窗口并以 PNG 存到项目 images 目录。"""
    saved = Signal(str)
    finished_count = Signal(int)

    def __init__(self, hwnd, out, loop, interval):
        super().__init__()
        self.hwnd = hwnd
        self.out = out
        self.loop = loop
        self.interval = interval
        self._stop = threading.Event()

    def request_stop(self):
        self._stop.set()

    def run(self):
        import time
        import traceback
        os.makedirs(self.out, exist_ok=True)
        n = 0
        interval = self.interval if self.interval and self.interval > 0 else 0.1
        try:
            while True:
                qimg, _geom = window_overlay.capture_window(self.hwnd)
                if qimg is not None:
                    path = os.path.join(self.out, "win_%d.png" % _now_ms())
                    if qimg.save(path, "PNG"):
                        self.saved.emit(path)
                        n += 1
                if self.loop and n >= self.loop:
                    break
                if self._stop.wait(interval):
                    break
        except Exception:
            # 子线程异常不会经主线程 excepthook → 记录到 crash.log 避免静默闪退
            try:
                with open(os.path.join(base.TOOL_DIR, "crash.log"), "a", encoding="utf-8") as g:
                    g.write("\n=== WIN CAPTURE THREAD ERROR ===\n")
                    traceback.print_exc(file=g)
            except Exception:
                pass
            n = -1
        self.finished_count.emit(n)


# ================= 主窗口 =================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO 一体化工具 —— 采集·标注·训练·推理")
        app_icon = QIcon(os.path.join(base.ASSETS_DIR, "logo", "logo.png"))
        QApplication.setWindowIcon(app_icon)
        self.setWindowIcon(app_icon)
        self.resize(1280, 820)
        self.setMinimumSize(940, 600)
        self.pm = ProjectManager()
        self.tabs_w = None
        self._sc_capture = None
        self._sc_annotate = None
        self._worker = None
        self._adb_serial = ""   # 采集页 IP 直连后设为默认设备，推理页自动沿用
        self._cfg = load_cfg()
        set_theme(self._cfg.get("theme", "light"))
        self._build()
        restore_state(self, self._cfg)
        self.refresh_project_header()
        self.refresh_capture_images()
        self.statusBar().showMessage("就绪")
        # 托盘常驻：点×只藏窗口不退出进程，避免误关导致训练中断且无法续训
        self._tray = None
        self._tray_exit = False
        self._setup_tray()

    def _setup_tray(self):
        """创建系统托盘图标。无托盘环境则保持普通关闭行为。"""
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self._tray_exit = False
        app_icon = QIcon(os.path.join(base.ASSETS_DIR, "logo", "logo.png"))
        tray = QSystemTrayIcon(app_icon, self)
        tray.setToolTip("YOLO 一体化工具\n关闭窗口将最小化到托盘，后台任务（如训练）不中断")
        menu = QMenu(self)
        menu.addAction("显示主窗口").triggered.connect(self._tray_restore)
        menu.addSeparator()
        menu.addAction("退出").triggered.connect(self._tray_quit)
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        self._tray = tray

    def _on_tray_activated(self, reason):
        # 单击或双击托盘图标都恢复主窗口
        if reason in (QSystemTrayIcon.ActivationReason.Trigger,
                      QSystemTrayIcon.ActivationReason.DoubleClick):
            self._tray_restore()

    def _tray_restore(self):
        self.show()
        self.raise_()
        self.activateWindow()

    def _tray_quit(self):
        if self._worker and self._worker.isRunning():
            ret = QMessageBox.question(
                self, "确认退出",
                "后台有任务正在运行（可能是训练）。退出将中断该任务且无法续训，确定退出？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if ret != QMessageBox.StandardButton.Yes:
                return
        self._tray_exit = True
        QApplication.quit()

    def closeEvent(self, e):
        try:
            save_cfg(capture_state(self))
        except Exception:
            pass
        # 无托盘环境或用户经托盘「退出」确认 → 正常关闭
        if self._tray is None or self._tray_exit:
            super().closeEvent(e)
            return
        # 点×只隐藏窗口，进程与后台任务继续运行
        e.ignore()
        self.hide()
        self._tray.showMessage(
            "YOLO 一体化工具",
            "已最小化到系统托盘，程序仍在后台运行，训练不中断。\n双击托盘图标可恢复窗口。",
            QSystemTrayIcon.MessageIcon.Information, 3000)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        try:
            self._fit_cur_label()
        except Exception:
            pass

    def _fit_cur_label(self):
        """当前数据集路径自适应：随窗口宽度限制自身最大宽度，文本过长时自动缩小
        字体，避免把顶部「截图采集/标注/训练/推理」页签挤到左边收缩。"""
        from PySide6.QtGui import QFont, QFontMetrics
        lb = self.lb_cur
        tabs_w = self.tabs_w.width()
        max_w = int(tabs_w * 0.42) if tabs_w > 220 else 230
        max_w = max(130, min(max_w, 540))
        lb.setMaximumWidth(max_w)
        txt = lb.text()
        if not txt:
            return
        base_f = QFont(self.font())
        base_f.setPixelSize(13)
        w_px = QFontMetrics(base_f).horizontalAdvance(txt) + 10
        px = 13
        if w_px > max_w:
            px = max(8.0, 13.0 * max_w / w_px)
        # 样式表优先于 setFont，故用内联样式设字号并保留 accent 色/加粗
        lb.setStyleSheet("color:%s; font-weight:700; background:transparent; font-size:%dpx;"
                         % (ACCENT, int(px)))

    # ---------- 布局 ----------
    def _build(self):
        self.setStyleSheet(_style())
        cw = QWidget()
        self.setCentralWidget(cw)
        root = QVBoxLayout(cw)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(6)

        self.tabs_w = QTabWidget()

        # 项目栏放在页签栏右上角（setCornerWidget），与「截图采集/标注/训练/推理」同一行，不额外占一行
        bar = QWidget()
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(6, 0, 4, 0)
        bl.setSpacing(6)
        self.lb_cur = QLabel("未选择项目")
        self.lb_cur.setObjectName("projectPath")
        self.lb_cur.setWordWrap(False)
        self.lb_cur.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bl.addWidget(self.lb_cur)
        # 项目固定为工具自有工作区目录（不支持选择/打开目录），顶部只保留「创建数据集」
        self.btn_newproj = _btn("创建数据集", primary=True)
        self.btn_newproj.setToolTip("在工作区 datasets/ 中生成一个全新编号数据集（dataset_001…），绝不覆盖")
        self.btn_theme = _btn("主题")
        self.btn_theme.setToolTip("切换亮色 / 暗色主题")
        self.btn_del_dset = _btn("删除当前数据集", danger=True)
        self.btn_del_dset.setToolTip("删除当前活动数据集（含其中的图片、类名、标注）。不可撤销！")
        self.btn_about = _btn("关于")
        self.btn_about.setToolTip("软件信息与开源协议说明")
        self.btn_newproj.clicked.connect(self._create_dataset_top)
        self.btn_theme.clicked.connect(self._toggle_theme)
        self.btn_del_dset.clicked.connect(self._delete_current_dataset)
        self.btn_about.clicked.connect(self._show_about)
        bl.addWidget(self.btn_newproj)
        bl.addWidget(self.btn_del_dset)
        bl.addWidget(self.btn_theme)
        bl.addWidget(self.btn_about)
        self.tabs_w.setCornerWidget(bar)

        pages = [("截图采集", self._page_capture), ("标注", self._page_annotate),
                 ("训练", self._page_train), ("推理", self._page_infer)]
        for name, builder in pages:
            w = builder()
            if name == "截图采集":
                self._sc_capture = w
            elif name == "标注":
                self._sc_annotate = w
            elif name == "训练":
                self._sc_train = w
            elif name == "推理":
                self._sc_infer = w
            self.tabs_w.addTab(w, name)
        self.tabs_w.currentChanged.connect(self._on_tab_switched)
        root.addWidget(self.tabs_w, 1)

        # 软轮询：用户直接改文件(增删图片/标注)时，顶部计数与列表实时同步，无需重启
        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._refresh_tick)
        self._refresh_timer.start(1500)

    def _on_tab_switched(self, idx):
        """切到标注页时自动加载对应图片；切到训练页时自动填当前数据集 data.yaml。"""
        if hasattr(self, "ann_canvas") and self.tabs_w.widget(idx) is self._sc_annotate:
            try:
                self._ann_load_list()
            except Exception as e:
                self.statusBar().showMessage("加载标注列表出错：%s" % e)
        if hasattr(self, "tr_data") and getattr(self, "_sc_train", None) is not None \
                and self.tabs_w.widget(idx) is self._sc_train:
            try:
                y = self._ensure_current_data_yaml(silent=True)
                if y:
                    self.tr_data.setText(y)
            except Exception:
                pass

    def _current_data_yaml(self):
        """当前活动数据集的 data.yaml（未生成/不存在返回空串）。"""
        cur = self.pm.current
        if not cur:
            return ""
        y = os.path.join(cur, "data.yaml")
        return y if os.path.isfile(y) else ""

    def _dataset_signature(self):
        """当前数据集内容指纹：图片+标签文件(名字/大小/最后修改时间)+类别行。

        用于判断数据集是否在生成 data.yaml 之后又发生了增删改，从而决定是否需重建。
        边增量采集/标注边训练时，保证训练始终用的是最新图数与标注，而不是旧缓存。"""
        import hashlib
        cur = self.pm.current
        if not cur:
            return ""
        cat = []
        for sub in (self.pm.images_dir(), self.pm.labels_dir()):
            rows = []
            if sub and os.path.isdir(sub):
                try:
                    for e in sorted(os.scandir(sub), key=lambda x: x.name):
                        if e.is_file():
                            st = e.stat()
                            rows.append("%s|%d|%d" % (e.name, st.st_size, int(st.st_mtime)))
                except Exception:
                    pass
            cat.append(";".join(rows))
        cp = self.pm.classes_path()
        try:
            cat.append(open(cp, encoding="utf-8", errors="ignore").read())
        except Exception:
            cat.append("")
        return hashlib.md5("\x1f".join(cat).encode("utf-8", "ignore")).hexdigest()

    def _remember_dataset_sig(self, val=None):
        """把当前数据集指纹持久化，供 _ensure_current_data_yaml 判断是否需要重建 data.yaml。
        val 也一并记录：改验证集比例（如训练页 tr_val）会与旧记录不一致，从而触发重建。"""
        cur = self.pm.current
        if not cur:
            return
        if val is None:
            try:
                val = float(self.ds_val.value())
            except Exception:
                val = None
        try:
            base.save_json(os.path.join(cur, "data_state.json"),
                           {"sig": self._dataset_signature(), "val": val})
        except Exception:
            pass

    @staticmethod
    def _read_data_state(cur):
        try:
            return base.load_json(os.path.join(cur, "data_state.json"), {}) or {}
        except Exception:
            return {}

    def _ensure_current_data_yaml(self, silent=False, val=None):
        """确保当前数据集已就绪供训练：data.yaml 存在且数据集内容未变化 → 直接复用；
        内容有增删改 → 就地重建（含 train/val 划分），保证增量标注后训练实时更新；
        不满足则返回 ''。silent=True 用于切页时的静默触发，失败不强弹窗。
        val：验证集比例（0~1）。传参则以该比例重建/校验划分；缺省用当前数据集默认。"""
        cur = self.pm.current
        if not cur or not os.path.isdir(cur):
            return ""
        y = os.path.join(cur, "data.yaml")
        sig = self._dataset_signature()
        state = self._read_data_state(cur)
        cached_sig = state.get("sig", "")
        # 目标验证集比例：显式传入优先；否则沿用之前记录；都无则取当前数据集控件值
        if val is None:
            val = (state.get("val") if state.get("val") is not None
                   else (float(self.ds_val.value()) if hasattr(self, "ds_val") else 0.2))
        # 已生成且指纹未变 且 划分比例一致 → 复用缓存；否则重建，避免用旧图数/旧划分训练
        if (os.path.isfile(y) and sig and cached_sig == sig
                and abs(float(state.get("val") if state.get("val") is not None else -1) - float(val)) < 1e-6):
            return y
        try:
            n_img, n_lab = self.pm.image_status() if hasattr(self.pm, "image_status") else (0, 0)
            names = self.pm.load_classes()
            if n_img <= 0 or n_lab <= 0 or not names:
                return ""
        except Exception:
            return ""
        import subprocess
        args = [base.ENV_PYTHON, base.script("data_factory.py"),
                "--images", self.pm.images_dir(),
                "--classes", self.pm.classes_path(),
                "--labels", self.pm.labels_dir(),
                "--out", cur, "--val", str(val)]
        try:
            r = subprocess.run(args, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=600)
            if r.returncode == 0 and os.path.isfile(y):
                self._remember_dataset_sig(val)
                return y
            if not silent:
                tail = [ln for ln in (r.stdout or "").splitlines() if ln.strip()]
                info = tail[-1] if tail else ("退出码 %s" % r.returncode)
                self.statusBar().showMessage("自动生成 data.yaml 失败：%s" % info)
        except Exception as e:
            if not silent:
                self.statusBar().showMessage("自动生成 data.yaml 失败：%s" % e)
        return ""

    def _append_log(self, widget, text):
        if widget:
            widget.append(text)
            sb = widget.verticalScrollBar()
            sb.setValue(sb.maximum())

    def refresh_project_header(self):
        if self.pm.current and os.path.isdir(self.pm.current):
            n_img, n_lab = self.pm.image_status()
            self.lb_cur.setText("当前数据集：%s  　图片 %d 张 / 已标注 %d 张" % (self.pm.current, n_img, n_lab))
            self.lb_cur.setToolTip(self.pm.current)
        else:
            self.lb_cur.setText("未创建数据集　→　点右上「创建数据集」开始")
            self.lb_cur.setToolTip("")
        self._fit_cur_label()

    def _run_async(self, engine_script, args, log_widget, on_done=None, cwd=None, on_exit=None, on_line=None):
        if self._worker and self._worker.isRunning():
            QMessageBox.information(self, "提示", "已有任务在运行，请稍候")
            return None
        full_args = [base.ENV_PYTHON, base.script(engine_script)] + args
        w = ProcWorker(full_args, cwd=cwd)
        self._worker = w
        self._append_log(log_widget, "▶ 启动 %s %s" % (engine_script, " ".join(args)))

        def on_line_default(s):
            self._append_log(log_widget, s)

        def on_line2(s):
            on_line_default(s)
            if on_line:
                try:
                    on_line(s)
                except Exception:
                    pass

        def on_done2(rc):
            self._append_log(log_widget, "═" * 40)
            self._append_log(log_widget, "✔ 完成（退出码 %d）" % rc if rc == 0 else "✘ 失败（退出码 %d）" % rc)
            if rc == 0 and on_done:
                on_done()
            self.refresh_project_header()
            if on_exit:
                on_exit(rc)
        w.line.connect(on_line2)
        w.done.connect(on_done2)
        w.start()
        return w

    # ---------- 项目（固定为工作区目录，仅负责生成数据集） ----------
    def _create_dataset_top(self):
        """顶部「创建数据集」：一次性生成空的自包含数据集目录并设为当前，
        随后跳到「截图采集」页让用户采集/导入图片（先建空数据集，再灌图片）。"""
        dset = self.pm.new_dataset()
        if not dset:
            QMessageBox.information(self, "提示", "创建数据集失败，请检查磁盘空间")
            return
        self.refresh_project_header()
        lg = getattr(self, "cap_log", None)
        self._append_log(lg, "✔ 已创建空数据集：%s" % dset)
        if lg:
            self._append_log(lg, "现在请在「截图采集」页采集 / 导入图片到这个数据集。")
        try:
            self.tabs_w.setCurrentWidget(self._sc_capture)
        except Exception:
            pass
        try:
            if hasattr(self, "ann_canvas"):
                self._ann_load_list()
        except Exception:
            pass
        try:
            self._default_ds_paths()
            self._refresh_classes()
        except Exception:
            pass

    def _rm_dataset_dir(self, cur):
        """物理删除整个数据集目录并校验：彻底删掉返回 (True, [])；
        有文件被占用删不掉则返回 (False, 残留文件名列表)，绝不静默留残。"""
        import shutil as _sh
        for _ in range(3):
            if not os.path.exists(cur):
                return True, []
            try:
                _sh.rmtree(cur)
            except Exception:
                pass
        if not os.path.exists(cur):
            return True, []
        left = []
        for r, _, fs in os.walk(cur):
            for f in fs:
                left.append(os.path.relpath(os.path.join(r, f), cur))
        return False, left[:20]

    def _delete_current_dataset(self):
        """删除当前活动数据集目录（图片/类名/标注一并删除），并清空当前态。"""
        cur = self.pm.current
        if not cur or not os.path.isdir(cur):
            QMessageBox.information(self, "提示", "当前没有活动数据集可删除")
            return
        base_name = os.path.basename(cur)
        if QMessageBox.question(
                self, "确认",
                "确定删除当前数据集「%s」？\n其中的图片、类名、标注将一并删除，不可撤销！" % base_name,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        # 1) 先释放可能占用数据集内文件的界面句柄（采集预览/标注画布），
        #    避免 Windows 下图片被占用导致目录删不掉、旧数据悄悄残留
        try:
            self.cap_loaded = ""
            self.cap_preview.clear()
            self.lb_cap_name.setText("暂无图片")
        except Exception:
            pass
        try:
            if hasattr(self, "ann_canvas"):
                self.ann_canvas.clear()
                self._ann_load_list()
        except Exception:
            pass
        self.refresh_capture_images()
        self.refresh_project_header()

        # 2) 物理删除整个数据集目录（images/labels/train/val/data.yaml/classes.txt 等全部），并校验彻底移除
        ok, left = self._rm_dataset_dir(cur)
        self.pm.current = ""
        self.pm.save_state()
        self.refresh_project_header()
        try:
            self._refresh_classes()
        except Exception:
            pass
        if ok:
            self.statusBar().showMessage("已删除数据集：%s（目录已彻底移除，无残留）" % base_name)
        else:
            self.statusBar().showMessage(
                "⚠ 数据集「%s」仅部分删除，以下仍被占用未删：%s" % (base_name, "、".join(left[:8])))
            QMessageBox.warning(
                self, "仅部分删除",
                "数据集「%s」目录未能完全删除，以下文件/目录可能正被占用：\n%s\n\n"
                "请关闭正在预览/标注该数据集的窗口后重试删除。" % (base_name, "\n".join(left[:15])))

    def _pick_dir_into(self, le):
        p = QFileDialog.getExistingDirectory(self, "选择目录")
        if p:
            le.setText(p)

    def _pick_file_into(self, le, filt="所有文件 (*.*)"):
        p, _ = QFileDialog.getOpenFileName(self, "选择文件", "", filt)
        if p:
            le.setText(p)

    # ============================================================
    # 页面 1：截图采集（左控制+日志 / 右大预览），全部滚动兜底
    # ============================================================

    def _toggle_theme(self):
        nxt = "light" if _ACTIVE == "dark" else "dark"
        self.setStyleSheet(set_theme(nxt))
        try:
            self.ann_canvas.set_bg(QColor(FIELD))
        except Exception:
            pass
        self.repaint()
        label = "亮色" if nxt == "light" else "暗色"
        self._cfg["theme"] = nxt
        try:
            save_cfg(self._cfg)
        except Exception:
            pass
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage("已切换到%s主题" % label)

    def _show_about(self):
        """关于窗口：软件简介 + 完整开源协议清单，随当前主题着色。
        主体放入 QScrollArea：固定窗口高度 + 顶部弹性控件会把底部赞助文案的
        QLabel 高度压到不足两行，导致文案被竖向裁剪（只显示到“如果它帮到”）。"""
        from PySide6.QtWidgets import QScrollArea, QTextBrowser

        dlg = QDialog(self)
        dlg.setWindowTitle("关于")
        dlg.resize(680, 680)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(18, 16, 18, 14)
        lay.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        cv = QVBoxLayout(body)
        cv.setContentsMargins(2, 2, 10, 2)
        cv.setSpacing(8)

        title = QLabel("YOLO 一体化工具")
        title.setStyleSheet("font-size:20px;font-weight:700;color:%s;" % ACCENT)
        cv.addWidget(title)

        ver = QLabel("版本 v%s（离线 · 绿色免安装）" % base.tool_version())
        ver.setStyleSheet("font-size:12px;color:%s;" % MUTED)
        cv.addWidget(ver)

        intro = QLabel(
            "一站式本地 YOLO 工具：截图采集 → 手动/自动标注 → 数据集生成 → 训练 → 推理/导出。"
            "真·离线一体化：自带 Python 运行环境，并已内置 ultralytics 训练/推理库及各 YOLO "
            "官方预训练权重（V8/V11/V26），用户零下载、零环境依赖，随附即用。<br/><br/>"
            "开源声明：本工具按 <b>GNU AGPL-3.0</b> 授权，使用/修改/再分发须遵守其要求"
            "（详见包内 LICENSE.txt）。内置 SAM2 权重遵循其官方 Apache-2.0 许可。本工具不提供任何网络服务。")
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.TextFormat.RichText)  # 显式开启富文本，否则 <b> 等标签原样显示
        intro.setStyleSheet("font-size:13px;color:%s;" % TEXT)
        cv.addWidget(intro)

        disclaimer = QLabel(
            "声明：本工具及 “SGyolo” 品牌与 Ultralytics 及其 YOLO 商标无任何隶属、赞助或授权关系。"
            "本工具使用的 ultralytics 代码与 YOLO 预训练权重均按其官方 AGPL-3.0 许可使用。")
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("font-size:11px;color:%s;margin-top:2px;" % MUTED)
        cv.addWidget(disclaimer)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("background:%s;color:%s;" % (BORDER, BORDER))
        cv.addWidget(sep)

        cap = QLabel("开源协议清单（本工具集成/调用了以下项目，各自遵守其许可证）")
        cap.setWordWrap(True)
        cap.setStyleSheet("font-size:12px;font-weight:600;color:%s;" % ACCENT2)
        cv.addWidget(cap)

        brow = QTextBrowser()
        brow.setStyleSheet(
            "QTextBrowser{background:%s;color:%s;border:1px solid %s;"
            "border-radius:6px;padding:8px;font-size:12px;}" % (FIELD, TEXT, BORDER))
        brow.document().setDefaultStyleSheet(
            "b{color:%s;} li{color:%s;} h3{color:%s;font-size:13px;}" % (TEXT, TEXT, ACCENT2))
        html = "<h3>开源组件与许可证</h3><ul>"
        for name, lic in _LICENSES:
            html += "<li><b>%s</b>：%s</li>" % (name, lic)
        html += (
            "</ul><p><b>授权说明（AGPL-3.0）：</b>本工具<b>已内置</b> ultralytics 及其 YOLO "
            "预训练权重（V8/V11/V26 的 n/s/m），作为 AGPL-3.0 组件与主程序合并分发，整体作品"
            "按 AGPL-3.0 授权。使用 ultralytics 训练产出的 <b>best.pt 等权重同样受 AGPL-3.0 约束</b>，"
            "再分发时须一并满足其源码义务。本工具不提供任何网络服务，不触发 AGPL 第 13 条网络条款。</p>"
            "<p style='margin-top:4px'>ultralytics 源码获取地址（AGPL-3.0，点击可在浏览器打开）：<br/>"
            "<a href='https://github.com/ultralytics/ultralytics' style='color:%s'>"
            "https://github.com/ultralytics/ultralytics</a></p>" % ACCENT)
        brow.setHtml(html)
        brow.setOpenExternalLinks(False)
        brow.anchorClicked.connect(self._open_about_link)
        cv.addWidget(brow, 1)

        sp = self._build_sponsor_box()
        cv.addWidget(sp)

        scroll.setWidget(body)
        lay.addWidget(scroll, 1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        dlg.exec()

    def _build_sponsor_box(self):
        """关于页底部栏：左侧开发者联系方式 + 赞助文案，右侧收款码（微信/支付宝）。

        约定文件名 wechat.png（微信）/ alipay.png（支付宝），二者可只放其一；
        无收款码时仍显示联系方式。所有文字均自适应，无固定宽高。"""
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QSizePolicy

        d = os.path.join(base.ASSETS_DIR, "sponsor")
        found = []
        for label, fn in (("微信", "wechat.png"), ("支付宝", "alipay.png")):
            p = os.path.join(d, fn)
            pm = QPixmap(p) if os.path.isfile(p) else QPixmap()
            if not pm.isNull():
                found.append((label, pm))
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 4, 0, 0)
        h.setSpacing(16)

        # ---- 左栏：开发者联系方式 + 赞助文案（占满可用宽度，文字自适应换行） ----
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(4)
        tip = QLabel(
            "本工具免费开源（AGPL-3.0）。如果它帮到了你，欢迎扫码赞助支持开发——纯自愿，不影响任何功能。")
        tip.setWordWrap(True)
        tip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tip.setStyleSheet("font-size:12px;color:%s;" % MUTED)
        lv.addWidget(tip)
        contact = QLabel(
            "联系开发者 / 反馈问题 / 获取最新版：<br/>"
            "· GitHub：<a href='https://github.com/YEGUIPU/SGyolo-tool'>"
            "github.com/YEGUIPU/SGyolo-tool</a>（Issues）<br/>"
            "· 邮箱：<a href='mailto:1185075794@qq.com'>1185075794@qq.com</a>")
        contact.setWordWrap(True)
        contact.setTextFormat(Qt.TextFormat.RichText)
        contact.setOpenExternalLinks(True)
        contact.setStyleSheet("font-size:12px;color:%s;margin-top:4px;" % ACCENT2)
        lv.addWidget(contact)
        lv.addStretch(1)

        if found:
            right = QWidget()
            rv = QVBoxLayout(right)
            rv.setContentsMargins(0, 0, 0, 0)
            rv.setSpacing(4)
            for label, pm in found:
                img = QLabel()
                img.setPixmap(pm.scaledToWidth(108, Qt.TransformationMode.SmoothTransformation))
                rv.addWidget(img, 0, Qt.AlignmentFlag.AlignHCenter)
                tx = QLabel(label)
                tx.setStyleSheet("font-size:12px;color:%s;" % MUTED)
                rv.addWidget(tx, 0, Qt.AlignmentFlag.AlignHCenter)
            h.addWidget(left, 1)
            h.addWidget(right, 0)
        else:
            h.addWidget(left, 1)
        return row

    def _open_about_link(self, url):
        """只允许打开白名单地址（ultralytics 官方仓库），其余链接一律忽略。"""
        if url.host() == "github.com" and url.path().startswith("/ultralytics/ultralytics"):
            from PySide6.QtGui import QDesktopServices
            QDesktopServices.openUrl(url)

    def _page_capture(self):
        page = QWidget()
        split = QSplitter(Qt.Orientation.Horizontal)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

        # ---- 左侧控制（超高→滚动，不裁切） ----
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)

        # 设备采集：adb 截屏 / 窗口截屏 二合一
        gal = QGridLayout()
        gal.setVerticalSpacing(6)
        gal.setColumnStretch(1, 1)
        gal.addWidget(QLabel("设备:"), 0, 0)
        r = QHBoxLayout()
        self.cap_adb_dev = QComboBox()
        self.cap_adb_dev.addItem("请刷新")
        b = _btn("刷新")
        b.clicked.connect(self._cap_adb_refresh)
        r.addWidget(self.cap_adb_dev, 1)
        r.addWidget(b)
        gal.addLayout(r, 0, 1, 1, 4)
        gal.addWidget(QLabel("IP直连:"), 1, 0)
        r = QHBoxLayout()
        self.cap_ip = QLineEdit()
        self.cap_ip.setPlaceholderText("192.168.1.10:5555")
        b = _btn("连接")
        b.clicked.connect(self._cap_adb_connect)
        r.addWidget(self.cap_ip, 1)
        r.addWidget(b)
        gal.addLayout(r, 1, 1, 1, 4)
        gal.addWidget(QLabel("方式:"), 2, 0)
        self.cap_shot_mode = QComboBox()
        self.cap_shot_mode.addItems(["窗口截屏", "adb 截屏"])
        gal.addWidget(self.cap_shot_mode, 2, 1)
        self.btn_cap_cast = _btn("投屏(scrcpy)")
        self.btn_cap_cast.clicked.connect(self._cap_cast)
        gal.addWidget(self.btn_cap_cast, 2, 2, 1, 2)
        gal.addWidget(QLabel("目标窗口:"), 3, 0)
        r = QHBoxLayout()
        self.cap_win = QLineEdit()
        self.cap_win.setReadOnly(True)
        self.cap_win.setPlaceholderText("窗口截屏时选择")
        b = _btn("选窗")
        b.clicked.connect(self._cap_pick_window)
        r.addWidget(self.cap_win, 1)
        r.addWidget(b)
        gal.addLayout(r, 3, 1, 1, 4)
        gal.addWidget(QLabel("连续(次):"), 4, 0)
        self.cap_adb_loop = QSpinBox()
        self.cap_adb_loop.setRange(0, 999)
        self.cap_adb_loop.setValue(1)
        self.cap_adb_loop.setToolTip("1=单张；0=无限（点停止结束）")
        gal.addWidget(self.cap_adb_loop, 4, 1)
        gal.addWidget(QLabel("间隔(s):"), 4, 2)
        self.cap_adb_int = QDoubleSpinBox()
        self.cap_adb_int.setRange(0.5, 60)
        self.cap_adb_int.setValue(1.0)
        gal.addWidget(self.cap_adb_int, 4, 3)
        brow = QHBoxLayout()
        self.btn_adbshot = _btn("开始采集", primary=True)
        self.btn_adbstop = _btn("停止", danger=True)
        brow.addWidget(self.btn_adbshot)
        brow.addWidget(self.btn_adbstop)
        brow.addStretch(1)
        gal.addLayout(brow, 5, 0, 1, 5)

        # 本机截屏
        gpl = QVBoxLayout()
        br = QHBoxLayout()
        br.addWidget(_btn("摄取全屏", primary=True))
        br.addWidget(_btn("框选区域", primary=True))
        br.addWidget(_btn("停止连续"))
        br.addStretch(1)
        gpl.addLayout(br)
        br_imp = QHBoxLayout()
        self.btn_import = _btn("导入图片文件夹（批量）")
        br_imp.addWidget(self.btn_import)
        br_imp.addStretch(1)
        gpl.addLayout(br_imp)
        ccr = QHBoxLayout()
        ccr.addWidget(QLabel("间隔(ms):"))
        self.sp_interval = QSpinBox()
        self.sp_interval.setRange(100, 60000)
        self.sp_interval.setValue(500)
        ccr.addWidget(self.sp_interval)
        self.ck_fire = QCheckBox("连续截图")
        ccr.addWidget(self.ck_fire)
        ccr.addStretch(1)
        gpl.addLayout(ccr)
        self.lb_cap_dir = QLabel("保存到：未选择项目")
        self.lb_cap_dir.setStyleSheet("color:%s;" % GREEN)
        self.lb_cap_dir.setWordWrap(True)
        gpl.addWidget(self.lb_cap_dir)

        # 采集控件：紧凑排布，超高才滚动（正常窗口无需滚轮）
        top_scroll_w = QWidget()
        tl = QVBoxLayout(top_scroll_w)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(6)
        card_adb = _card("设备采集")
        card_adb.lay.addLayout(gal)
        tl.addWidget(card_adb)
        card_pc = _card("本机截屏")
        card_pc.lay.addLayout(gpl)
        tl.addWidget(card_pc)
        tl.addStretch(1)
        top_scroll = _wrap_scroll(top_scroll_w, min_w=280)
        ll.addWidget(top_scroll, 1)

        # 已采集图片：标题与「一键复制副本」按钮同一行
        card_imgs = QFrame()
        card_imgs.setObjectName("card")
        clay = QVBoxLayout(card_imgs)
        clay.setContentsMargins(12, 10, 12, 12)
        clay.setSpacing(6)
        head = QHBoxLayout(); head.setSpacing(6)
        head_t = QLabel("已采集图片")
        head_t.setObjectName("cardTitle"); head_t.setWordWrap(True)
        head_t.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        head.addWidget(head_t, 1)
        self.btn_cap_dupall = _btn("一键复制全部副本")
        self.btn_cap_dupall.setToolTip("把当前已采集的每张图片各复制一份副本（_copy 后缀）并加入已采集列表")
        self.btn_cap_dupall.clicked.connect(self._cap_dup_images)
        head.addWidget(self.btn_cap_dupall)
        clay.addLayout(head)
        self.cap_imgs = QListWidget()
        self.cap_imgs.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.cap_imgs.customContextMenuRequested.connect(self._cap_img_menu)
        clay.addWidget(self.cap_imgs)
        card_imgs.lay = clay
        ll.addWidget(card_imgs, 1)

        # 日志固定在左下
        self.cap_log = QTextEdit()
        self.cap_log.setReadOnly(True)
        self.cap_log.setMinimumHeight(80)
        self.cap_log.setMaximumHeight(150)
        ll.addWidget(self.cap_log)
        split.addWidget(left)

        # ---- 右侧：预览（主列，自适应） ----
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        self.btn_cap_prev = _btn("◀")
        self.btn_cap_next = _btn("▶")
        self.lb_cap_name = QLabel("尚未截图")
        self.lb_cap_name.setWordWrap(False)
        self.btn_cap_fit = _btn("适配")
        self.cap_zooms = QComboBox()
        self.cap_zooms.addItems(["适配窗口", "100%", "50%", "200%", "400%"])
        self.cap_zooms.setCurrentIndex(0)
        toolbar.addWidget(self.btn_cap_prev)
        toolbar.addWidget(self.btn_cap_next)
        toolbar.addWidget(self.lb_cap_name, 1)
        toolbar.addWidget(self.cap_zooms)
        toolbar.addWidget(self.btn_cap_fit)
        rl.addLayout(toolbar)

        self.cap_scroll = QScrollArea()
        self.cap_scroll.setWidgetResizable(True)
        self.cap_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.cap_scroll.setObjectName("capScroll")
        self.cap_preview = QLabel("截图预览区\n（截图后自动刷新，或点击左侧图片）")
        self.cap_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cap_preview.setObjectName("capPreview")
        self.cap_scroll.setWidget(self.cap_preview)
        rl.addWidget(self.cap_scroll, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([330, 950])

        # 状态
        self._region = None
        self._region_win = None
        self._cap_worker = None
        self._adb_cap_worker = None
        self.cap_loaded = ""
        self._cap_timer = QTimer()
        self._cap_timer.timeout.connect(lambda: self._do_shot(silent=True))

        # 连接
        pc_btns = card_pc.findChildren(QPushButton)
        pc_btns[0].clicked.connect(lambda: self._start_shot("full"))
        pc_btns[1].clicked.connect(lambda: self._start_shot("region"))
        pc_btns[2].clicked.connect(self._stop_capture)
        self.ck_fire.toggled.connect(self._on_fire_toggled)
        self.btn_import.clicked.connect(self._import_images)
        self.btn_adbshot.clicked.connect(self._cap_shot_run)
        self.btn_adbstop.clicked.connect(self._cap_shot_stop)
        self.cap_imgs.itemClicked.connect(lambda it: self._cap_show_img(
            os.path.join(self.pm.images_dir(), it.text())))
        self.btn_cap_prev.clicked.connect(lambda: self._cap_step(-1))
        self.btn_cap_next.clicked.connect(lambda: self._cap_step(1))
        self.btn_cap_fit.clicked.connect(self._cap_fit)
        self.cap_zooms.currentIndexChanged.connect(lambda _i: self._cap_fit())
        return page

    # ---- 真机(adb) 采集 ----
    def _cap_adb_refresh(self):
        devs = base.list_devices()
        self.cap_adb_dev.clear()
        if not devs:
            self.cap_adb_dev.addItem("未检测到设备")
            self._append_log(self.cap_log,
                             "[真机] 未检测到设备：请连接手机/模拟器并开启 USB 调试后刷新。")
            return
        for serial, model in devs:
            self.cap_adb_dev.addItem("%s (%s)" % (model or "未知设备", serial), serial)
        prev = getattr(self, "_adb_serial", "") or ""
        if prev:
            idx = self.cap_adb_dev.findData(prev)
            if idx >= 0:
                self.cap_adb_dev.setCurrentIndex(idx)
        self._append_log(self.cap_log, "[真机] 检测到 %d 台设备" % len(devs))

    def _cap_adb_connect(self):
        """IP:端口 直连，成功后设为默认设备（推理页自动沿用）。"""
        addr = self.cap_ip.text().strip()
        if ":" not in addr:
            QMessageBox.information(self, "提示", "请输入 IP:端口，如 192.168.1.10:5555")
            return
        self._append_log(self.cap_log, "[直连] 正在连接 %s …" % addr)
        serial = base.adb_connect(addr)
        if not serial:
            self._append_log(self.cap_log, "[直连] 连接失败：%s" % addr)
            return
        self._adb_serial = serial
        self.cap_ip.setText("")
        self._cap_adb_refresh()
        self._adb_refresh()
        self._append_log(self.cap_log, "[直连] 已连接 %s，并设为默认设备（推理页沿用）。" % serial)

    def _cap_shot_run(self):
        if self.cap_shot_mode.currentText() == "adb 截屏":
            self._adb_cap_run()
        else:
            self._cap_win_run()

    def _cap_shot_stop(self):
        w = getattr(self, "_cap_win_worker", None)
        if w and w.isRunning():
            w.request_stop()
            w.wait(2500)
            self._cap_win_worker = None
        w2 = getattr(self, "_adb_cap_worker", None)
        if w2 and w2.isRunning():
            w2.terminate()
        self._append_log(self.cap_log, "⏹ 已停止采集")

    def _cap_cast(self):
        dev = self.cap_adb_dev.currentData() or ""
        if not dev:
            QMessageBox.information(self, "提示", "请先选择/直连一台设备")
            return
        exe = os.path.join(SCRCPY_DIR, "scrcpy.exe")
        if not os.path.isfile(exe):
            QMessageBox.warning(
                self, "提示",
                "未找到内置 scrcpy（应已随包分发 V4.1，可能被删除/损坏）。\n"
                "请到 https://github.com/Genymobile/scrcpy/releases\n"
                "重新下载 V4.1，将 scrcpy.exe 放入：%s" % SCRCPY_DIR)
            return
        p = window_overlay.launch_scrcpy(SCRCPY_DIR, dev)
        if p is None:
            QMessageBox.warning(self, "提示", "投屏窗口启动失败，请确认已连接设备。")
            return
        self._append_log(self.cap_log,
                         "[投屏] 已启动 scrcpy 镜像窗口，请到「设备采集」点「选窗」选择它作为窗口截屏目标。")

    def _cap_pick_window(self):
        dlg = window_overlay.WindowPicker(self)
        if dlg.exec():
            if window_overlay.owns_window(dlg.hwnd):
                QMessageBox.warning(self, "提示",
                                    "不能采集本工具自身的窗口（Qt6 GPU 渲染，PrintWindow 采集会闪退）。\n"
                                    "请选择其它窗口，例如投屏/scrcpy 镜像窗口、模拟器或记事本。")
                return
            self._cap_win_hwnd = dlg.hwnd
            self.cap_win.setText("已选：%s" % dlg.title)
            self._append_log(self.cap_log, "[窗口] 已选定「%s」作为窗口截屏目标。" % dlg.title)

    def _cap_win_run(self):
        if not self.pm.current:
            QMessageBox.information(self, "提示", "请先点右上「创建数据集」")
            return
        hwnd = getattr(self, "_cap_win_hwnd", 0)
        if not hwnd:
            QMessageBox.information(self, "提示",
                                    "请先点「选窗」选择要采集的窗口（投屏/模拟器窗口）。")
            return
        w = getattr(self, "_cap_win_worker", None)
        if w and w.isRunning():
            self._append_log(self.cap_log, "[窗口] 已在采集，请先停止。")
            return
        out = self.pm.images_dir()
        w = WinCapWorker(hwnd, out, self.cap_adb_loop.value(), self.cap_adb_int.value())
        # 逐帧实时显示到预览区并追加到列表；完成后 refresh_capture_images 会同步列表并定位到最新一张
        w.saved.connect(self._refresh_capture_new)
        w.finished_count.connect(self._on_win_cap_done)
        w.finished.connect(lambda: self._qt_thread_finished(w, "_cap_win_worker"))
        self._cap_win_worker = w
        w.start()
        self._append_log(self.cap_log, "[窗口] 开始采集窗口 → %s" % out)

    def _on_win_cap_done(self, n):
        # 线程对象由 _qt_thread_finished 在 finished 后统一清理，不在此置 None
        self.refresh_capture_images()
        self.refresh_project_header()
        if n < 0:
            self._append_log(self.cap_log, "✘ 窗口采集异常中断，已停。详细原因见工具目录 crash.log。")
        else:
            self._append_log(self.cap_log, "✔ 窗口采集完成，共 %d 张" % n)

    def _adb_cap_run(self):
        if not self.pm.current:
            QMessageBox.information(self, "提示", "请先点右上「创建数据集」")
            return
        dev = self.cap_adb_dev.currentData() or ""
        if not dev:
            self.cap_adb_dev.clear()
            devs = base.list_devices()
            if not devs:
                QMessageBox.information(self, "提示", "未检测到设备：请点击「刷新」后选择")
                return
            for serial, model in devs:
                self.cap_adb_dev.addItem("%s (%s)" % (model or "未知设备", serial), serial)
            dev = self.cap_adb_dev.currentData() or ""
        out = self.pm.images_dir()
        args = ["shot", "--device", dev, "--out", out,
                "--loop", str(self.cap_adb_loop.value()),
                "--interval", str(self.cap_adb_int.value())]
        w = self._run_async("adb_engine.py", args, self.cap_log,
                            on_done=lambda: self.refresh_capture_images(),
                            on_line=self._on_adb_line)
        self._adb_cap_worker = w
        self._append_log(self.cap_log, "[真机] 开始截屏采集 → %s" % out)

    def _on_adb_line(self, s):
        """真机引擎每存一张就打印 SHOT_PATH=<路径>，此处捕获以逐张刷新预览区。"""
        if s.startswith("SHOT_PATH="):
            p = s[len("SHOT_PATH="):].strip()
            if p and os.path.isfile(p):
                self._refresh_capture_new(p)

    def _adb_cap_stop(self):
        w = getattr(self, "_adb_cap_worker", None)
        if w and w.isRunning():
            # terminate() 会真正杀死 adb_engine 子进程（而非仅中断 QThread），
            # 否则子进程的 --loop N 循环在显示停止后仍会截满剩余次数。
            w.terminate()
            w.wait(3000)
            self._adb_cap_worker = None
            self._append_log(self.cap_log, "⏹ 已停止真机截屏")
        else:
            self._append_log(self.cap_log, "当前没有正在运行的真机截屏")

    # ---- PC 截图 ----
    def _on_fire_toggled(self, on):
        if on:
            self._append_log(self.cap_log, "▶ 开始连续截图…")
            self._do_shot(silent=False)
        else:
            self._cap_timer.stop()
            self._append_log(self.cap_log, "■ 停止连续截图")

    def _start_shot(self, mode):
        if not self.pm.current:
            QMessageBox.information(self, "提示", "请先点右上「创建数据集」")
            return
        if mode == "full":
            self._region = None
            self._do_shot(silent=False)
        else:
            rs = RegionSelect()
            rs.chosen.connect(self._on_region_chosen)
            self._region_win = rs
            rs.show()

    def _on_region_chosen(self, l, t, r, b):
        self._region = (l, t, r, b)
        self._append_log(self.cap_log, "已选区域 %d,%d - %d,%d，正在截取…" % (l, t, r, b))
        # 之前只存坐标没真正截屏 → 框选后无截图。选定后立即触发区域截屏。
        self._do_shot(silent=True)

    def _do_shot(self, silent=False):
        if not self.pm.current:
            return
        out = self.pm.images_dir()
        args = ["--out", out, "--name", "cap_%d.png" % _now_ms()]
        if self._region:
            l, t, r, b = self._region
            args += ["--left", str(l), "--top", str(t), "--right", str(r), "--bottom", str(b)]
        if not silent:
            self._append_log(self.cap_log, "摄屏…")
        w = ProcWorker([base.ENV_PYTHON, base.script("screenshot.py")] + args)

        def on_line(s):
            self._append_log(self.cap_log, s)
            # 每存一张图（引擎打印 SHOT_PATH=）立刻刷新预览区，不等整批结束
            if s.startswith("SHOT_PATH="):
                p = s[len("SHOT_PATH="):].strip()
                if p and os.path.isfile(p):
                    self._refresh_capture_new(p)

        w.line.connect(on_line)
        w.done.connect(lambda rc: self._on_shot_done(rc))
        # 绝不在 done 槽里置 None 释放 QThread：done 发射时线程可能还没完全结束，
        # 立即销毁会撞上 "QThread: Destroyed while thread is still running"(Qt6Core 0xc0000409) 原生崩溃。
        # 统一交给 finished 信号（线程真正结束）后再安全清理。
        w.finished.connect(lambda: self._qt_thread_finished(w, "_cap_worker"))
        if self._cap_worker is not None and self._cap_worker.isRunning():
            return  # 防御：上一张还在跑就不再叠加
        self._cap_worker = w
        w.start()

    def _qt_thread_finished(self, w, attr):
        """QThread 的 finished：线程已完全结束，此时释放/清理该 worker 才安全。
        否则在线程运行中销毁 QThread 对象会导致无 traceback 的原生崩溃(0xc0000409)。"""
        if getattr(self, attr, None) is w:
            setattr(self, attr, None)
        try:
            w.deleteLater()
        except Exception:
            pass

    def _on_shot_done(self, rc):
        # 注意：不在本槽置 self._cap_worker = None（避免销毁运行中的 QThread）；
        # 线程对象由 _qt_thread_finished 在 finished 后统一清理。
        if rc == 0:
            self.lb_cap_dir.setText("保存到：%s" % self.pm.images_dir())
            self.refresh_capture_images()
            if self.ck_fire.isChecked():
                self._cap_timer.start(self.sp_interval.value())
        self.refresh_project_header()

    def _stop_capture(self):
        self._cap_timer.stop()
        self.ck_fire.setChecked(False)
        # 立即杀掉正在执行的那一张截图子进程，避免停止后仍把剩余采集跑完
        if self._cap_worker is not None and self._cap_worker.isRunning():
            self._cap_worker.terminate()
            self._cap_worker.wait(3000)
        self._append_log(self.cap_log, "■ 已停止")

    def _import_images(self):
        """批量导入一个文件夹里所有的图片到项目 images 目录（与采集、标注统一路径）。"""
        if not self.pm.current:
            QMessageBox.information(self, "提示", "请先点右上「创建数据集」")
            return
        src = QFileDialog.getExistingDirectory(self, "选择要导入的图片文件夹")
        if not src:
            return
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        files = sorted(f for f in glob.glob(os.path.join(src, "*.*"))
                       if f.lower().endswith(exts))
        if not files:
            QMessageBox.information(self, "提示", "所选文件夹内没有支持的图片（jpg/png/bmp/webp）")
            return
        tgt = self.pm.images_dir()
        os.makedirs(tgt, exist_ok=True)
        n = 0
        for f in files:
            base = os.path.basename(f)
            out = os.path.join(tgt, base)
            if os.path.exists(out):
                stem, ext = os.path.splitext(base)
                k = 1
                while os.path.exists(os.path.join(tgt, "%s_%d%s" % (stem, k, ext))):
                    k += 1
                out = os.path.join(tgt, "%s_%d%s" % (stem, k, ext))
            try:
                shutil.copyfile(f, out)
                n += 1
            except Exception as e:
                self._append_log(self.cap_log, "导入失败 %s：%s" % (base, e))
        self._append_log(self.cap_log, "✔ 已导入 %d 张图片 → %s" % (n, tgt))
        self.refresh_capture_images()
        self.refresh_project_header()

    # ---- 预览 ----
    def refresh_capture_images(self):
        self.cap_imgs.clear()
        items = self.pm.list_images() if (self.pm.current
                                          and os.path.isdir(self.pm.images_dir())) else []
        for p in items:
            self.cap_imgs.addItem(os.path.basename(p))
        # 自动显示最新一张截图（右侧列表同步高亮到最新）
        if items:
            try:
                self._cap_show_img(items[-1])
                self.cap_imgs.setCurrentRow(len(items) - 1)
            except Exception:
                pass

    def _cap_img_menu(self, pos):
        """右键已采集图片 → 弹窗删除该图片（连同对应标注）。"""
        if not self.pm.current:
            return
        item = self.cap_imgs.itemAt(pos)
        if item is None:
            return
        path = os.path.join(self.pm.images_dir(), item.text())
        menu = QMenu(self)
        act = menu.addAction("删除此图片")
        act2 = menu.addAction("删除此图片及标注")
        cho = menu.exec(self.cap_imgs.mapToGlobal(pos))
        if cho in (act, act2):
            self._delete_captured(path, with_label=(cho is act2))

    def _delete_captured(self, img_path, with_label=False):
        name = os.path.basename(img_path)
        if QMessageBox.question(
                self, "确认",
                "确定删除图片「%s」%s？不可撤销！" % (name, "及其标注文件" if with_label else ""),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        rm = []
        if with_label:
            stem = os.path.splitext(name)[0]
            for f in (os.path.join(self.pm.labels_dir(), stem + ".txt"),
                      os.path.join(self.pm.labels_dir(), stem + ".json")):
                if os.path.isfile(f):
                    rm.append(f)
        if os.path.isfile(img_path):
            rm.append(img_path)
        for f in rm:
            try:
                os.remove(f)
            except OSError as e:
                QMessageBox.warning(self, "删除失败", "%s" % e)
        self._append_log(self.cap_log, "✔ 已删除%s：%s" % ("图片及标注" if with_label else "图片", name))
        self.refresh_capture_images()
        self.refresh_project_header()

    def _cap_dup_images(self):
        """一键把当前已采集的每张图片复制一份副本（_copy 后缀）并加入已采集列表。"""
        if not self.pm.current:
            QMessageBox.information(self, "提示", "请先点右上「创建数据集」")
            return
        items = self.pm.list_images()
        if not items:
            QMessageBox.information(self, "提示", "当前已采集图片为空，无需复制")
            return
        tgt = self.pm.images_dir()
        n = 0
        for p in items:
            stem, ext = os.path.splitext(p)
            out = "%s_copy%s" % (stem, ext)
            k = 2
            while os.path.exists(out):
                out = "%s_copy%d%s" % (stem, k, ext)
                k += 1
            try:
                shutil.copyfile(p, out)
                n += 1
            except Exception as e:
                self._append_log(self.cap_log, "复制失败 %s：%s" % (os.path.basename(p), e))
        self._append_log(self.cap_log, "✔ 已为 %d 张已采集图片创建副本 → %s" % (n, tgt))
        self.refresh_capture_images()
        self.refresh_project_header()

    def _cap_fit(self):
        if not self.cap_loaded or not os.path.isfile(self.cap_loaded):
            return
        pix = QPixmap(self.cap_loaded)
        if pix.isNull():
            return
        iw, ih = pix.width(), pix.height()
        vw = max(self.cap_scroll.viewport().width(), 100)
        vh = max(self.cap_scroll.viewport().height(), 80)
        zopt = self.cap_zooms.currentText()
        if zopt.startswith("适配"):
            s = min(vw / iw, vh / ih)
        else:
            s = float(zopt.strip("%")) / 100.0
        self.cap_preview.setPixmap(pix.scaled(max(1, int(iw * s)), max(1, int(ih * s)),
                                              Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.SmoothTransformation))

    def _cap_show_img(self, path):
        if not os.path.isfile(path):
            return
        self.cap_loaded = path
        pix = QPixmap(path)
        if pix.isNull():
            self.lb_cap_name.setText(os.path.basename(path))
        else:
            self.lb_cap_name.setText("%s  (%d×%d)" % (os.path.basename(path), pix.width(), pix.height()))
        self._cap_fit()

    def _refresh_capture_new(self, path):
        """新存一张图立刻显示：预览区显示该图、右侧列表追加并高亮到该行。
        供窗口/真机/本机截屏的逐张流式刷新共用，不再等到整批结束才更新。"""
        if not path or not os.path.isfile(path):
            return
        base_name = os.path.basename(path)
        found = False
        for i in range(self.cap_imgs.count()):
            if self.cap_imgs.item(i).text() == base_name:
                self.cap_imgs.setCurrentRow(i)
                found = True
                break
        if not found:
            self.cap_imgs.addItem(base_name)
            self.cap_imgs.setCurrentRow(self.cap_imgs.count() - 1)
        self._cap_show_img(path)

    def _cap_step(self, d):
        items = self.pm.list_images()
        if not items:
            return
        idx = 0
        if self.cap_loaded in items:
            idx = items.index(self.cap_loaded)
        idx = max(0, min(len(items) - 1, idx + d))
        self._cap_show_img(items[idx])
        for row in range(self.cap_imgs.count()):
            if self.cap_imgs.item(row).text() == os.path.basename(items[idx]):
                self.cap_imgs.setCurrentRow(row)
                break

    # ============================================================
    # 页面 2：标注（左类别/图片 + 中画布满高 + 右自动标注/数据集）
    #         三栏布局：画布永远占满纵向高度，换分辨率不乱
    # ============================================================
    def _page_annotate(self):
        page = QWidget()
        split = QSplitter(Qt.Orientation.Horizontal)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

        # ---- 左栏：类别 + 图片列表 ----
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        card_cls = _card("类别管理: ID 从 0 连续")
        gl = card_cls.lay
        crow = QHBoxLayout()
        self.edt_cls = QLineEdit()
        self.edt_cls.setPlaceholderText("输入类别名，如 person")
        badd = _btn("添加", primary=True)
        crow.addWidget(self.edt_cls, 1)
        crow.addWidget(badd)
        gl.addLayout(crow)
        self.lst_cls = QListWidget()
        self.lst_cls.setMinimumHeight(70)
        self.lst_cls.setMaximumHeight(160)
        gl.addWidget(self.lst_cls)
        brow = QHBoxLayout()
        self.btn_del_cls = _btn("删除选中")
        self.btn_clear_cls = _btn("清空全部", danger=True)
        brow.addWidget(self.btn_del_cls)
        brow.addWidget(self.btn_clear_cls)
        brow.addStretch(1)
        gl.addLayout(brow)
        ll.addWidget(card_cls)
        card_ai = _card("图片（右键可删除该图）")
        gail = card_ai.lay
        frow = QHBoxLayout()
        self.ann_filter = QComboBox()
        self.ann_filter.addItems(["全部", "未标注", "已标注"])
        frow.addWidget(QLabel("筛选:"))
        frow.addWidget(self.ann_filter, 1)
        gail.addLayout(frow)
        self.lst_imgs = QListWidget()
        self.lst_imgs.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.lst_imgs.customContextMenuRequested.connect(self._on_img_list_menu)
        gail.addWidget(self.lst_imgs, 1)
        ll.addWidget(card_ai, 1)
        left_scroll = _wrap_scroll(left, min_w=220)
        split.addWidget(left_scroll)

        # ---- 中栏：画布满高 ----
        center = QWidget()
        cl = QVBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        self.btn_rect = _btn("▭ 矩形", primary=True)
        self.btn_poly = _btn("⅀ 多边形")
        self.btn_prev = _btn("◀")
        self.btn_next = _btn("▶")
        self.lb_imgname = QLabel("未加载")
        self.lb_zoom = QLabel("100%")
        self.btn_fit = _btn("适配")
        self.btn_del = _btn("删除", danger=True)
        self.btn_save = _btn("保存", primary=True)
        self.ck_autosave = QCheckBox("自动保存")
        self.ck_autosave.setChecked(True)
        toolbar.addWidget(self.btn_rect)
        toolbar.addWidget(self.btn_poly)
        toolbar.addSpacing(4)
        toolbar.addWidget(self.btn_prev)
        toolbar.addWidget(self.btn_next)
        toolbar.addSpacing(4)
        toolbar.addWidget(self.btn_fit)
        toolbar.addWidget(self.lb_zoom)
        toolbar.addStretch(1)
        toolbar.addWidget(self.ck_autosave)
        toolbar.addWidget(self.btn_del)
        toolbar.addWidget(self.btn_save)
        cl.addLayout(toolbar)

        from label.canvas import Canvas
        self.ann_canvas = Canvas()
        cl.addWidget(self.ann_canvas, 1)
        try:
            self.ann_canvas.set_bg(QColor(FIELD))
        except Exception:
            pass
        hint = QLabel("画布：滚轮缩放 · 中键平移 · 左键新建框(右键闭合多边形) · 点选后拖动移动/顶点 · W矩形 E多边形 DEL删除 A/D上一张/下一张 · 空格跳未标注")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        cl.addWidget(hint)
        split.addWidget(center)

        # ---- 右栏：自动标注 + 数据集 + 日志（超高→滚动） ----
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        right_top = QWidget()
        rtl = QVBoxLayout(right_top)
        rtl.setContentsMargins(0, 0, 0, 0)
        rtl.setSpacing(6)

        card_cur = _card("当前图片标注（右键：删除/复制/改色/改类）")
        ccur = card_cur.lay
        self.lst_cur_shapes = QListWidget()
        self.lst_cur_shapes.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.lst_cur_shapes.customContextMenuRequested.connect(self._on_cur_shape_menu)
        ccur.addWidget(self.lst_cur_shapes, 1)
        crow = QHBoxLayout()
        self.btn_cur_del = _btn("删除选中")
        self.btn_cur_clear = _btn("清空本图")
        self.btn_cur_clearall = _btn("清空全部图片标注")
        crow.addWidget(self.btn_cur_del)
        crow.addWidget(self.btn_cur_clear)
        crow.addWidget(self.btn_cur_clearall)
        crow.addStretch(1)
        ccur.addLayout(crow)
        rtl.addWidget(card_cur)

        card_auto = _card("自动标注")
        va = QVBoxLayout()
        card_auto.lay.addLayout(va)
        va.setSpacing(4)
        f13 = QFont()
        f13.setPointSize(9)
        _md = base.model_basename()

        def _small(w):
            w.setProperty("compact", "1")
            _repolish(w)
            w.setFixedHeight(26)
            return w

        # 检测权重
        r = QHBoxLayout()
        lb = QLabel("检测权重:"); lb.setFont(f13)
        r.addWidget(lb)
        self.aa_det = QComboBox(); _small(self.aa_det)
        self.aa_det.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.aa_det.setMinimumContentsLength(6)
        for _n in _md:
            self.aa_det.addItem(_n, _md[_n])
        bb = _btn("浏览…"); _small(bb)
        bb.clicked.connect(lambda: self._pick_model(self.aa_det))
        r.addWidget(self.aa_det, 1)
        r.addWidget(bb)
        va.addLayout(r)
        # SAM 权重
        r = QHBoxLayout()
        lb = QLabel("SAM权重:"); lb.setFont(f13)
        r.addWidget(lb)
        self.aa_sam = QLineEdit(); _small(self.aa_sam)
        self.aa_sam.setText(base.find_sam2_weight() or "auto")
        bb = _btn("浏览…"); _small(bb)
        bb.clicked.connect(self._pick_sam)
        r.addWidget(self.aa_sam, 1)
        r.addWidget(bb)
        va.addLayout(r)
        # 模式 / 格式
        r = QHBoxLayout()
        lb = QLabel("模式:"); lb.setFont(f13)
        r.addWidget(lb)
        self.aa_mode = QComboBox(); _small(self.aa_mode)
        self.aa_mode.addItems(["fast 框", "seg 分割"])
        r.addWidget(self.aa_mode)
        lb = QLabel("格式:"); lb.setFont(f13)
        r.addWidget(lb)
        self.aa_fmt = QComboBox(); _small(self.aa_fmt)
        self.aa_fmt.addItems(["bbox", "poly"])
        r.addWidget(self.aa_fmt)
        va.addLayout(r)
        # conf / 覆盖旧标签
        r = QHBoxLayout()
        lb = QLabel("conf:"); lb.setFont(f13)
        r.addWidget(lb)
        self.aa_conf = QDoubleSpinBox(); _small(self.aa_conf)
        self.aa_conf.setRange(0.05, 0.95)
        self.aa_conf.setSingleStep(0.05)
        self.aa_conf.setValue(0.25)
        r.addWidget(self.aa_conf)
        self.ck_auto_over = QCheckBox("覆盖旧标签"); self.ck_auto_over.setFont(f13)
        r.addWidget(self.ck_auto_over)
        r.addStretch(1)
        va.addLayout(r)
        bauto = _btn("开始自动标注", primary=True)
        _small(bauto)
        va.addWidget(bauto)
        rtl.addWidget(card_auto)

        card_ds = _card("数据集生成")
        gdl = QGridLayout()
        card_ds.lay.addLayout(gdl)
        gdl.setVerticalSpacing(6)
        gdl.addWidget(QLabel("图片:"), 0, 0)
        self.ds_imgdir = QLineEdit()
        b = _btn("浏览…")
        b.clicked.connect(lambda: self._pick_dir_into(self.ds_imgdir))
        gdl.addWidget(self.ds_imgdir, 0, 1)
        gdl.addWidget(b, 0, 2)
        gdl.addWidget(QLabel("类别:"), 1, 0)
        self.ds_cls = QLineEdit()
        b2 = _btn("浏览…")
        b2.clicked.connect(lambda: self._pick_file_into(self.ds_cls))
        gdl.addWidget(self.ds_cls, 1, 1)
        gdl.addWidget(b2, 1, 2)
        gdl.addWidget(QLabel("输出:"), 2, 0)
        self.ds_out = QLineEdit()
        b3 = _btn("浏览…")
        b3.clicked.connect(lambda: self._pick_dir_into(self.ds_out))
        gdl.addWidget(self.ds_out, 2, 1)
        gdl.addWidget(b3, 2, 2)
        gdl.addWidget(QLabel("验证比:"), 3, 0)
        self.ds_val = QDoubleSpinBox()
        self.ds_val.setRange(0.05, 0.5)
        self.ds_val.setSingleStep(0.05)
        self.ds_val.setValue(0.2)
        gdl.addWidget(self.ds_val, 3, 1)
        bds = _btn("生成数据集", primary=True)
        gdl.addWidget(bds, 3, 2)
        rtl.addWidget(card_ds)
        rtl.addStretch(1)
        right_scroll = _wrap_scroll(right_top, min_w=300)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.aa_log = QTextEdit()
        self.aa_log.setReadOnly(True)
        self.aa_log.setMinimumHeight(70)
        self.aa_log.setMaximumHeight(140)
        rl.addWidget(right_scroll, 1)
        rl.addWidget(self.aa_log)
        right.setMinimumWidth(300)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([165, 700, 370])

        # 状态
        self.ann_all = []
        self.ann_imgs = []
        self.ann_idx = -1
        self._ann_undo = []
        self._cur_lab_st = None

        badd.clicked.connect(self._add_class)
        self.btn_del_cls.clicked.connect(self._del_class)
        self.btn_clear_cls.clicked.connect(self._clear_classes)
        self.btn_rect.clicked.connect(lambda: self._ann_mode("rect"))
        self.btn_poly.clicked.connect(lambda: self._ann_mode("polygon"))
        self.btn_del.clicked.connect(self._ann_delete)
        self.btn_save.clicked.connect(self._ann_save_current)
        self.lst_imgs.itemClicked.connect(self._on_img_clicked)
        self.lst_cls.itemChanged.connect(self._on_class_check)
        self.btn_prev.clicked.connect(lambda: self._ann_step(-1))
        self.btn_next.clicked.connect(lambda: self._ann_step(1))
        self.btn_fit.clicked.connect(self._ann_fit)
        self.ann_canvas.shape_added.connect(lambda _s: (self._undo_push(), self._refresh_cur_shapes()))
        self.ann_canvas.shape_deleted.connect(lambda _s: (self._undo_push(), self._refresh_cur_shapes()))
        self.ann_canvas.selection_changed.connect(lambda _s: (self._undo_push(), self._refresh_cur_shapes()))
        self.ann_canvas.class_needed.connect(self._on_class_needed)
        self.ann_canvas.shape_context.connect(self._on_shape_context)
        self.lst_cur_shapes.itemClicked.connect(self._on_cur_shape_click)
        self.btn_cur_del.clicked.connect(self._on_cur_shape_delete)
        self.btn_cur_clear.clicked.connect(self._on_cur_shape_clear)
        self.btn_cur_clearall.clicked.connect(self._ann_clear_all)
        self.ann_filter.currentIndexChanged.connect(self._ann_refilter)
        bauto.clicked.connect(self._auto_run)
        bds.clicked.connect(self._ds_run)
        self._ann_mode("rect")
        self._default_ds_paths()
        self._refresh_classes()
        QShortcut(QKeySequence("W"), page).activated.connect(lambda: self._ann_mode("rect"))
        QShortcut(QKeySequence("E"), page).activated.connect(lambda: self._ann_mode("polygon"))
        QShortcut(QKeySequence("Del"), page).activated.connect(self._ann_delete)
        QShortcut(QKeySequence("A"), page).activated.connect(lambda: self._ann_step(-1))
        QShortcut(QKeySequence("D"), page).activated.connect(lambda: self._ann_step(1))
        sp = QShortcut(QKeySequence("Space"), page)
        sp.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sp.activated.connect(self._on_space_next_unlabeled)
        return page

    # ---- 类别管理 ----
    def _refresh_classes(self):
        # 记住当前勾选的类别，刷新后保持
        prev = None
        for i in range(self.lst_cls.count()):
            if self.lst_cls.item(i).checkState() == Qt.CheckState.Checked:
                prev = self.lst_cls.item(i).data(Qt.ItemDataRole.UserRole)
                break
        names = self.pm.load_classes()
        self.lst_cls.clear()
        self._cls_loading = True
        for i, n in enumerate(names):
            it = QListWidgetItem("%d  %s" % (i, n))
            it.setData(Qt.ItemDataRole.UserRole, i)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if i == prev else Qt.CheckState.Unchecked)
            self.lst_cls.addItem(it)
        self._cls_loading = False
        if hasattr(self, "ann_canvas"):
            if prev is not None:
                self.ann_canvas.set_current_class(prev)
            else:
                self.ann_canvas.clear_class()
        # 按类名把持久化的类配色映射为 {class_id: hex}，交给画布
        colors = self.pm.load_class_colors()
        cmap = {}
        for i, n in enumerate(names):
            if n in colors and colors[n]:
                cmap[i] = colors[n]
        self.ann_canvas.apply_class_colors(cmap)

    def _add_class(self):
        if not self.pm.current:
            QMessageBox.information(self, "提示", "请先点右上「创建数据集」再添加类别")
            return
        name = self.edt_cls.text().strip()
        if not name:
            return
        names = self.pm.load_classes()
        if name in names:
            QMessageBox.information(self, "提示", "类别已存在: %s" % name)
            return
        names.append(name)
        self.pm.save_classes(names)
        self.edt_cls.clear()
        self._refresh_classes()

    def _del_class(self):
        cur = self.lst_cls.currentItem()
        if not cur:
            QMessageBox.information(self, "提示", "请先选中要删除的类别")
            return
        names = self.pm.load_classes()
        cid = cur.data(Qt.ItemDataRole.UserRole)
        name = names[cid] if 0 <= cid < len(names) else ""
        if QMessageBox.question(self, "确认", "删除类别「%s」？\n删除后其已有标注将失效。是否继续？" % name,
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        if 0 <= cid < len(names):
            names.pop(cid)
        self.pm.save_classes(names)
        self._refresh_classes()

    def _clear_classes(self):
        names = self.pm.load_classes()
        if not names:
            QMessageBox.information(self, "提示", "当前没有任何类别可清空")
            return
        if QMessageBox.question(self, "确认",
                                "确定清空当前数据集的全部类别？\n所有已有标注将失效（不可撤销）。",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.pm.save_classes([])
        self._refresh_classes()
        self.statusBar().showMessage("已清空当前数据集全部类别")

    def _on_class_check(self, item):
        """左侧类别勾选=单选。勾选后拉框直接使用该类别，不再弹窗。"""
        if getattr(self, "_cls_loading", False):
            return
        if item.checkState() == Qt.CheckState.Checked:
            self._cls_loading = True
            for i in range(self.lst_cls.count()):
                it = self.lst_cls.item(i)
                if it is not item and it.checkState() == Qt.CheckState.Checked:
                    it.setCheckState(Qt.CheckState.Unchecked)
            self._cls_loading = False
            cid = item.data(Qt.ItemDataRole.UserRole)
            self.ann_canvas.set_current_class(cid)
            self.lst_cls.setCurrentItem(item)
            self.statusBar().showMessage("当前标注类别：%s" % item.text())
        else:
            remain = False
            for i in range(self.lst_cls.count()):
                if self.lst_cls.item(i).checkState() == Qt.CheckState.Checked:
                    remain = True
                    break
            if not remain:
                self.ann_canvas.clear_class()
                self.statusBar().showMessage("未选标注类别（拉框时将弹出类别选择）")

    def _on_class_needed(self):
        if self.tabs_w.currentWidget() is not self._sc_annotate:
            return
        if getattr(self, "_cls_dlg_open", False):
            return
        self._choose_class()

    def _choose_class(self):
        """弹窗：从已有类别中选择，或输入新建类别名。选中后同步勾选左侧列表。"""
        dlg = QDialog(self)
        dlg.setWindowTitle("选择 / 创建标注类别")
        dlg.setMinimumWidth(300)
        lay = QVBoxLayout(dlg)
        tip = QLabel("选择下方类别，或输入新类别名后点「新建」")
        tip.setWordWrap(True)
        lay.addWidget(tip)
        lw = QListWidget()
        names = self.pm.load_classes()
        for i, n in enumerate(names):
            it = QListWidgetItem("%d  %s" % (i, n))
            it.setData(Qt.ItemDataRole.UserRole, i)
            lw.addItem(it)
        lay.addWidget(lw, 1)
        row = QHBoxLayout()
        ed = QLineEdit()
        ed.setPlaceholderText("新类别名，如 helmet")
        row.addWidget(ed, 1)
        bnew = _btn("新建", primary=True)
        row.addWidget(bnew)
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        lay.addWidget(bb)

        result = {"cid": None, "changed": False}

        def use_new():
            name = ed.text().strip()
            if not name:
                self.statusBar().showMessage("请输入类别名")
                return
            if name in names:
                result["cid"] = names.index(name)
            else:
                names.append(name)
                self.pm.save_classes(names)
                result["cid"] = len(names) - 1
                result["changed"] = True
            dlg.accept()

        def use_sel():
            it = lw.currentItem()
            if it:
                result["cid"] = it.data(Qt.ItemDataRole.UserRole)
                dlg.accept()

        def on_dbl(it):
            result["cid"] = it.data(Qt.ItemDataRole.UserRole)
            dlg.accept()

        bnew.clicked.connect(use_new)
        lw.itemDoubleClicked.connect(on_dbl)
        bb.accepted.connect(use_sel)
        bb.rejected.connect(dlg.reject)

        self._cls_dlg_open = True
        try:
            dlg.exec()
        finally:
            self._cls_dlg_open = False
        cid = result["cid"]
        if cid is None:
            return
        if result["changed"]:
            self._refresh_classes()
        if hasattr(self, "ann_canvas"):
            # 给刚绘制的形状打上所选/新建类别，随后复位为未选中，不自动勾选
            self.ann_canvas.set_current_class(cid)
            self.ann_canvas.clear_class()
        self._cls_loading = True
        for i in range(self.lst_cls.count()):
            it = self.lst_cls.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == cid:
                self.lst_cls.setCurrentItem(it)
            it.setCheckState(Qt.CheckState.Unchecked)
        self._cls_loading = False
        self.statusBar().showMessage(
            "已为该标注使用类别「%s」；如需持续标注请在左侧自行勾选"
            % (self.pm.load_classes()[cid] if cid < len(self.pm.load_classes()) else cid))

    def _shape_qcolor(self, sh):
        from label.canvas import _color_for
        if hasattr(self, "ann_canvas"):
            cc = self.ann_canvas.class_color(sh.class_id)
            if cc:
                q = QColor(cc)
                if q.isValid():
                    return q
        return _color_for(sh.class_id)

    # ---- 当前图片标注列表 ----
    def _refresh_cur_shapes(self):
        if not hasattr(self, "lst_cur_shapes"):
            return
        self.lst_cur_shapes.clear()
        if not hasattr(self, "ann_canvas"):
            return
        names = self.pm.load_classes()
        for i, sh in enumerate(self.ann_canvas.shapes):
            nm = names[sh.class_id] if 0 <= sh.class_id < len(names) else ("cls%d" % sh.class_id)
            if sh.is_rect:
                xs = [p[0] for p in sh.points]
                ys = [p[1] for p in sh.points]
                desc = "%d  %s  (%.0f,%.0f)-(%.0f,%.0f)" % (i, nm, min(xs), min(ys), max(xs), max(ys))
            else:
                desc = "%d  %s  多边形(%d点)" % (i, nm, len(sh.points))
            item = QListWidgetItem(desc)
            item.setData(Qt.ItemDataRole.UserRole, i)
            item.setForeground(self._shape_qcolor(sh))
            self.lst_cur_shapes.addItem(item)
        if self.ann_canvas.selected in self.ann_canvas.shapes:
            self.lst_cur_shapes.setCurrentRow(self.ann_canvas.shapes.index(self.ann_canvas.selected))

    def _on_cur_shape_click(self, item):
        if not hasattr(self, "ann_canvas"):
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        if 0 <= idx < len(self.ann_canvas.shapes):
            self.ann_canvas.selected = self.ann_canvas.shapes[idx]
            self.ann_canvas.update()

    def _on_cur_shape_delete(self):
        if not hasattr(self, "ann_canvas"):
            return
        item = self.lst_cur_shapes.currentItem()
        if item:
            idx = item.data(Qt.ItemDataRole.UserRole)
            if 0 <= idx < len(self.ann_canvas.shapes):
                self.ann_canvas.delete_shape(self.ann_canvas.shapes[idx])
                self._refresh_cur_shapes()

    def _on_cur_shape_clear(self):
        if not hasattr(self, "ann_canvas"):
            return
        if QMessageBox.question(self, "确认", "清除当前图片的全部标注框？",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self.ann_canvas.shapes = []
            self.ann_canvas.selected = None
            self.ann_canvas.update()
            self._refresh_cur_shapes()

    def _on_cur_shape_menu(self, pos):
        if not hasattr(self, "ann_canvas"):
            return
        item = self.lst_cur_shapes.itemAt(pos)
        if item is None:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        if not (0 <= idx < len(self.ann_canvas.shapes)):
            return
        sh = self.ann_canvas.shapes[idx]
        self.ann_canvas.selected = sh
        self.ann_canvas.update()
        self._show_shape_menu(sh, self.lst_cur_shapes.mapToGlobal(pos))

    def _on_shape_context(self, sh):
        """画布内右键：命中标注→弹出编辑菜单；空白→弹「删除该图片」等操作。"""
        if self.tabs_w.currentWidget() is not self._sc_annotate:
            return
        if sh is None:
            self._show_blank_menu(QCursor.pos())
            return
        self._show_shape_menu(sh, QCursor.pos())

    def _show_blank_menu(self, global_pos):
        menu = QMenu(self)
        a_del = menu.addAction("删除该图片")
        a_del.setToolTip("删除当前图片及其标签文件（需确认）")
        chosen = menu.exec(global_pos)
        if chosen is a_del:
            self._ann_delete_image()

    def _show_shape_menu(self, sh, global_pos):
        names = self.pm.load_classes()
        cname = names[sh.class_id] if 0 <= sh.class_id < len(names) else ("cls%d" % sh.class_id)
        menu = QMenu(self)
        a_del = menu.addAction("删除标注")
        a_copy = menu.addAction("复制（点击画面以该点为中心粘贴）")
        a_color = menu.addAction("更改类别「%s」标注颜色（永久）…" % cname)
        a_rename = menu.addAction("重命名类别「%s」（全数据集生效）…" % cname)
        sub = menu.addMenu("设为类别 ▸")
        for i, n in enumerate(names):
            act = sub.addAction("%d  %s" % (i, n))
            act.setCheckable(True)
            act.setChecked(i == sh.class_id)
            act.setData(i)
        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen is a_del:
            self.ann_canvas.delete_shape(sh)
            self._refresh_cur_shapes()
        elif chosen is a_copy:
            self.ann_canvas.copy_shape(sh)
            self.statusBar().showMessage("已复制，点击画面以该点为中心粘贴")
        elif chosen is a_color:
            self._set_class_color(sh.class_id)
        elif chosen is a_rename:
            self._rename_class(sh.class_id)
        else:
            cid = chosen.data() if chosen.data() is not None else None
            names2 = self.pm.load_classes()
            if cid is not None and 0 <= cid < len(names2) and cid != sh.class_id:
                sh.class_id = cid
                self.ann_canvas.update()
                self._refresh_cur_shapes()

    def _set_class_color(self, cid):
        """永久修改某类别颜色：改的是"类"而非某一张图，切图不还原。"""
        names = self.pm.load_classes()
        cname = names[cid] if 0 <= cid < len(names) else ("cls%d" % cid)
        cur = self.ann_canvas.class_color(cid)
        if not cur:
            from label.canvas import _color_for
            cur = _color_for(cid)
        c = QColorDialog.getColor(cur, self, "更改类别「%s」的标注颜色（永久生效）" % cname)
        if not c.isValid():
            return
        colors = self.pm.load_class_colors()
        colors[cname] = c.name().upper()
        self.pm.save_class_colors(colors)
        self.ann_canvas.set_class_color(cid, c.name().upper())
        self._refresh_cur_shapes()
        self.statusBar().showMessage("类别「%s」颜色已永久改为 %s" % (cname, c.name().upper()))

    def _rename_class(self, cid):
        """重命名某类别（全数据集生效）：
        - 改 classes.txt / labels.json / class_colors.json（颜色键按类名迁移）
        - 同步当前数据集的 data.yaml（names 段整段全文本替换；类名仅出现在 names 段，安全）
        - 标签 txt 的 class_id 不变（数值），因此所有图片的标注无需改
        - 命名后 UI 立即刷新当前形状列表与所属面板"""
        from PySide6.QtWidgets import QInputDialog, QMessageBox
        names = self.pm.load_classes()
        if not (0 <= cid < len(names)):
            QMessageBox.warning(self, "重命名", "类别索引无效。")
            return
        cname = names[cid]
        new, ok = QInputDialog.getText(self, "重命名类别", "新名称（当前：%s）:" % cname, text=cname)
        if not ok:
            return
        new = (new or "").strip()
        if not new:
            return
        if new == cname:
            return
        if new in names:
            QMessageBox.warning(self, "重命名", "类别名「%s」已存在，无法重命名。" % new)
            return
        # 1. 更新 classes
        names[cid] = new
        self.pm.save_classes(names)
        # 2. 迁移 class_colors.json（按类名键 → 旧名条 rename 到新名）
        try:
            colors = self.pm.load_class_colors()
            if cname in colors:
                colors[new] = colors.pop(cname)
                self.pm.save_class_colors(colors)
        except Exception as e:
            print("rename colors:", e)
        # 3. 同步 data.yaml（若存在）：类名仅出现在 names 段，整文件替换安全
        try:
            if self.pm.current:
                yp = os.path.join(self.pm.current, "data.yaml")
                if os.path.isfile(yp):
                    with io.open(yp, "r", encoding="utf-8") as f:
                        ytxt = f.read()
                    if cname in ytxt:
                        with io.open(yp, "w", encoding="utf-8") as f:
                            f.write(ytxt.replace(cname, new))
        except Exception as e:
            print("rename yaml:", e)
        # 4. 刷新 UI：当前形状列表（class_id 不变、显示名变化）+ 类别管理/下拉/列表等
        self._refresh_cur_shapes()
        self.statusBar().showMessage("类别「%s」→「%s」已全数据集生效（含 data.yaml）" % (cname, new))
        # 类别管理 chips 下拉等依赖 names 的面板让用户刷新（切数据集/重启 GUI 自动重画）

    # ---- 删除图片 ----
    def _ann_delete_image(self):
        if 0 <= self.ann_idx < len(self.ann_imgs):
            self._delete_image_path(self.ann_imgs[self.ann_idx])

    def _on_img_list_menu(self, pos):
        item = self.lst_imgs.itemAt(pos)
        if item is None:
            return
        path = os.path.join(self.pm.images_dir(), item.text())
        if not os.path.isfile(path):
            return
        menu = QMenu(self)
        a_open = menu.addAction("在此打开")
        a_del = menu.addAction("删除该图片")
        chosen = menu.exec(self.lst_imgs.mapToGlobal(pos))
        if chosen is a_open:
            self._on_img_clicked(item)
        elif chosen is a_del:
            self._delete_image_path(path)

    def _delete_image_path(self, path):
        if not path or not os.path.isfile(path):
            return
        if QMessageBox.question(
                self, "确认", "确定删除图片\n%s\n？\n（将一并删除其同名标签文件）" % os.path.basename(path),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            os.remove(path)
            stem = os.path.splitext(os.path.basename(path))[0]
            lab = os.path.join(self.pm.labels_dir(), stem + ".txt")
            if os.path.isfile(lab):
                os.remove(lab)
        except Exception as e:
            QMessageBox.warning(self, "删除失败", "删除图片出错：%s" % e)
            return
        self.statusBar().showMessage("已删除图片：%s" % os.path.basename(path))
        self._ann_load_list()
        self.refresh_capture_images()

    # ---- 手动标注 ----
    def _ann_mode(self, mode):
        if not hasattr(self, "ann_canvas") or self.tabs_w.currentWidget() is not self._sc_annotate:
            return
        self.ann_canvas.drag_mode = mode
        rect = mode == "rect"
        self.btn_rect.setProperty("mode", "on" if rect else "off")
        self.btn_poly.setProperty("mode", "on" if not rect else "off")
        _repolish(self.btn_rect)
        _repolish(self.btn_poly)

    def _ann_load_list(self):
        """从磁盘重扫全部图片，并按当前筛选刷新左侧列表。"""
        self.ann_all = self.pm.list_images()
        self._ann_refilter()

    def _ann_refilter(self, *_):
        if not hasattr(self, "ann_filter"):
            return
        cur = self.ann_imgs[self.ann_idx] if 0 <= self.ann_idx < len(self.ann_imgs) else None
        f = self.ann_filter.currentText()
        if f == "未标注":
            self.ann_imgs = [p for p in self.ann_all if not self._is_annotated(p)]
        elif f == "已标注":
            self.ann_imgs = [p for p in self.ann_all if self._is_annotated(p)]
        else:
            self.ann_imgs = list(self.ann_all)
        self.ann_idx = -1
        self.lst_imgs.clear()
        for p in self.ann_imgs:
            self.lst_imgs.addItem(os.path.basename(p))
        if cur and cur in self.ann_imgs:
            self._ann_load_index(self.ann_imgs.index(cur), refresh_list=True)
        elif self.ann_imgs:
            self._ann_load_index(0)
        else:
            if hasattr(self, "ann_canvas"):
                self.ann_canvas.clear()
            if hasattr(self, "lb_imgname"):
                self.lb_imgname.setText("— 无匹配图片 —")
            self._ann_ui_refresh()
        self.refresh_project_header()

    def _is_annotated(self, im):
        lab = self.pm.labels_dir()
        txt = os.path.join(lab, os.path.splitext(os.path.basename(im))[0] + ".txt")
        return os.path.isfile(txt) and os.path.getsize(txt) > 0

    def _lab_stat(self, path):
        txt = os.path.join(self.pm.labels_dir(), os.path.splitext(os.path.basename(path))[0] + ".txt")
        try:
            return os.path.getsize(txt), os.path.getmtime(txt)
        except OSError:
            return None

    def _refresh_tick(self):
        """低频轮询：磁盘上的图片/标注被外部增删时，实时同步计数与列表，无需重启。"""
        try:
            if not hasattr(self, "ann_all") or not hasattr(self, "ck_autosave"):
                return
            if self.pm.current and not os.path.isdir(self.pm.current):
                # 当前活动数据集目录已被外部删除 → 重置为未创建态，避免残留类/路径
                self.pm.current = ""
                self.pm.save_state()
                self.refresh_project_header()
                try:
                    self._refresh_classes()
                except Exception:
                    pass
                return
            disk = self.pm.list_images()
            if disk != self.ann_all:
                self._ann_load_list()
                return
            self.refresh_project_header()
            if self.ck_autosave.isChecked() and hasattr(self, "ann_canvas") and \
                    self.ann_canvas.has_image() and 0 <= self.ann_idx < len(self.ann_imgs):
                st = self._lab_stat(self.ann_imgs[self.ann_idx])
                if st != self._cur_lab_st:
                    self._cur_lab_st = st
                    self._ann_load_index(self.ann_idx, refresh_list=True)
        except Exception:
            pass

    def _on_space_next_unlabeled(self):
        fw = self.focusWidget()
        # 正在输入/操作列表时不应被空格打断
        if isinstance(fw, (QLineEdit, QTextEdit)) or fw is self.lst_cls:
            return
        self._ann_next_unlabeled()

    def _ann_next_unlabeled(self):
        if self.tabs_w.currentWidget() is not self._sc_annotate or not self.ann_imgs:
            return
        n = len(self.ann_imgs)
        start = (self.ann_idx + 1) % n
        i = start
        for _ in range(n):
            if not self._is_annotated(self.ann_imgs[i]):
                self._ann_load_index(i)
                return
            i = (i + 1) % n
        self.statusBar().showMessage("没有更多未标注图片")

    def _ann_clear_all(self):
        ret = QMessageBox.question(
            self, "确认",
            "将清空当前项目【所有图片】的标注（删除全部标签文件），不可撤销。确定继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if ret != QMessageBox.StandardButton.Yes:
            return
        ld = self.pm.labels_dir()
        if os.path.isdir(ld):
            for f in os.listdir(ld):
                p = os.path.join(ld, f)
                if f.lower().endswith(".txt") and os.path.isfile(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
        self._cur_lab_st = None
        if hasattr(self, "ann_canvas"):
            self.ann_canvas.shapes = []
            self.ann_canvas.update()
        self._ann_load_list()
        self._ann_ui_refresh()

    def _ann_load_index(self, idx, refresh_list=True):
        if idx < 0 or idx >= len(self.ann_imgs):
            return
        if self.ck_autosave.isChecked() and self.ann_idx >= 0 and \
                self.ann_idx != idx and self.ann_idx < len(self.ann_imgs):
            self._ann_save_current(silent=True)
        self.ann_idx = idx
        path = self.ann_imgs[idx]
        ok = self.ann_canvas.set_image(path)
        if not ok:
            return
        w, h = self.ann_canvas.image_size()
        lab = os.path.join(self.pm.labels_dir(), os.path.splitext(os.path.basename(path))[0] + ".txt")
        self.ann_canvas.shapes = []
        if os.path.isfile(lab):
            from label.shape import Shape
            for ln in open(lab, encoding="utf-8", errors="ignore"):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    parts = ln.split()
                    sh = Shape.from_label(int(float(parts[0])), parts[1:], w, h)
                    if sh and sh.points:
                        self.ann_canvas.shapes.append(sh)
                except Exception:
                    continue
        self.ann_canvas.update()
        self._cur_lab_st = self._lab_stat(path)
        self._refresh_classes()
        self._ann_fit()
        if refresh_list:
            self.lst_imgs.setCurrentRow(idx)
        self._ann_ui_refresh()

    def _ann_ui_refresh(self):
        self._refresh_cur_shapes()
        if 0 <= self.ann_idx < len(self.ann_imgs):
            self.lb_imgname.setText(os.path.basename(self.ann_imgs[self.ann_idx]))
        self.refresh_project_header()

    def _ann_step(self, d):
        if self.tabs_w.currentWidget() is not self._sc_annotate or not self.ann_imgs:
            return
        new = self.ann_idx + d
        if 0 <= new < len(self.ann_imgs):
            try:
                self._ann_load_index(new)
            except Exception as e:
                self.statusBar().showMessage("切换图片出错：%s" % e)

    def _on_img_clicked(self, item):
        try:
            self._ann_load_index(self.lst_imgs.row(item))
        except Exception as e:
            self.statusBar().showMessage("加载图片出错：%s" % e)

    def _ann_fit(self):
        if hasattr(self, "ann_canvas") and self.ann_canvas.has_image():
            cw, ch = self.ann_canvas.width(), self.ann_canvas.height()
            iw, ih = self.ann_canvas.image_size()
            if iw > 0 and ih > 0 and cw > 20 and ch > 20:
                self.ann_canvas.zoom = min(cw / iw, ch / ih) * 0.95
                self.ann_canvas.pan.setX((cw - iw * self.ann_canvas.zoom) / 2)
                self.ann_canvas.pan.setY((ch - ih * self.ann_canvas.zoom) / 2)
                self.ann_canvas.update()
                self.lb_zoom.setText("%d%%" % (self.ann_canvas.zoom * 100))

    def _ann_delete(self):
        if hasattr(self, "ann_canvas") and self.tabs_w.currentWidget() is self._sc_annotate:
            self.ann_canvas.delete_selected()
            self._undo_push()

    def _ann_save_current(self, silent=False):
        if not (hasattr(self, "ann_canvas") and self.ann_canvas.has_image()) or self.ann_idx < 0:
            if not silent:
                QMessageBox.information(self, "提示", "请先加载图片")
            return
        path = self.ann_imgs[self.ann_idx]
        lab = os.path.join(self.pm.labels_dir(), os.path.splitext(os.path.basename(path))[0] + ".txt")
        os.makedirs(self.pm.labels_dir(), exist_ok=True)
        n = self.ann_canvas.save_labels(lab)
        self._cur_lab_st = self._lab_stat(path)
        self.refresh_project_header()
        if not silent:
            QMessageBox.information(self, "已保存", "已保存 %d 个标注\n%s" % (n, lab))

    def _undo_push(self):
        if hasattr(self, "ann_canvas"):
            import copy
            try:
                self._ann_undo.append(copy.deepcopy(self.ann_canvas.shapes))
                if len(self._ann_undo) > 200:
                    self._ann_undo = self._ann_undo[-200:]
            except Exception:
                pass

    # ---- 自动标注 / 数据集 ----
    def _pick_model(self, combo):
        p, _ = QFileDialog.getOpenFileName(self, "选择检测权重", "", "模型 (*.pt *.onnx)")
        if p:
            combo.addItem(os.path.basename(p), p)
            combo.setCurrentIndex(combo.count() - 1)

    def _pick_sam(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择 SAM 权重", "", "权重 (*.pt *.pth *.safetensors)")
        if p:
            self.aa_sam.setText(p)

    def _auto_run(self):
        if not self.pm.current:
            QMessageBox.information(self, "提示", "请先点右上「创建数据集」")
            return
        det = self._resolve_model(self.aa_det.currentData() or self.aa_det.currentText())
        mode = "fast" if "fast" in self.aa_mode.currentText() else "seg"
        fmt = "bbox" if "bbox" in self.aa_fmt.currentText() else "poly"
        args = ["--images", self.pm.images_dir(), "--det", det, "--out", self.pm.labels_dir(),
                "--mode", mode, "--format", fmt, "--conf", str(self.aa_conf.value())]
        if self.aa_sam.text().strip() and self.aa_sam.text().strip() != "auto":
            args += ["--sam", self.aa_sam.text().strip()]

        def done():
            self._sync_classes_from_labels()
            if hasattr(self, "ann_canvas"):
                self._ann_load_list()
            self.refresh_project_header()
        self._run_async("annotate_engine.py", args, self.aa_log, on_done=done)

    def _sync_classes_from_labels(self):
        """自动标注完成后，把引擎从检测模型写出的 classes.txt（模型类别名）
        同步为项目类别，使标签 id ↔ classes.txt 行号一一对应、可直接生成数据集。
        无项目或引擎未产出类别文件时静默跳过。"""
        if not self.pm.current:
            return
        p = os.path.join(self.pm.labels_dir(), "classes.txt")
        if not os.path.isfile(p):
            return
        with open(p, encoding="utf-8") as fh:
            names = [ln.strip().lstrip("\ufeff") for ln in fh if ln.strip()]
        if not names:
            return
        self.pm.save_classes(names)
        self.aa_log.append("已自动同步 %d 个类别（来自检测模型）→ %s"
                           % (len(names), self.pm.classes_path()))

    def _default_ds_paths(self):
        if not self.pm.current:
            return
        self.ds_imgdir.setText(self.pm.images_dir())
        self.ds_cls.setText(self.pm.classes_path())
        self.ds_out.setText(self.pm.current)

    def _ensure_classes_file(self):
        """数据集引擎要求 classes.txt 实体存在且有类别；为空则提示先加类别。"""
        cls = self.ds_cls.text() or self.pm.classes_path()
        names = []
        if cls and os.path.isfile(cls):
            names = [ln.strip().lstrip("\ufeff") for ln in open(cls, encoding="utf-8") if ln.strip()]
        if names:
            return True
        names = self.pm.load_classes()
        if not names:
            QMessageBox.warning(self, "提示",
                                "尚未定义任何类别，请先「添加类别」或「自动标注」后再生成数据集。")
            return False
        if self.pm.current:
            os.makedirs(self.pm.current, exist_ok=True)
        self.pm.save_classes(names)
        if not self.ds_cls.text().strip():
            self.ds_cls.setText(self.pm.classes_path())
        return True

    def _ds_run(self):
        # 就地打包当前活动数据集：images/labels/classes 已在该目录，
        # data_factory 在目录内产出 train/val 划分 + data.yaml，形成完整自包含数据集
        if not self.pm.current or not os.path.isdir(self.pm.current):
            QMessageBox.information(self, "提示", "请先点右上「创建数据集」")
            return
        out = self.pm.current
        self.ds_out.setText(out)
        if not self._ensure_classes_file():
            return
        args = ["--images", self.ds_imgdir.text() or self.pm.images_dir(),
                "--classes", self.ds_cls.text() or self.pm.classes_path(),
                "--out", out, "--val", str(self.ds_val.value()),
                "--labels", self.pm.labels_dir()]
        self._run_async("data_factory.py", args, self.aa_log,
                        on_done=lambda: (self.refresh_project_header(),
                                         self._remember_dataset_sig()))

    # ============================================================
    # 页面 3：训练
    # ============================================================
    def _page_train(self):
        page = QWidget()
        hlay = QHBoxLayout(page)
        hlay.setContentsMargins(0, 0, 0, 0)
        hlay.setSpacing(8)

        # ---- 左侧：参数配置（固定宽度，可滚动，QForm 标签右对齐）----
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(8)

        card_tr = _card("模型训练")
        form = QFormLayout()
        card_tr.lay.addLayout(form)
        form.setHorizontalSpacing(8); form.setVerticalSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)

        # 数据集
        self.tr_data = QLineEdit()
        self.tr_data.setMaximumWidth(230)   # 限宽：路径不再拉长，「浏览」始终可见
        r = QHBoxLayout(); r.setSpacing(6)
        bb = _btn("浏览…")
        bb.clicked.connect(lambda: self._pick_file_into(self.tr_data, "数据集 (*.yaml *.yml)"))
        r.addWidget(self.tr_data, 1); r.addWidget(bb)
        r.addStretch(1)
        form.addRow("训练数据:", r)

        # 基础权重
        self.tr_weights = QComboBox()
        self._fill_models(self.tr_weights)
        self.tr_weights.setCurrentText("yolo26n.pt")
        self.tr_weights.setMaximumWidth(230)
        r = QHBoxLayout(); r.setSpacing(6)
        bb = _btn("浏览…")
        bb.clicked.connect(lambda: self._pick_model(self.tr_weights))
        r.addWidget(self.tr_weights, 1); r.addWidget(bb)
        r.addStretch(1)
        form.addRow("基础权重:", r)

        # 超参数：每行一个（QForm 自动对齐，不再横向堆砌）
        p_ep = QSpinBox(); p_ep.setRange(1, 1000); p_ep.setValue(50)
        form.addRow("训练轮数:", p_ep)
        p_batch = QSpinBox(); p_batch.setRange(1, 128); p_batch.setValue(8)
        form.addRow("批量大小:", p_batch)
        p_imgsz = QComboBox(); p_imgsz.addItems(["640", "416", "512", "320", "1280"]); p_imgsz.setCurrentText("640")
        form.addRow("图像尺寸:", p_imgsz)
        p_dev = QComboBox(); p_dev.addItems(["自动检测", "cpu", "cuda:0", "cuda:1"]); p_dev.setCurrentText("自动检测")
        form.addRow("计算设备:", p_dev)
        p_wk = QSpinBox(); p_wk.setRange(0, 64); p_wk.setValue(0)
        p_wk.setToolTip("数据加载线程数；Windows 下 0 最稳，多核 CPU 可调到 4~8 提速")
        form.addRow("线程数:", p_wk)
        p_pat = QSpinBox(); p_pat.setRange(0, 999); p_pat.setValue(30)
        p_pat.setToolTip("早停耐心轮数：验证指标连续 N 轮无提升即提前停止（防过拟合）。0=关闭；建议设为总轮数 10%~30%（如 50 轮设 10~15，默认 30 偏宽）")
        form.addRow("早停耐心:", p_pat)
        self.tr_ep, self.tr_batch = p_ep, p_batch
        self.tr_imgsz, self.tr_dev, self.tr_workers = p_imgsz, p_dev, p_wk
        self.tr_pat = p_pat

        # 验证集比例（训练前按此就地重新划分当前数据集，增量/改比例自动生效）
        p_val = QDoubleSpinBox(); p_val.setRange(0.05, 0.9); p_val.setSingleStep(0.05)
        p_val.setValue(0.2); p_val.setDecimals(2)
        p_val.setToolTip("训练/验证按此比例从当前数据集切分；该值变化会触发 data.yaml 重建")
        form.addRow("验证集比例:", p_val)
        self.tr_val = p_val

        # ---- 数据增强高级参数：默认收起，避免新手误调（勾选复选框才展开并生效）----
        ck_aug = QCheckBox("数据增强（高级）")
        ck_aug.setToolTip("勾选后展开各项增强参数；默认使用 ultralytics 推荐值，通常无需修改")
        form.addRow("", ck_aug)
        self.tr_ck_aug = ck_aug

        aug_container = QWidget()
        augf = QFormLayout(aug_container)
        augf.setContentsMargins(0, 0, 0, 0)
        augf.setHorizontalSpacing(8); augf.setVerticalSpacing(6)
        augf.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.tr_sc = p_scale = QDoubleSpinBox(); p_scale.setRange(0, 2); p_scale.setSingleStep(0.05); p_scale.setValue(0.5); p_scale.setDecimals(3)
        augf.addRow("缩放 scale:", p_scale)
        self.tr_mov = p_trans = QDoubleSpinBox(); p_trans.setRange(0, 1); p_trans.setSingleStep(0.05); p_trans.setValue(0.1); p_trans.setDecimals(3)
        augf.addRow("平移 translate:", p_trans)
        self.tr_deg = p_deg = QDoubleSpinBox(); p_deg.setRange(0, 180); p_deg.setSingleStep(5); p_deg.setValue(0); p_deg.setDecimals(1)
        augf.addRow("旋转 degrees:", p_deg)
        self.tr_fliplr = p_fl = QDoubleSpinBox(); p_fl.setRange(0, 1); p_fl.setSingleStep(0.05); p_fl.setValue(0.5); p_fl.setDecimals(2)
        augf.addRow("水平翻转:", p_fl)
        self.tr_flipud = p_fu = QDoubleSpinBox(); p_fu.setRange(0, 1); p_fu.setSingleStep(0.05); p_fu.setValue(0.0); p_fu.setDecimals(2)
        augf.addRow("垂直翻转:", p_fu)
        self.tr_hsvh = p_h1 = QDoubleSpinBox(); p_h1.setRange(0, 0.5); p_h1.setSingleStep(0.005); p_h1.setValue(0.015); p_h1.setDecimals(3)
        augf.addRow("色相 hsv_h:", p_h1)
        self.tr_hsvs = p_h2 = QDoubleSpinBox(); p_h2.setRange(0, 1); p_h2.setSingleStep(0.05); p_h2.setValue(0.7); p_h2.setDecimals(2)
        augf.addRow("饱和度 hsv_s:", p_h2)
        self.tr_hsvv = p_h3 = QDoubleSpinBox(); p_h3.setRange(0, 1); p_h3.setSingleStep(0.05); p_h3.setValue(0.4); p_h3.setDecimals(2)
        augf.addRow("亮度 hsv_v:", p_h3)
        self.tr_mosaic = p_mo = QDoubleSpinBox(); p_mo.setRange(0, 1); p_mo.setSingleStep(0.05); p_mo.setValue(1.0); p_mo.setDecimals(2)
        augf.addRow("马赛克:", p_mo)
        self.tr_mixup = p_mx = QDoubleSpinBox(); p_mx.setRange(0, 1); p_mx.setSingleStep(0.05); p_mx.setValue(0.0); p_mx.setDecimals(2)
        augf.addRow("MixUp 混合:", p_mx)
        aug_container.setVisible(False)
        form.addRow("", aug_container)
        ck_aug.toggled.connect(lambda on: aug_container.setVisible(on))

        # 训练后导出 + 续训
        self.tr_export = QComboBox()
        self.tr_export.addItems(["不导出", "ncnn", "onnx"]); self.tr_export.setCurrentText("ncnn")
        form.addRow("训练后导出:", self.tr_export)
        self.ck_resume = QCheckBox("续训（自动续上次）")
        form.addRow("", self.ck_resume)

        # 操作按钮
        self.btn_tr_run = _btn("开始训练", primary=True)
        self.btn_tr_run.clicked.connect(self._tr_run)
        self.btn_tr_stop = _btn("停止训练", danger=True)
        self.btn_tr_stop.setEnabled(False)
        self.btn_tr_stop.setToolTip("点击后不会立即打断：将在当前轮次跑完后自动停止并保存模型")
        self.btn_tr_stop.clicked.connect(self._tr_stop)
        brow = QHBoxLayout(); brow.setSpacing(8)
        brow.addWidget(self.btn_tr_run)
        brow.addWidget(self.btn_tr_stop)
        brow.addStretch(1)
        form.addRow(brow)

        tip = QLabel("提示：自动使用当前数据集的 data.yaml；未勾选续训用所选基础权重训练，勾选则自动续上次训练"
                     "（产物在 workspace/models/Train_NNN）。全离线不联网。")
        tip.setWordWrap(True); tip.setObjectName("hint")
        form.addRow(tip)

        ll.addWidget(card_tr)

        # ---- 推送到设备（zip 包 adb push 到手机/模拟器 Download）----
        card_push = _card("推送模型到设备")
        pf = QFormLayout(); card_push.lay.addLayout(pf)
        pf.setHorizontalSpacing(8); pf.setVerticalSpacing(8)
        pf.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.tr_pdev = QComboBox(); self.tr_pdev.setMaximumWidth(230)
        pdev_row = QHBoxLayout(); pdev_row.setSpacing(6)
        self.tr_pre = _btn("刷新"); self.tr_pre.clicked.connect(self._tr_push_refresh)
        self.tr_pre.setProperty("compact", "1")
        pdev_row.addWidget(self.tr_pdev, 1); pdev_row.addWidget(self.tr_pre)
        pf.addRow("目标设备:", pdev_row)
        self.tr_zip = QLineEdit(); self.tr_zip.setMaximumWidth(230)
        self.tr_zip.setPlaceholderText("选择需要推送的 ncnn zip 包")
        zrow = QHBoxLayout(); zrow.setSpacing(6)
        bz = _btn("浏览…"); bz.clicked.connect(lambda: self._pick_file_into(self.tr_zip, "ncnn 模型包 (*.zip)"))
        zrow.addWidget(self.tr_zip, 1); zrow.addWidget(bz)
        pf.addRow("模型 zip:", zrow)
        self.btn_tr_push = _btn("推送到设备", primary=True)
        self.btn_tr_push.clicked.connect(self._tr_push_zip)
        pf.addRow(self.btn_tr_push)
        ll.addWidget(card_push)

        ll.addStretch(1)
        left_sc = _wrap_scroll(left, min_w=320)

        if self.pm.current:
            latest = self._current_data_yaml()
            if latest:
                self.tr_data.setText(latest)

        # ---- 右侧：日志（自适应伸展占满剩余）----
        self.tr_log = QTextEdit()
        self.tr_log.setReadOnly(True)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left_sc)
        split.addWidget(self.tr_log)
        split.setStretchFactor(0, 0)   # 左配置固定宽度
        split.setStretchFactor(1, 1)   # 右日志伸展
        split.setSizes([360, 720])
        hlay.addWidget(split, 1)
        return page

    def _fill_models(self, combo):
        """训练/自动标注下拉：本地模型 + 官方基础权重（未下载标 ⤓，选中时自动下载）。"""
        combo.clear()
        local = base.model_basename()
        for name in sorted(local):
            combo.addItem(name, local[name])
        for name in base.list_base_model_names():
            if name in local:
                continue
            combo.addItem("⤓ %s（官方，缺失自动下载）" % name, "base:" + name)

    def _download_base_model(self, name):
        """后台从镜像站下载官方基础权重，带进度条；成功返回本地路径，失败/取消返回 ''。"""
        name = os.path.basename(name or "")

        class _Dl(QThread):
            prog = Signal(int, int)   # done, total
            fin = Signal(str)         # 本地路径 或 ''（失败/取消）

            def run(self):
                path = base.download_base_model(
                    name,
                    progress_cb=lambda done, total: self.prog.emit(done, total))
                self.fin.emit(path or "")

        dlg = QProgressDialog(
            "正在从镜像站下载 %s（hf-mirror → GitHub 兜底）…" % name,
            "取消", 0, 100, self)
        dlg.setWindowTitle("下载基础权重")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setValue(0)

        worker = _Dl()
        worker.prog.connect(lambda done, total: dlg.setValue(
            int(done * 100 / total) if total else -1))
        worker.fin.connect(dlg.close)
        worker.start()

        result = [None]
        worker.fin.connect(lambda p: result.__setitem__(0, p))
        # 阻塞等待直到下载完成或用户取消
        while result[0] is None and not dlg.wasCanceled():
            QApplication.processEvents()
            worker.wait(50)
        if dlg.wasCanceled():
            worker.requestInterruption()
            worker.wait(2000)
            return ""
        worker.wait()
        path = result[0] or ""
        if path:
            # 下载成功 → 刷新下拉，让该权重进入“本地”分组
            for combo in (getattr(self, "tr_weights", None), getattr(self, "aa_det", None),
                          getattr(self, "in_model", None), getattr(self, "adb_model", None)):
                if combo is not None:
                    self._refresh_all_models()
                    break
        return path

    def _resolve_model(self, w):
        """把下拉选中项解析为本地权重路径；'base:名字' 且本地缺失 → 触发镜像下载。"""
        if w and w.startswith("base:"):
            name = w[5:]
            p = os.path.join(base.MODEL_DIRS[0], name)
            if os.path.isfile(p):
                return p
            return self._download_base_model(name)
        return w or ""

    def _dev_arg(self):
        t = self.tr_dev.currentText()
        return "auto" if t == "自动检测" else t

    def _tr_run(self):
        # 自动采用/就地生成为当前数据集的 data.yaml（用训练页设置的验证集比例）；未就绪则提示
        data = self._ensure_current_data_yaml(silent=True, val=self.tr_val.value())
        if not data:
            QMessageBox.information(
                self, "提示",
                "当前数据集未就绪：请先「创建数据集」→ 采集/导入图片 → 添加类别并标注（或自动标注），再开始训练。")
            return
        self.tr_data.setText(data)
        # 训练产物生成在工作区 models/<Train>_NNN，自动递增
        out = self.pm.next_train_dir()
        stopfile = os.path.join(base.TOOL_DIR, "train_stop.sentinel")
        try:
            if os.path.isfile(stopfile):
                os.remove(stopfile)
        except OSError:
            pass
        self._tr_stopfile = stopfile
        # 数据增强参数（GUI 显式传入 → train_engine 传给 ultralytics）
        aug_args = ["--hsv-h", str(self.tr_hsvh.value()), "--hsv-s", str(self.tr_hsvs.value()),
                    "--hsv-v", str(self.tr_hsvv.value()), "--degrees", str(self.tr_deg.value()),
                    "--translate", str(self.tr_mov.value()), "--scale", str(self.tr_sc.value()),
                    "--fliplr", str(self.tr_fliplr.value()), "--flipud", str(self.tr_flipud.value()),
                    "--mosaic", str(self.tr_mosaic.value()), "--mixup", str(self.tr_mixup.value())]
        args = ["--data", data, "--out", out,
                "--epochs", str(self.tr_ep.value()), "--batch", str(self.tr_batch.value()),
                "--imgsz", self.tr_imgsz.currentText(), "--device", self._dev_arg(),
                "--workers", str(self.tr_workers.value()),
                "--name", "train", "--stopfile", stopfile] + aug_args
        if self.tr_pat.value() > 0:
            args += ["--patience", str(self.tr_pat.value())]
        if self.ck_resume.isChecked():
            # 续训：优先用当前下拉/浏览选中的权重（last.pt/best.pt 或训练工程目录），未选则 auto=找最近 Train_*
            w = self._resolve_model(self.tr_weights.currentData() or self.tr_weights.currentText())
            if w and w.lower().endswith((".pt", ".pth")) and os.path.isfile(w):
                args += ["--resume", w]
            else:
                args += ["--resume", "auto"]
        else:
            w = self._resolve_model(self.tr_weights.currentData() or self.tr_weights.currentText())
            args += ["--weights", w]

        def regen():
            fmt = self.tr_export.currentText()
            self._refresh_all_models()
            if fmt in ("ncnn", "onnx"):
                best = os.path.join(out, "train", "weights", "best.pt")
                if os.path.isfile(best):
                    exp_out = os.path.join(out, fmt)
                    os.makedirs(exp_out, exist_ok=True)
                    xargs = [best, "--out", exp_out, "--target", fmt,
                             "--imgsz", self.tr_imgsz.currentText()]
                    self._append_log(self.tr_log, "▶ 训练完成，按所选格式导出为 %s …" % fmt)
                    self._run_async("convert_engine.py", xargs, self.tr_log,
                                    on_done=self._after_train_finish)
                    return
            self._after_train_finish()

        def on_exit(rc):
            # 训练无论成功/失败/被停止，都复位训练按钮并清理停止信号
            try:
                if os.path.isfile(stopfile):
                    os.remove(stopfile)
            except OSError:
                pass
            self.btn_tr_stop.setEnabled(False)
            self.btn_tr_run.setEnabled(True)

        self.btn_tr_stop.setEnabled(True)
        self.btn_tr_run.setEnabled(False)
        self._run_async("train_engine.py", args, self.tr_log, on_done=regen, on_exit=on_exit)

    def _tr_stop(self):
        """请求优雅停止：仅写停止信号（train_engine 在当前轮结束后保存模型再退出）。"""
        if not getattr(self, "btn_tr_run", None) or self.btn_tr_run.isEnabled():
            return  # 未在训练
        stopfile = getattr(self, "_tr_stopfile", "")
        if not stopfile:
            return
        try:
            with open(stopfile, "w", encoding="utf-8") as fh:
                fh.write("stop")
        except Exception as e:
            QMessageBox.warning(self, "停止失败", "无法写入停止信号：%s" % e)
            return
        self.btn_tr_stop.setEnabled(False)  # 防重复点击
        self._append_log(self.tr_log, "⏹ 已请求停止训练：将在当前轮次跑完后自动停止并保存 best.pt …")

    # ---- 推送 ncnn zip 包到设备（adb push 到 /sdcard/Download）----
    def _tr_push_refresh(self):
        devs = base.list_devices()
        self.tr_pdev.clear()
        if not devs:
            self.tr_pdev.addItem("未检测到设备")
            self._append_log(self.tr_log, "[推送] 未检测到已连接设备：请连接手机/模拟器并开启 USB 调试后刷新。")
            return
        for serial, model in devs:
            self.tr_pdev.addItem("%s (%s)" % (model or "未知设备", serial), serial)
        prev = getattr(self, "_adb_serial", "") or ""
        if prev:
            idx = self.tr_pdev.findData(prev)
            if idx >= 0:
                self.tr_pdev.setCurrentIndex(idx)
        self._append_log(self.tr_log, "[推送] 检测到 %d 台设备" % len(devs))

    def _tr_push_zip(self):
        zpath = (self.tr_zip.text() or "").strip()
        if not zpath or not os.path.isfile(zpath):
            # 自动定位最近训练导出的 *_ncnn.zip，免去手动浏览
            hits = sorted(glob.glob(os.path.join(base.WORKSPACE_MODELS, "**", "*_ncnn.zip"), recursive=True),
                          key=os.path.getmtime)
            if hits:
                zpath = hits[-1]
                self.tr_zip.setText(zpath)
                self._append_log(self.tr_log, "[推送] 自动选用最近导出的模型包：%s" % os.path.basename(zpath))
        if not zpath or not os.path.isfile(zpath):
            QMessageBox.information(self, "提示",
                                    "未找到 ncnn 模型 zip。请先训练并选择「ncnn」导出，再点「浏览…」选择 zip，或直接输入路径。")
            return
        if self.tr_pdev.count() == 0 or self.tr_pdev.currentData() in (None, ""):
            self._tr_push_refresh()
        dev = self.tr_pdev.currentData() or getattr(self, "_adb_serial", "")
        if not dev:
            QMessageBox.information(self, "提示", "请先连接设备并点「刷新」选择目标设备。")
            return
        adb = base.find_adb()
        if not adb:
            QMessageBox.information(self, "提示", "未找到 adb，无法推送。")
            return
        remote = "/sdcard/Download/" + os.path.basename(zpath)
        self._append_log(self.tr_log, "▶ 推送 %s → %s（设备 %s）" % (os.path.basename(zpath), remote, dev))
        self.btn_tr_push.setEnabled(False)
        self.btn_tr_push.setText("推送中…")

        class _Push(QThread):
            fin = Signal(str)  # '' 成功，否则错误信息

            def run(self):
                try:
                    r = subprocess.run([adb, "-s", dev, "push", zpath, remote],
                                       capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", timeout=600)
                    if r.returncode == 0:
                        self.fin.emit("")
                    else:
                        tail = [ln for ln in (r.stderr or r.stdout or "").splitlines() if ln.strip()]
                        self.fin.emit(tail[-1] if tail else "exit %s" % r.returncode)
                except Exception as e:
                    self.fin.emit(str(e))

        def _done(msg):
            self.btn_tr_push.setEnabled(True)
            self.btn_tr_push.setText("推送到设备")
            if not msg:
                self._append_log(self.tr_log, "✔ 已推送 %s（设备可到相册/Download 查看并及时更新模型）" % os.path.basename(zpath))
                QMessageBox.information(self, "推送成功", "模型包已推送到设备：\n%s\n\n路径：%s" % (dev, remote))
            else:
                self._append_log(self.tr_log, "[推送] 失败：%s" % msg)
                QMessageBox.warning(self, "推送失败", "推送失败：%s" % msg)

        self._tr_push = _Push()
        self._tr_push.fin.connect(_done)
        self._tr_push.start()

    def _after_train_finish(self):
        self._refresh_all_models()
        self.refresh_project_header()

    def _load_trained(self, combo):
        """推理/真机页模型下拉：默认加载最新训练的 best.pt，并列出官方基础权重（按需下载）。"""
        p = self.pm.latest_trained_model()
        cur = combo.currentData() or combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        if p:
            key = os.path.relpath(p, self.pm.models_root()).replace("\\", "/")
            combo.addItem(key, p)
            combo.setCurrentIndex(0)
        local = base.model_basename()
        for name in sorted(local):
            if p and name == os.path.basename(p):
                continue
            combo.addItem(name, local[name])
        for name in base.list_base_model_names():
            if name in local:
                continue
            combo.addItem("⤓ %s（官方，缺失自动下载）" % name, "base:" + name)
        combo.blockSignals(False)

    def _refresh_all_models(self):
        # 训练/自动标注下拉保持基础模型
        for combo in (getattr(self, "tr_weights", None), getattr(self, "aa_det", None)):
            if combo is None:
                continue
            cur = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            self._fill_models(combo)
            if cur and combo.findText(cur) >= 0:
                combo.setCurrentText(cur)
            combo.blockSignals(False)
        # 推理页下拉自动加载最新训练模型（不列出预训练）
        for combo in (getattr(self, "in_model", None), getattr(self, "adb_model", None)):
            if combo is not None:
                self._load_trained(combo)

    # ============================================================
    # 页面 4：推理（本地 + 真机 + 导出）
    # ============================================================
    def _page_infer(self):
        page = QWidget()
        hlay = QHBoxLayout(page)
        hlay.setContentsMargins(0, 0, 0, 0)
        hlay.setSpacing(8)

        def _form(card):
            f = QFormLayout()
            card.lay.addLayout(f)
            f.setHorizontalSpacing(8); f.setVerticalSpacing(9)
            f.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            f.setFormAlignment(Qt.AlignmentFlag.AlignTop)
            return f

        # ---- 左侧：配置（三张卡纵向堆叠，固定宽度可滚动）----
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(8)

        # 本地推理
        card_in = _card("本地推理")
        f = _form(card_in)
        self.in_model = QComboBox(); self._load_trained(self.in_model)
        self.in_model.setMaximumWidth(230)
        r = QHBoxLayout(); r.setSpacing(6)
        bb = _btn("浏览…"); bb.clicked.connect(lambda: self._pick_model(self.in_model))
        r.addWidget(self.in_model, 1); r.addWidget(bb)
        r.addStretch(1)
        f.addRow("模型:", r)

        self.in_src = QLineEdit()
        self.in_src.setMaximumWidth(230)
        r = QHBoxLayout(); r.setSpacing(6)
        bb = _btn("浏览…"); bb.clicked.connect(self._pick_in_src)
        r.addWidget(self.in_src, 1); r.addWidget(bb)
        r.addStretch(1)
        f.addRow("源图/目录:", r)

        self.in_conf = QDoubleSpinBox(); self.in_conf.setRange(0.05, 0.95); self.in_conf.setValue(0.25)
        self.in_conf.setPrefix("conf "); self.in_conf.setMinimumWidth(96)
        self.ck_in_open = QCheckBox("完成后打开结果"); self.ck_in_open.setChecked(True)
        row = QHBoxLayout(); row.setSpacing(14)
        row.addWidget(self.in_conf); row.addWidget(self.ck_in_open); row.addStretch(1)
        f.addRow("", row)

        binfer = _btn("开始推理", primary=True); binfer.setMinimumHeight(32)
        binfer.clicked.connect(self._infer_run)
        binfer_row = QHBoxLayout(); binfer_row.addWidget(binfer); binfer_row.addStretch(1)
        card_in.lay.addLayout(binfer_row)   # 占满卡片整行左对齐，不被标签列裁剪
        ll.addWidget(card_in)

        # 真机识别
        card_adb = _card("真机识别 (adb)")
        fa = _form(card_adb)
        self.adb_dev = QComboBox(); self.adb_dev.addItem("请刷新")
        self.adb_dev.setMaximumWidth(230)
        r = QHBoxLayout(); r.setSpacing(6)
        bb = _btn("刷新"); bb.clicked.connect(self._adb_refresh)
        r.addWidget(self.adb_dev, 1); r.addWidget(bb)
        r.addStretch(1)
        fa.addRow("设备:", r)

        self.adb_model = QComboBox(); self._load_trained(self.adb_model)
        self.adb_model.setMaximumWidth(230)
        r = QHBoxLayout(); r.setSpacing(6)
        bb = _btn("浏览…"); bb.clicked.connect(lambda: self._pick_model(self.adb_model))
        r.addWidget(self.adb_model, 1); r.addWidget(bb)
        r.addStretch(1)
        fa.addRow("模型:", r)

        self.adb_conf = QDoubleSpinBox(); self.adb_conf.setRange(0.05, 0.95); self.adb_conf.setValue(0.25)
        self.adb_conf.setPrefix("conf "); self.adb_conf.setMinimumWidth(96)
        self.ck_adb_back = QCheckBox("结果推回手机")
        row = QHBoxLayout(); row.setSpacing(14)
        row.addWidget(self.adb_conf); row.addWidget(self.ck_adb_back); row.addStretch(1)
        fa.addRow("", row)

        self.adb_win_title = QLineEdit(); self.adb_win_title.setReadOnly(True)
        self.adb_win_title.setMaximumWidth(230)
        self.adb_win_title.setPlaceholderText("未选择（叠加目标窗口，投屏在「截图采集」页）")
        r = QHBoxLayout(); r.setSpacing(6)
        self.btn_adb_pick = _btn("选择窗口")
        self.btn_adb_pick.clicked.connect(self._adb_pick_window)
        r.addWidget(self.adb_win_title, 1); r.addWidget(self.btn_adb_pick)
        r.addStretch(1)
        fa.addRow("检测窗口:", r)

        brow = QHBoxLayout(); brow.setSpacing(8)
        b1 = _btn("单次识别", primary=True); b1.clicked.connect(lambda: self._adb_run(1))
        b2 = _btn("实时检测", primary=True); b2.clicked.connect(self._adb_overlay_start)
        b3 = _btn("停止", danger=True); b3.clicked.connect(self._adb_stop)
        brow.addWidget(b1); brow.addWidget(b2); brow.addWidget(b3)
        brow.addStretch(1)
        card_adb.lay.addLayout(brow)   # 占满卡片整行左对齐，不被标签列裁剪
        ll.addWidget(card_adb)

        # 模型导出
        card_ex = _card("模型导出")
        exl = QHBoxLayout(); exl.setSpacing(6)
        card_ex.lay.addLayout(exl)
        self.ex_src = QLineEdit()
        self.ex_src.setMaximumWidth(230)
        r = QHBoxLayout(); r.setSpacing(6)
        bb = _btn("浏览…"); bb.clicked.connect(lambda: self._pick_file_into(self.ex_src, "模型 (*.pt *.onnx)"))
        r.addWidget(self.ex_src, 1); r.addWidget(bb)
        exl.addWidget(QLabel("源模型:")); exl.addLayout(r, 3)
        self.ex_target = QComboBox(); self.ex_target.addItems(["ncnn", "onnx"])
        exl.addSpacing(6); exl.addWidget(QLabel("目标:")); exl.addWidget(self.ex_target)
        self.ex_shape = QLineEdit("640"); self.ex_shape.setMaximumWidth(56)
        exl.addSpacing(6); exl.addWidget(QLabel("imgsz:")); exl.addWidget(self.ex_shape)
        self.ck_fp16 = QCheckBox("fp16(半精度)"); self.ck_fp16.setToolTip("勾选后 ncnn 权重体积减半 / onnx 导出 FP16（仅 .pt 源有效）")
        exl.addSpacing(6); exl.addWidget(self.ck_fp16)
        self.ck_open = QCheckBox("完成后打开"); self.ck_open.setChecked(True)
        exl.addSpacing(6); exl.addWidget(self.ck_open)
        bex = _btn("开始导出", primary=True); bex.clicked.connect(self._ex_run)
        exl.addSpacing(6); exl.addWidget(bex)
        ll.addWidget(card_ex)

        ll.addStretch(1)
        left_sc = _wrap_scroll(left, min_w=340)

        # ---- 右侧：日志（自适应伸展占满剩余）----
        self.in_log = QTextEdit()
        self.in_log.setReadOnly(True)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left_sc)
        split.addWidget(self.in_log)
        split.setStretchFactor(0, 0)   # 左配置固定宽度
        split.setStretchFactor(1, 1)   # 右日志伸展
        split.setSizes([380, 700])
        hlay.addWidget(split, 1)
        return page

    def _pick_in_src(self):
        self.in_src.clear()
        path = QFileDialog.getExistingDirectory(self, "选择图片目录（或选文件）")
        if path:
            self.in_src.setText(path)
            return
        p, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片 (*.jpg *.jpeg *.png *.bmp *.webp)")
        if p:
            self.in_src.setText(p)

    def _infer_run(self):
        w = self._resolve_model(self.in_model.currentData() or self.in_model.currentText())
        src = _to_img(self.in_src.text())
        if not src or not os.path.exists(src):
            QMessageBox.information(self, "提示", "请选择源图片/目录")
            return
        base_n = os.path.splitext(os.path.basename(src.rstrip("/\\_")))[0] if not os.path.isdir(src) else "batch"
        out = os.path.join(os.path.dirname(src), base_n + "_infer")
        args = ["--src", src, "--weights", w, "--out", out, "--conf", str(self.in_conf.value())]

        def done():
            if self.ck_in_open.isChecked() and os.path.isdir(out):
                os.startfile(out)
        self._run_async("infer_engine.py", args, self.in_log, on_done=done)

    # ---- 真机识别 ----
    def _adb_refresh(self):
        devs = base.list_devices()
        self.adb_dev.clear()
        self.adb_worker = None
        if not devs:
            self.adb_dev.addItem("未检测到设备")
            self._append_log(self.in_log,
                             "[真机] 未检测到已连接设备：请连接手机/模拟器、开启 USB 调试，然后重试。")
            return
        for serial, model in devs:
            self.adb_dev.addItem("%s (%s)" % (model or "未知设备", serial), serial)
        prev = getattr(self, "_adb_serial", "") or ""
        if prev:
            idx = self.adb_dev.findData(prev)
            if idx >= 0:
                self.adb_dev.setCurrentIndex(idx)
                self._append_log(self.in_log, "[真机] 已自动选用默认设备：%s" % prev)
        self._append_log(self.in_log, "[真机] 检测到 %d 台设备" % len(devs))

    def _adb_outdir(self):
        import time
        base_dir = self.pm.runs_dir() if self.pm.current else os.path.join(TOOL_DIR, "runs")
        os.makedirs(base_dir, exist_ok=True)
        return os.path.join(base_dir, "adb_" + time.strftime("%Y%m%d_%H%M%S"))

    def _adb_run(self, loop=1):
        """单次识别：对选定的检测窗口截图一次→本机推断→将框绘到图上保存（属于窗口截图链路，不直连手机截图）。随机也走该窗口，故退出 adb exec screencap。"""
        hwnd = getattr(self, "_adb_win_hwnd", 0)
        if not hwnd:
            QMessageBox.information(self, "提示",
                                    "请先点「选择窗口」选定投屏/模拟器窗口（单次识别基于该窗口截图）。")
            return
        w = self._resolve_model(self.adb_model.currentData() or self.adb_model.currentText())
        if not w or not os.path.isfile(w):
            QMessageBox.information(self, "提示", "请先选择一个有效的模型。")
            return
        ctl = getattr(self, "_overlay_ctl", None)
        if ctl and getattr(ctl, "_worker", None) and ctl._worker.isRunning():
            self._append_log(self.in_log, "[单次] 已有检测在运行，请先点「停止」。")
            return
        out = self._adb_outdir()
        os.makedirs(out, exist_ok=True)
        shot = os.path.join(out, "infer_shot.png")
        ctl = window_overlay.OverlayController(
            base.ENV_PYTHON, base.script("overlay_engine.py"),
            w, self.adb_conf.value(), 640)
        ctl.log.connect(self._overlay_log)
        ctl.stateChanged.connect(self._overlay_state)
        self._overlay_ctl = ctl

        def done(_reason):
            self._append_log(self.in_log, "[单次] 识别完成。")
            if os.path.isfile(shot):
                self._append_log(self.in_log, "[单次] 标注图已保存：%s" % shot)
                if getattr(self, "ck_adb_back", None) and self.ck_adb_back.isChecked():
                    self._push_back(shot)
                elif getattr(self, "ck_in_open", None) and self.ck_in_open.isChecked():
                    os.startfile(out)
        ctl.start_single(hwnd, shot, on_done=done)
        self._append_log(self.in_log,
                         "[单次] 正在启动：窗口截图→本机推断→保存标注图（不截图到手机）。")

    def _push_back(self, path):
        dev = self.adb_dev.currentData() or ""
        if not dev or not os.path.isfile(path):
            return
        try:
            dstdir = "/sdcard/Pictures/yolo_infer"
            adb = base.find_adb()
            subprocess.run([adb, "-s", dev, "shell", "mkdir", "-p", dstdir],
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            r = subprocess.run([adb, "-s", dev, "push", path, dstdir + "/"],
                               capture_output=True, text=True, timeout=30,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._append_log(self.in_log, "[单次] 已推回手机：%s" % dstdir)
        except Exception as e:
            self._append_log(self.in_log, "[单次] 推回手机失败：%s" % e)

    def _adb_cast(self):
        """内置 scrcpy 打开设备镜像窗口（电脑直接绘制的前提：有窗口可跟随）。"""
        dev = self.adb_dev.currentData() or ""
        if not dev:
            QMessageBox.information(self, "提示", "请先选择一台设备。")
            return
        exe = os.path.join(SCRCPY_DIR, "scrcpy.exe")
        if not os.path.isfile(exe):
            QMessageBox.warning(
                self, "提示",
                "未找到内置 scrcpy（应已随包分发 V4.1，可能被删除/损坏）。\n"
                "请到 https://github.com/Genymobile/scrcpy/releases\n"
                "重新下载 V4.1，将 scrcpy.exe 放入：%s" % SCRCPY_DIR)
            return
        p = window_overlay.launch_scrcpy(SCRCPY_DIR, dev)
        if p is None:
            QMessageBox.warning(self, "提示", "投屏窗口启动失败，请确认已连接设备。")
            return
        self._append_log(self.in_log, "[投屏] 已启动 scrcpy 镜像窗口，请稍候选择该窗口作为「检测窗口」。")

    def _adb_pick_window(self):
        dlg = window_overlay.WindowPicker(self)
        if dlg.exec():
            if window_overlay.owns_window(dlg.hwnd):
                QMessageBox.warning(self, "提示",
                                    "不能采集本工具自身的窗口（Qt6 GPU 渲染，采集会闪退）。\n"
                                    "请选择其它窗口，例如投屏/scrcpy 镜像窗口、模拟器或记事本。")
                return
            self._adb_win_hwnd = dlg.hwnd
            self.adb_win_title.setText("已选：%s" % dlg.title)
            self._append_log(self.in_log, "[窗口] 已选定「%s」作为实时检测叠加目标。" % dlg.title)

    def _adb_overlay_start(self):
        """实时检测（电脑端直接绘制）：截选定的窗口→本机推断→透明悬浮窗叠加画框，不经过设备。"""
        hwnd = getattr(self, "_adb_win_hwnd", 0)
        if not hwnd:
            QMessageBox.information(self, "提示",
                                    "请先点「选择窗口」选定投屏/模拟器窗口（实时检测在其上由电脑直接绘制检测框）。")
            return
        w = self._resolve_model(self.adb_model.currentData() or self.adb_model.currentText())
        if not w or not os.path.isfile(w):
            QMessageBox.information(self, "提示", "请先选择一个有效的模型。")
            return
        ctl = getattr(self, "_overlay_ctl", None)
        if ctl and getattr(ctl, "_worker", None) and ctl._worker.isRunning():
            self._append_log(self.in_log, "[实时] 已在运行，请先点「停止」。")
            return
        ctl = window_overlay.OverlayController(
            base.ENV_PYTHON, base.script("overlay_engine.py"),
            w, self.adb_conf.value(), 640)
        ctl.log.connect(self._overlay_log)
        ctl.stateChanged.connect(self._overlay_state)
        self._overlay_ctl = ctl
        ctl.start(hwnd)
        self._append_log(self.in_log,
                         "[实时] 正在启动：截取选定窗口→本机推断→电脑透明悬浮窗直接叠加画框（不截图到电脑、不经过设备）。")

    def _overlay_log(self, msg):
        self._append_log(self.in_log, "[实时] %s" % msg)

    def _overlay_state(self, running):
        if not running:
            self._append_log(self.in_log, "[实时] 检测已停止，悬浮窗已收起。")

    def _adb_stop(self):
        ctl = getattr(self, "_overlay_ctl", None)
        if ctl:
            ctl.stop()
            self._overlay_ctl = None
            self._append_log(self.in_log, "⏹ 已停止实时检测（电脑悬浮窗）。")
        w = getattr(self, "adb_worker", None)
        if w and w.isRunning():
            w.terminate()
            self._append_log(self.in_log, "⏹ 已请求停止单次真机识别")
        if not ctl and not (w and w.isRunning()):
            self._append_log(self.in_log, "当前没有在运行的真机识别")

    # ---- 模型导出 ----
    def _ex_out_dir(self):
        if self.pm.current:
            return os.path.join(self.pm.runs_dir(), "export")
        return os.path.join(TOOL_DIR, "export")

    def _ex_run(self):
        src = _to_img(self.ex_src.text())
        if not os.path.isfile(src):
            QMessageBox.information(self, "提示", "请选择有效的源模型 (.pt/.onnx)")
            return
        out = self._ex_out_dir()
        os.makedirs(out, exist_ok=True)
        target = self.ex_target.currentText()
        args = [src, "--out", out, "--target", target]
        if self.ck_fp16.isChecked():
            args += ["--fp16"]
        if target == "ncnn" or target == "onnx":
            args += ["--imgsz", self.ex_shape.text()]
        elif src.lower().endswith(".onnx"):
            args += ["--shape", self.ex_shape.text()]

        def after_export():
            if self.ck_open.isChecked() and os.path.isdir(out):
                os.startfile(out)
        self._run_async("convert_engine.py", args, self.in_log, on_done=after_export)


def main():
    import ctypes
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("zwdll.yolo.tool")
    except Exception:
        pass
    try:
        from PySide6.QtGui import QGuiApplication
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    except Exception:
        pass
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    # 关闭窗口只藏托盘，进程常驻（避免误关中断训练）；退出走托盘菜单显式调用
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()