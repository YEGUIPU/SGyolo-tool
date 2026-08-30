# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""PC 端实时浮窗检测：Win32 枚举/截图指定窗口，用透明悬浮窗直接在其上绘制检测框。
不经过设备端悬浮窗，框由本机叠加。

  - list_windows()        枚举可见顶层窗口 -> [(hwnd, 标题)]
  - capture_window(hwnd)  PrintWindow 抓取窗口(被遮挡也生效) -> (QImage, 屏幕rect(x,y,w,h))
  - OverlayWidget         透明无边框置顶悬浮窗，paintEvent 直接画框
  - OverlayController     QObject：常驻推理引擎 + QThread 截图循环 + 悬浮窗绘制
"""
import ctypes
import json
import os
import subprocess
import tempfile
import threading
import time
from ctypes import wintypes, windll

from PySide6.QtCore import QObject, QThread, Qt, Signal, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QImage
from PySide6.QtWidgets import (QDialog, QLabel, QListWidget, QListWidgetItem,
                             QPushButton, QVBoxLayout, QWidget)

# ---------------- Win32 ----------------
user32 = windll.user32
gdi32 = windll.gdi32
WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

# ----- 64 位句柄防截断 -----
# windll 默认把返回值当 32 位 c_int：HDC/HBITMAP/HGDIOBJ 都是 64 位指针，
# 不设 restype 会被截断成无效句柄，传给 GDI 直接触发原生崩溃（闪退且 crash.log 无记录）。
# 这里把截屏用到的调用全部显式声明参数与返回类型。
HGDIOBJ = ctypes.c_void_p
user32.GetWindowDC.restype = wintypes.HDC
user32.GetWindowDC.argtypes = [wintypes.HWND]
user32.ReleaseDC.restype = ctypes.c_int
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.PrintWindow.restype = wintypes.BOOL
user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.c_uint]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
gdi32.SelectObject.restype = HGDIOBJ
gdi32.SelectObject.argtypes = [wintypes.HDC, HGDIOBJ]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.DeleteObject.argtypes = [HGDIOBJ]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.GetDIBits.restype = ctypes.c_int
gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP,
                            ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
                            ctypes.c_void_p, ctypes.c_uint]
# 屏幕 DC 抓取（PrintWindow 对 GPU 硬渲染窗口可能返回全黑，回退从整屏 BitBlt）
user32.GetDC.restype = wintypes.HDC
user32.GetDC.argtypes = [wintypes.HWND]
gdi32.BitBlt.restype = wintypes.BOOL
gdi32.BitBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD]
# 进程归属判定（用于跳过"本工具自身窗口"的采集）
# 注意：GetWindowThreadProcessId 需两个参数(HWND, 输出PID指针)，返回线程ID而非PID；
# 单参数/拿返回值当PID 都会写栈上垃圾地址引发原生崩溃。
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
kernel32 = windll.kernel32
kernel32.GetCurrentProcessId.restype = wintypes.DWORD


def owns_window(hwnd):
    """该 hwnd 是否属于当前进程（本工具自身或其子窗口）。"""
    try:
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        return pid.value == kernel32.GetCurrentProcessId()
    except Exception:
        return False


class RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long), ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


_windows = []


def _win_cb(hwnd, lparam):
    global _windows
    if not user32.IsWindowVisible(hwnd):
        return True
    r = RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    if r.right <= r.left or r.bottom <= r.top:
        return True
    n = user32.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return True
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    title = buf.value
    if title and not title.startswith("Default IME"):
        _windows.append((int(hwnd), title))
    return True


_WNPROC = WNDENUMPROC(_win_cb)


def list_windows():
    """返回 [(hwnd:int, title:str)]。"""
    global _windows
    _windows = []
    user32.EnumWindows(_WNPROC, 0)
    return list(_windows)


def window_rect(hwnd):
    r = RECT()
    user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(r))
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def _read_dib(hdc, hbmp, w, h):
    """把 GDI 位图读成 32bpp QImage。返回 (原始buf, QImage)；失败返回 None。"""
    bmi = BITMAPINFOHEADER()
    bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.biWidth = w
    bmi.biHeight = -h
    bmi.biPlanes = 1
    bmi.biBitCount = 32
    bmi.biCompression = 0
    stride = w * 4
    if stride * h <= 0:
        return None
    buf = ctypes.create_string_buffer(stride * h)
    if not gdi32.GetDIBits(hdc, hbmp, 0, h, buf, ctypes.byref(bmi), 0):
        return None
    # DIB 32bpp 字节序 [B][G][R][A]，与 Qt Format_RGB32(0xffRRGGBB, 忽略A)一一相符。
    qimg = QImage(memoryview(buf), w, h, stride, QImage.Format.Format_RGB32).copy()
    return buf, qimg


def _is_black(buf):
    """PrintWindow 对 GPU 硬渲染窗口可能返回全 0 黑图；采样判定需回退到屏幕 BitBlt。"""
    n = len(buf)
    if n == 0:
        return True
    step = max(1, n // 1024)
    for i in range(0, n, step):
        if buf[i] != 0:
            return False
    return True


def _capture_bitblt(x, y, w, h):
    """从整屏 DC 按窗口屏幕矩形 BitBlt(SRCCOPY)。PrintWindow 黑图时的兜底（需窗口可见）。"""
    sdc = user32.GetDC(None)
    if not sdc:
        return None
    hmemDC = gdi32.CreateCompatibleDC(sdc)
    hbmp = gdi32.CreateCompatibleBitmap(sdc, w, h)
    old = None
    try:
        if not hmemDC or not hbmp:
            return None
        old = gdi32.SelectObject(hmemDC, hbmp)
        if not gdi32.BitBlt(hmemDC, 0, 0, w, h, sdc, x, y, 0x00CC0020):  # SRCCOPY
            return None
        gdi32.GdiFlush()
        res = _read_dib(hmemDC, hbmp, w, h)
        return res[1] if res else None
    finally:
        if old:
            gdi32.SelectObject(hmemDC, old)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if hmemDC:
            gdi32.DeleteDC(hmemDC)
        user32.ReleaseDC(None, sdc)


def capture_window(hwnd):
    """抓取指定窗口。PrintWindow 优先（被遮挡也生效）；对 GPU 硬渲染窗口返回全黑时
    回退到从整屏 BitBlt（此时要求窗口在屏幕上可见）。返回 (QImage, (x,y,w,h) 屏幕坐标)。"""
    # 本工具自身窗口由 Qt6 GPU(RHI/D3D11) 合成渲染，PrintWindow 会与原 D3D 设备冲突
    # 导致原生崩溃（闪退）。防御性直接跳过，返回失败即可。
    if owns_window(hwnd):
        return None, None
    x, y, w, h = window_rect(hwnd)
    if w <= 0 or h <= 0 or w > 8192 or h > 8192:
        return None, None
    hw = wintypes.HWND(hwnd)
    hwndDC = user32.GetWindowDC(hw)
    if not hwndDC:
        return None, None
    hmemDC = gdi32.CreateCompatibleDC(hwndDC)
    hbmp = gdi32.CreateCompatibleBitmap(hwndDC, w, h)
    if not hmemDC or not hbmp:
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if hmemDC:
            gdi32.DeleteDC(hmemDC)
        user32.ReleaseDC(hw, hwndDC)
        return None, None
    old = gdi32.SelectObject(hmemDC, hbmp)
    qimg = None
    try:
        if not user32.PrintWindow(hw, hmemDC, 2):
            user32.PrintWindow(hw, hmemDC, 0)
        gdi32.GdiFlush()
        res = _read_dib(hmemDC, hbmp, w, h)
        if res:
            buf, qimg = res
            if _is_black(buf):
                qimg = None  # 全黑 → 走屏幕 BitBlt 兜底
    finally:
        gdi32.SelectObject(hmemDC, old)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hmemDC)
        user32.ReleaseDC(hw, hwndDC)
    if qimg is None:
        qimg = _capture_bitblt(x, y, w, h)
    if qimg is None:
        return None, None
    return qimg, (x, y, w, h)


# ---------------- 悬浮窗 ----------------
_CLS_COLORS = ["#ff3b6b", "#3bd1ff", "#ffe63d", "#3dff8a", "#ff8a3d", "#c33dff",
               "#3dfff0", "#ff3dff", "#d2f53d", "#7ff5ff", "#ffc0cb", "#00d0a0"]


class OverlayWidget(QWidget):
    def __init__(self):
        super().__init__(None)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool
                            | Qt.WindowType.BypassWindowManagerHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._boxes = []
        self._names = {}

    def set_names(self, names):
        self._names = names or {}

    def set_boxes(self, boxes):
        self._boxes = boxes or []
        self.update()

    def paintEvent(self, e):
        if not self._boxes:
            return
        p = QPainter(self)
        for b in self._boxes:
            cls, conf, x1, y1, x2, y2 = int(b[0]), b[1], b[2], b[3], b[4], b[5]
            color = QColor(_CLS_COLORS[cls % len(_CLS_COLORS)])
            p.setPen(QPen(color, 3))
            p.drawRect(QRectF(x1, y1, max(x2 - x1, 2), max(y2 - y1, 2)))
            label = "%s %.2f" % (self._names.get(cls, "cls%d" % cls), conf)
            tw = p.fontMetrics().horizontalAdvance(label) + 8
            th = p.fontMetrics().height()
            ly = max(y1 - th - 6, 0)
            p.setPen(QPen(color, 1))
            p.fillRect(int(x1), int(ly), int(tw), int(th), color)
            p.setPen(QPen(QColor("#101820"), 1))
            p.drawText(int(x1 + 4), int(ly + p.fontMetrics().ascent()), label)


def _draw_boxes(qimg, boxes, names):
    """把检测框直接绘到原始 QImage 上（供单次识别保存标注图）。非 GUI 线程安全。"""
    if not boxes:
        return
    p = QPainter(qimg)
    for b in boxes:
        cls, conf, x1, y1, x2, y2 = int(b[0]), b[1], b[2], b[3], b[4], b[5]
        color = QColor(_CLS_COLORS[cls % len(_CLS_COLORS)])
        p.setPen(QPen(color, 3))
        p.drawRect(QRectF(x1, y1, max(x2 - x1, 2), max(y2 - y1, 2)))
        label = "%s %.2f" % (names.get(cls, "cls%d" % cls), conf)
        tw = p.fontMetrics().horizontalAdvance(label) + 8
        th = p.fontMetrics().height()
        ly = max(y1 - th - 6, 0)
        p.setPen(QPen(color, 1))
        p.fillRect(int(x1), int(ly), int(tw), int(th), color)
        p.setPen(QPen(QColor("#101820"), 1))
        p.drawText(int(x1 + 4), int(ly + p.fontMetrics().ascent()), label)
    p.end()


# ---------------- 常驻推理引擎 ----------------
class EngineProc:
    """常驻 overlay_engine 子进程：stdin 喂图路径，stdout 收 JSON 行。
    必须用 python.exe（pythonw.exe 会把 stdout 置 None 导致写结果失败），用
    CREATE_NO_WINDOW 避免弹出黑框；PYTHONUNBUFFERED 保证立即输出。"""
    def __init__(self, env_py, engine_path, weights, conf, imgsz):
        st = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            [env_py, "-u", engine_path,
             "--weights", weights, "--conf", str(conf), "--imgsz", str(imgsz)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, encoding="utf-8", errors="replace", creationflags=st)
        self._lock = threading.Lock()
        time.sleep(2.0)  # 给模型加载留时间

    def predict(self, img_path, max_frames=3, timeout=25):
        """喂一帧，最多收 max_frames 行：跳过空行/非 JSON 噪声，返回 JSON dict。"""
        with self._lock:
            try:
                self.proc.stdin.write(img_path + "\n")
                self.proc.stdin.flush()
            except Exception as e:
                return {"ok": False, "err": "pipe closed(%s)" % e}
            deadline = time.time() + timeout
            for _ in range(max_frames):
                line = ""
                while time.time() < deadline:
                    line = self.proc.stdout.readline()
                    if line:
                        break
                    if self.proc.poll() is not None:
                        return {"ok": False, "err": "engine exited"}
                    time.sleep(0.02)
                s = line.strip()
                if not s:
                    continue
                try:
                    return json.loads(s)
                except Exception:
                    continue  # 噪声行（理论上已不会出现），跳过
            return {"ok": False, "err": "no response"}

    def stop(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


# ---------------- 控制器 ----------------
class _OverlayWorker(QThread):
    boxesReady = Signal(object, object)   # (rows, geom)
    log = Signal(str)
    runEnded = Signal(str)                # 结束原因：user/window/error

    def __init__(self, hwnd, eng, interval, single=False, save_path=None, names=None):
        super().__init__()
        self.hwnd = hwnd
        self.eng = eng
        self.interval = interval
        self.single = single
        self.save_path = save_path
        self._names = names or {}
        self._stop = threading.Event()

    def requestStop(self):
        self._stop.set()

    def run(self):
        tmp = os.path.join(tempfile.gettempdir(), "ovl_frame.png")
        while not self._stop.is_set():
            try:
                qimg, geom = capture_window(self.hwnd)
                if qimg is None:
                    self.log.emit("窗口已不可捕获，检测已停止。")
                    self.runEnded.emit("window")
                    return
            except Exception as e:
                self.log.emit("截图失败：%s" % e)
                self.runEnded.emit("error")
                return
            if not qimg.save(tmp):
                time.sleep(self.interval)
                continue
            try:
                res = self.eng.predict(tmp)
            except Exception as e:
                self.log.emit("推理异常：%s" % e)
                time.sleep(self.interval)
                continue
            if not res.get("ok"):
                self.log.emit("推理：%s" % res.get("err"))
                time.sleep(self.interval)
                continue
            self.boxesReady.emit(res.get("boxes", []), geom)
            if self.single:
                _draw_boxes(qimg, res.get("boxes", []), self._names)
                if self.save_path:
                    qimg.save(self.save_path, "PNG")
                self.runEnded.emit("single")
                return
            time.sleep(self.interval)
        self.runEnded.emit("user")


class OverlayController(QObject):
    """组合：引擎 + 截图线程 + 悬浮窗。start(hwnd) 后自动跟随窗口叠加画框。"""
    log = Signal(str)
    stateChanged = Signal(bool)   # True 运行中 / False 已停止

    def __init__(self, env_py, engine_path, weights, conf, imgsz):
        super().__init__()
        self._args = (env_py, engine_path, weights, conf, imgsz)
        self.overlay = OverlayWidget()
        self.overlay.set_names(_load_names(weights))
        self._worker = None
        self._eng = None
        self._done_cb = None

    def start(self, hwnd, interval=0.12):
        if self._worker and self._worker.isRunning():
            return
        env_py, engine_path, weights, conf, imgsz = self._args
        try:
            self._eng = EngineProc(env_py, engine_path, weights, conf, imgsz)
        except Exception as e:
            self.log.emit("推理引擎启动失败：%s" % e)
            return
        self._worker = _OverlayWorker(hwnd, self._eng, interval,
                                      names=self.overlay._names)
        self._worker.boxesReady.connect(self._on_boxes)
        self._worker.log.connect(self.log)
        self._worker.runEnded.connect(self._on_ended)
        self._worker.start()
        self.stateChanged.emit(True)

    def start_single(self, hwnd, save_path, interval=0.12, on_done=None):
        """单次识别：窗口截图一次→推理→把框绘到图上保存，随即结束。"""
        if self._worker and self._worker.isRunning():
            return
        env_py, engine_path, weights, conf, imgsz = self._args
        try:
            self._eng = EngineProc(env_py, engine_path, weights, conf, imgsz)
        except Exception as e:
            self.log.emit("推理引擎启动失败：%s" % e)
            return
        self._done_cb = on_done
        self._worker = _OverlayWorker(hwnd, self._eng, interval,
                                      single=True, save_path=save_path,
                                      names=self.overlay._names)
        self._worker.boxesReady.connect(self._on_boxes)
        self._worker.log.connect(self.log)
        self._worker.runEnded.connect(self._on_ended)
        self._worker.start()
        self.stateChanged.emit(True)

    def _on_boxes(self, rows, geom):
        if geom:
            self.overlay.setGeometry(geom[0], geom[1], geom[2], geom[3])
            self.overlay.show()
            self.overlay.raise_()
        self.overlay.set_boxes(rows)

    def _on_ended(self, reason):
        self.overlay.hide()
        if self._eng:
            try:
                self._eng.stop()
            except Exception:
                pass
            self._eng = None
        self.stateChanged.emit(False)
        cb, self._done_cb = self._done_cb, None
        if cb:
            try:
                cb(reason)
            except Exception:
                pass

    def stop(self):
        """结束：先请求线程停止并等待其真正结束，再清理，避免 QThread 运行中被销毁导致进程崩溃。"""
        w = self._worker
        if w is not None:
            if w.isRunning():
                w.requestStop()
                w.wait(4000)
            self._worker = None
        self._eng_fini()

    def _eng_fini(self):
        if self._eng:
            try:
                self._eng.stop()
            except Exception:
                pass
            self._eng = None
        self.overlay.hide()
        self.stateChanged.emit(False)


def _load_names(weights):
    d = os.path.dirname(os.path.abspath(weights))
    p = os.path.join(d, "data.yaml")
    if os.path.isfile(p):
        try:
            import yaml
            nc = yaml.safe_load(open(p, encoding="utf-8")).get("names", [])
            if isinstance(nc, dict):
                return {int(k): v for k, v in nc.items()}
            if isinstance(nc, list):
                return {i: v for i, v in enumerate(nc)}
        except Exception:
            pass
    return {}


# ---------------- 窗口选择 ----------------
class WindowPicker(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择要叠加检测框的窗口")
        self.resize(460, 480)
        la = QVBoxLayout(self)
        la.addWidget(QLabel("双击某一窗口，或选中后点下方按钮（例如 scrcpy 投屏窗口 / 模拟器窗口）"))
        self.lst = QListWidget(self)
        self.lst.itemDoubleClicked.connect(self.ok)
        la.addWidget(self.lst, 1)
        self.re = QPushButton("刷新窗口列表", self)
        self.re.clicked.connect(self.refresh)
        b = QPushButton("确定对该窗口实时检测", self)
        b.setObjectName("primary")
        b.clicked.connect(self.ok)
        la.addWidget(self.re)
        la.addWidget(b)
        self.hwnd = 0
        self.title = ""
        self.refresh()

    def refresh(self):
        self.lst.clear()
        for hwnd, title in list_windows():
            it = QListWidgetItem(title)
            it.setData(Qt.ItemDataRole.UserRole, hwnd)
            self.lst.addItem(it)

    def ok(self):
        item = self.lst.currentItem()
        if item is None:
            return
        self.hwnd = item.data(Qt.ItemDataRole.UserRole)
        self.title = item.text()
        self.accept()


def launch_scrcpy(scrcpy_dir, device, extra=()):
    """启动 scrcpy 镜像设备窗口。返回 Popen 或 None。
    默认 --no-audio：我们只需画面供叠框，关闭音频可避免设备缺 opus/aac 编码器导致的崩溃。"""
    exe = os.path.join(scrcpy_dir, "scrcpy.exe")
    if not os.path.isfile(exe):
        return None
    args = [exe, "-s", device, "--no-audio", "--stay-awake"]
    args += list(extra)
    try:
        return subprocess.Popen(args, cwd=scrcpy_dir,
                                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | 0)
    except Exception:
        return None