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

from PySide6.QtCore import QObject, QThread, Qt, Signal, QRectF, QTimer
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
# Z 序跟随：把悬浮窗挂到目标窗口正上方（不穿透其他窗口，也主动避开自身窗口）
user32.SetWindowPos.restype = wintypes.BOOL
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_uint]
user32.GetWindowLongW.restype = ctypes.c_long
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetWindowLongW.restype = ctypes.c_long
user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetForegroundWindow.argtypes = []
user32.GetWindow.restype = wintypes.HWND
user32.GetWindow.argtypes = [wintypes.HWND, ctypes.c_uint]
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
SWP_NOACTIVATE = 0x0010
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
HWND_TOP = 0     # Z 序：非置顶窗口顶部（前台目标时把浮窗抬上来）
HWND_BOTTOM = 1  # Z 序：所有窗口之下（切走时沉到底被盖，不穿透）
GW_HWNDPREV = 3  # GetWindow：取当前 Z 序中紧邻其上方的窗口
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


# 客户区几何原型必须晚于 RECT 定义（ctypes.POINTER(RECT) 需要 RECT 已存在）
user32.GetClientRect.restype = wintypes.BOOL
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
user32.ClientToScreen.restype = wintypes.BOOL
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]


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


def client_geom(hwnd):
    """目标窗口客户区在屏幕上的几何 (x, y, w, h)。不合法返回 None。

    只贴合窗口的"画面内容"矩形（不含标题栏/边框），让悬浮窗画框只在游戏画面内。"""
    hw = wintypes.HWND(hwnd)
    r = RECT()
    if not user32.GetClientRect(hw, ctypes.byref(r)):
        return None
    w, h = r.right - r.left, r.bottom - r.top
    if w <= 0 or h <= 0:
        return None
    pt = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hw, ctypes.byref(pt)):
        return None
    return pt.x, pt.y, w, h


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


def _capture_client(hw, w, h):
    """客户区 DC 抓取：GetDC(hwnd) 返回客户区 DC，BitBlt 直接得到画面内容。
    快速、天然只含"画面区域"（不含标题栏/边框），是理想的窗口画面采集方式。
    若窗口被遮挡只取可见内容；GPU 渲染的 DWM 窗口也不会像 PrintWindow 那样返回黑图。"""
    cdc = user32.GetDC(hw)
    if not cdc:
        return None
    hmemDC = gdi32.CreateCompatibleDC(cdc)
    hbmp = gdi32.CreateCompatibleBitmap(cdc, w, h)
    old = None
    try:
        if not hmemDC or not hbmp:
            return None
        old = gdi32.SelectObject(hmemDC, hbmp)
        if not gdi32.BitBlt(hmemDC, 0, 0, w, h, cdc, 0, 0, 0x00CC0020):  # SRCCOPY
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
        user32.ReleaseDC(hw, cdc)


def capture_window(hwnd):
    """抓取指定窗口的客户区画面。返回 (QImage, (x,y,w,h) 客户区屏幕坐标)。

    悬浮窗几何与截图都基于客户区，保证检测框只画在目标窗口画面内、不含标题栏；
    客户区 DC 抓取为主，失败时从整屏 BitBlt 该客户区矩形兜底。"""
    if owns_window(hwnd):
        return None, None
    geom = client_geom(hwnd)
    if not geom:
        return None, None
    x, y, w, h = geom
    if w <= 0 or h <= 0 or w > 8192 or h > 8192:
        return None, None
    hw = wintypes.HWND(hwnd)
    qimg = _capture_client(hw, w, h)
    if qimg is None:
        qimg = _capture_bitblt(x, y, w, h)
    if qimg is None:
        return None, None
    return qimg, geom


# ---------------- 悬浮窗 ----------------
_CLS_COLORS = ["#ff3b6b", "#3bd1ff", "#ffe63d", "#3dff8a", "#ff8a3d", "#c33dff",
               "#3dfff0", "#ff3dff", "#d2f53d", "#7ff5ff", "#ffc0cb", "#00d0a0"]


class OverlayWidget(QWidget):
    def __init__(self):
        super().__init__(None)
        # 不加 WindowStaysOnTopHint：强置顶会让检测框穿透到所有窗口最上层，
        # 遮挡其他应用。改为由控制器用 SetWindowPos 把本浮窗挂到目标窗口正上方，
        # 目标窗口被遮挡时本窗也随 Z 序被盖住，实现"只在选中窗口上绘制"。
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.Tool
                            | Qt.WindowType.BypassWindowManagerHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        # 去掉任务栏图标（Tool 已带）并隐藏 Alt+Tab 条目，避免悬浮窗出现在切换器里
        try:
            self.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus)
        except Exception:
            pass
        self._boxes = []
        self._names = {}
        self._target = None   # 绑定的目标窗口 hwnd（用于 Z 序跟随）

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
             "--weights", weights, "--conf", str(conf), "--imgsz", str(imgsz),
             "--device", "auto"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, encoding="utf-8", errors="replace", creationflags=st)
        self._lock = threading.Lock()
        # 引擎加载模型后会先写一行 {"meta":true,"names":{...}}，读它取真实类名。
        # readline 会阻塞到引擎就绪，天然替代原来的固定等待。
        self.names = {}
        try:
            line = self.proc.stdout.readline()
            d = json.loads(line)
            if d.get("meta"):
                n = d.get("names") or {}
                self.names = {int(k): v for k, v in n.items()}
        except Exception:
            pass
        time.sleep(0.3)  # 余量，等待稳定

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

    def __init__(self, hwnd, eng, interval, single=False, save_path=None,
                 names=None, detect_size=640):
        super().__init__()
        self.hwnd = hwnd
        self.eng = eng
        self.interval = interval
        self.single = single
        self.save_path = save_path
        self._names = names or {}
        self.detect_size = detect_size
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
            # 关键提速：先把大图缩放到检测尺寸再存 PNG。否则整张客户区 PNG 每帧
            # 编解码+磁盘 IO 要几十上百 ms（比推理还慢），GPU 也救不了。
            ow, oh = qimg.width(), qimg.height()
            T = self.detect_size
            if max(ow, oh) > T:
                r = T / float(max(ow, oh))
                tw, th = max(1, int(round(ow * r))), max(1, int(round(oh * r)))
                small = qimg.scaled(tw, th, Qt.AspectRatioMode.IgnoreAspectRatio,
                                    Qt.TransformationMode.FastTransformation)
            else:
                small, tw, th = qimg, ow, oh
            if not small.save(tmp):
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
                time.sleep(0.03)
                continue
            # 把缩放后的框坐标反算回原图尺寸，保证悬浮窗/单次保存都画在正确位置
            rows = res.get("boxes", [])
            if rows and (tw != ow or th != oh):
                sx, sy = ow / float(tw), oh / float(th)
                rows = [[int(c), conf,
                         x1 * sx, y1 * sy, x2 * sx, y2 * sy]
                        for (c, conf, x1, y1, x2, y2) in rows]
            self.boxesReady.emit(rows, geom)
            if self.single:
                _draw_boxes(qimg, rows, self._names)
                if self.save_path:
                    qimg.save(self.save_path, "PNG")
                self.runEnded.emit("single")
                return
            # 连续模式不再额外 sleep(interval)：推理本身已经是最耗时的节拍，
            # 去掉人为延时，帧率直接压到"推理速度上限"，小框滞后随之缓解。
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
        self._hwnd = None
        # 位置跟随定时器：与"截图→推理"解耦，窗口一动悬浮窗就实时贴回客户区，
        # 推理慢也不至于框飘在旧位置（解决"跟随太慢"）
        self._follow = QTimer(self)
        self._follow.setInterval(40)
        self._follow.timeout.connect(self._follow_window)

    def _follow_window(self):
        hwnd = self._hwnd
        if not hwnd:
            return
        g = client_geom(hwnd)
        if not g:
            return
        pos = self.overlay.geometry()
        if (pos.x() == g[0] and pos.y() == g[1] and pos.width() == g[2]
                and pos.height() == g[3]):
            # 几何未变也持续依据前台窗口刷新 Z 序：目标在前→浮窗抬顶画框，
            # 切走→沉底被盖，实现"只在选中窗口上画、不穿透其他窗口"。
            self._link_zorder()
            return
        self.overlay.setGeometry(*g)
        if not self.overlay.isVisible():
            self.overlay.show()
        # 这里不 raise_（那会置顶穿透），Z 序交给 _link_zorder 统一处理
        self._link_zorder()

    def _link_zorder(self):
        """把悬浮窗始终压在目标窗口正上方，与工具自身是否有焦点无关：

        取目标窗口在当前 Z 序中紧邻其上的那层 W（GW_HWNDPREV），把悬浮窗插到
        W 之后（即 W 之下、目标之上）。这样：
          - 目标窗口在前面可见     → 悬浮窗正压在画面上，框正常显示；
          - 别的窗口盖住目标、位于 W 位置 → 悬浮窗插在盖住它的窗口之下，不穿透；
          - 工具失焦/缩小不影响     → 判定只看"目标窗口之上是谁"，不依赖前台焦点。

        当作 hWndInsertAfter 的是"目标上方的窗口"，而非目标本身——若把目标当作
        hWndInsertAfter，SetWindowPos 会把悬浮窗排到目标**之下**（被目标盖住）。"""
        try:
            target = int(self._hwnd or 0)
            ovl = int(self.overlay.winId())
            if not target:
                return
            # 若目标已是顶层窗口，GW_HWNDPREV 返回 0 → 直接抬到非置顶顶部
            prev = int(user32.GetWindow(target, GW_HWNDPREV) or 0)
            insert = int(prev) if prev else HWND_TOP
            user32.SetWindowPos(ovl, insert, 0, 0, 0, 0,
                                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        except Exception:
            pass

    def start(self, hwnd, interval=0.03):
        if self._worker and self._worker.isRunning():
            return
        env_py, engine_path, weights, conf, imgsz = self._args
        try:
            self._eng = EngineProc(env_py, engine_path, weights, conf, imgsz)
        except Exception as e:
            self.log.emit("推理引擎启动失败：%s" % e)
            return
        # 用模型自身的真实类名覆盖（若引擎没给则保留 data.yaml 兜底）
        if self._eng.names:
            self.overlay.set_names(self._eng.names)
        self._worker = _OverlayWorker(hwnd, self._eng, interval,
                                      names=self.overlay._names,
                                      detect_size=imgsz)
        self._worker.boxesReady.connect(self._on_boxes)
        self._worker.log.connect(self.log)
        self._worker.runEnded.connect(self._on_ended)
        self._worker.start()
        self._hwnd = hwnd
        self._follow.start()
        self.stateChanged.emit(True)

    def start_single(self, hwnd, save_path, interval=0.03, on_done=None):
        """单次识别：窗口截图一次→推理→把框绘到图上保存，随即结束。"""
        if self._worker and self._worker.isRunning():
            return
        env_py, engine_path, weights, conf, imgsz = self._args
        try:
            self._eng = EngineProc(env_py, engine_path, weights, conf, imgsz)
        except Exception as e:
            self.log.emit("推理引擎启动失败：%s" % e)
            return
        if self._eng.names:
            self.overlay.set_names(self._eng.names)
        self._done_cb = on_done
        self._worker = _OverlayWorker(hwnd, self._eng, interval,
                                      single=True, save_path=save_path,
                                      names=self.overlay._names,
                                      detect_size=imgsz)
        self._worker.boxesReady.connect(self._on_boxes)
        self._worker.log.connect(self.log)
        self._worker.runEnded.connect(self._on_ended)
        self._worker.start()
        self._hwnd = hwnd
        self._follow.start()
        self.stateChanged.emit(True)

    def _on_boxes(self, rows, geom):
        if geom:
            self.overlay.setGeometry(geom[0], geom[1], geom[2], geom[3])
            self.overlay.show()
            # 不 raise_（会置顶穿透）：Z 序交给 _link_zorder 依据前台窗口动态决定
            self._link_zorder()
        self.overlay.set_boxes(rows)

    def _on_ended(self, reason):
        self._follow.stop()
        self._hwnd = None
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
        self._follow.stop()
        self._hwnd = None
        w = self._worker
        if w is not None:
            if w.isRunning():
                w.requestStop()
                w.wait(4000)
            self._worker = None
        self._eng_fini()

    def _eng_fini(self):
        self._follow.stop()
        self._hwnd = None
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