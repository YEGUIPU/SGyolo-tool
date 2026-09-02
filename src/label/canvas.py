# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""PySide6 标注画布：在图像上绘制矩形/多点多边形，支持缩放、平移、
命中选中、移动、顶点拖拽、删除。零外部依赖。"""
import os

from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QImage, QPainter, QPen, QColor, QWheelEvent
from PySide6.QtWidgets import QWidget

from .shape import Shape

CLASS_COLORS = [
    QColor(230, 25, 75), QColor(60, 180, 75), QColor(255, 225, 25),
    QColor(0, 130, 200), QColor(245, 130, 48), QColor(145, 30, 180),
    QColor(70, 240, 240), QColor(240, 50, 230), QColor(210, 245, 60),
    QColor(250, 190, 212), QColor(0, 128, 128), QColor(220, 190, 255),
]


def _color_for(cid):
    return CLASS_COLORS[cid % len(CLASS_COLORS)]


class Canvas(QWidget):
    # 信号
    selection_changed = Signal(object)
    shape_added = Signal(object)
    shape_deleted = Signal(object)
    class_needed = Signal()               # 需要当前绘制类别（提交或开始拖拽时）
    shape_context = Signal(object)        # 某处右键（传被命中的形状，可能为 None）
    status = Signal(str)

    VERTEX_RADIUS = 6.0   # 顶点命中半径（屏幕像素）

    def __init__(self, parent=None):
        super().__init__(parent)
        self._img = None                 # QImage 原始图（画布直接用 drawImage 渲染）
        self._bg = QColor(34, 39, 48)    # 画布底色，随主题可改
        self.shapes = []
        self.selected = None
        self.drag_mode = "rect"          # 新建模式 rect / polygon
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self._src_path = None
        self._tmp_pts = []               # 多边形草稿（图像坐标）
        self._state = None               # ('pan', lastpos) 或 ('rect', a_img, cur_img)
        self._drag = None                # ('move', idx) 或 ('vertex', idx, vi)
        self._hover_vertex = None
        self._current_cls = None         # 当前绘制类别；None=未选中（会触发 class_needed）
        self._clipboard = None           # 复制的形状
        self._paste_armed = False        # 复制后点击即以点击点为中心粘贴
        self._pending_shape = None       # 等待补类别('rect',min,max) 或 ('poly',pts)
        self._class_colors = {}          # {class_id: 十六进制色} 类级别配色（持久化，切图不还原）

        self.setMouseTracking(True)
        self.setMinimumSize(400, 300)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAcceptDrops(True)

    # ---------- 文件加载 ----------
    def set_image(self, path):
        if not os.path.isfile(path):
            return False
        img = QImage(path)
        if img.isNull():
            return False
        self._img = img
        self._src_path = path
        self.shapes = []
        base, _ = os.path.splitext(path)
        if os.path.isfile(base + ".txt"):
            self._load_labels(base + ".txt")
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self.selected = None
        self._tmp_pts = []
        self._paste_armed = False
        self._pending_shape = None
        self.update()
        self.status.emit("图片 %s · %d 个标注" % (os.path.basename(path), len(self.shapes)))
        return True

    def clear(self):
        self._img = None
        self.shapes = []
        self.selected = None
        self._tmp_pts = []
        self.update()

    def _load_labels(self, txt):
        try:
            lines = open(txt, encoding="utf-8", errors="ignore").read().splitlines()
        except Exception:
            return
        w, h = self.image_size()
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                parts = ln.split()
                cid = int(float(parts[0]))
                sh = Shape.from_label(cid, parts[1:], w, h)
                if sh and sh.points:
                    self.shapes.append(sh)
            except Exception:
                continue

    def image_size(self):
        if self._img is None:
            return (0, 0)
        return (self._img.width(), self._img.height())

    def src_path(self):
        return self._src_path

    def has_image(self):
        return self._img is not None

    # ---- 图片边界约束 ----
    def _img_w(self):
        return self._img.width() if self._img else 0

    def _img_h(self):
        return self._img.height() if self._img else 0

    def _clamp(self, imgp):
        """把图像坐标点限制在图片 [0,w]×[0,h] 内。接受 QPointF 或 (x,y)，返回 (x,y)。"""
        w, h = float(self._img_w()), float(self._img_h())
        return (min(max(imgp.x(), 0.0), w), min(max(imgp.y(), 0.0), h))

    def _inside_img(self, imgp):
        w, h = self._img_w(), self._img_h()
        return 0 <= imgp.x() <= w and 0 <= imgp.y() <= h

    def _clamp_shape(self, sh):
        if self._img is None:
            return
        w, h = float(self._img_w()), float(self._img_h())
        sh.points = [(min(max(x, 0.0), w), min(max(y, 0.0), h)) for x, y in sh.points]

    def save_labels(self, txt_path):
        w, h = self.image_size()
        if w <= 0 or h <= 0:
            return 0
        lines = []
        for sh in self.shapes:
            ln = sh.to_label(w, h)
            if ln:
                lines.append(ln)
        with open(txt_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n" if lines else "")
        return len(lines)

    # ---------- 坐标 ----------
    def _img_point(self, p):
        return QPointF(p.x() * self.zoom + self.pan.x(), p.y() * self.zoom + self.pan.y())

    def _screen_point(self, p):
        return QPointF((p.x() - self.pan.x()) / self.zoom, (p.y() - self.pan.y()) / self.zoom)

    def set_bg(self, color):
        self._bg = QColor(color)
        self.update()

    # ---------- 绘制 ----------
    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), self._bg)
        if self._img is None:
            p.setPen(QColor(150, 160, 170))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "打开图片目录，双击一张图片 或\n拖拽 .jpg/.png 到此处加载")
            p.end()
            return
        target = QRectF(self.pan.x(), self.pan.y(),
                        self._img.width() * self.zoom, self._img.height() * self.zoom)
        p.drawImage(target, self._img)
        for sh in self.shapes:
            self._draw_shape(p, sh, selected=(sh is self.selected))
        if self._tmp_pts:
            pen = QPen(QColor(255, 255, 255), 2)
            pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            sp = [self._img_point(QPointF(x, y)) for x, y in self._tmp_pts]
            for j in range(1, len(sp)):
                p.drawLine(sp[j - 1], sp[j])
        # 实时预览正在拉的矩形框（不必等松开才显示）
        if self._state and self._state[0] == "rect":
            a, b = self._state[1], self._state[2]
            x1, x2 = min(a[0], b[0]), max(a[0], b[0])
            y1, y2 = min(a[1], b[1]), max(a[1], b[1])
            pen = QPen(QColor(120, 220, 255), 2)
            pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(self._img_point(QPointF(x1, y1)),
                              self._img_point(QPointF(x2, y2))))
        p.end()

    def _shape_color(self, sh):
        """解析一个形状的绘制颜色：优先类级别配色，未设则用默认调色板。"""
        cc = self._class_colors.get(sh.class_id)
        if cc:
            c2 = QColor(cc)
            if c2.isValid():
                return c2
        return _color_for(sh.class_id)

    def _draw_shape(self, p, sh, selected=False):
        if not sh.points:
            return
        color = self._shape_color(sh)
        pts = [self._img_point(QPointF(x, y)) for x, y in sh.points]
        # 拿到第一个点的屏幕位置用于画标签
        fx, fy = pts[0].x(), pts[0].y()
        if sh.is_rect:
            pen = QPen(color, 3 if selected else 2)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(pts)
        else:
            pen = QPen(color, 3 if selected else 2)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(pts)
        if selected:
            p.setPen(QPen(color, 2))
            p.drawText(int(fx), int(fy - 8), "cls %d" % sh.class_id)
            # 矩形选中不显示角点、不可再变形；多边形保留顶点编辑
            if not sh.is_rect:
                p.setBrush(QColor(120, 210, 255))
                p.setPen(Qt.PenStyle.NoPen)
                for pt in pts:
                    p.drawEllipse(pt, self.VERTEX_RADIUS, self.VERTEX_RADIUS)

    # ---------- 鼠标 ----------
    def wheelEvent(self, e: QWheelEvent):
        if self._img is None:
            return
        factor = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2
        old = self.zoom
        self.zoom = max(0.05, min(20.0, self.zoom * factor))
        if self.zoom == old:
            return
        mx, my = e.position().x(), e.position().y()
        self.pan.setX(mx - (mx - self.pan.x()) * (self.zoom / old))
        self.pan.setY(my - (my - self.pan.y()) * (self.zoom / old))
        self.update()
        self.status.emit("缩放 %d%%" % (self.zoom * 100))

    def mousePressEvent(self, e):
        if self._img is None:
            return
        pos = e.position()
        ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        # Ctrl+右键 = 平移
        if e.button() == Qt.MouseButton.RightButton and ctrl:
            self._state = ("pan", pos)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        # 右键：多边形优先收尾；否则给命中形状（或空白处）发右键菜单请求
        if e.button() == Qt.MouseButton.RightButton:
            if self.drag_mode == "polygon" and len(self._tmp_pts) >= 3:
                self._finish_polygon()
                return
            hit = self._hit_at_screen(pos)
            if hit:
                self.selected = hit
                self.selection_changed.emit(hit)
                self.update()
            self.shape_context.emit(hit)
            return
        if e.button() == Qt.MouseButton.MiddleButton:
            self._state = ("pan", pos)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() == Qt.MouseButton.LeftButton:
            p = self._screen_point(pos)
            # 复制后粘贴优先：以点击点为中心，按原框/多边形几何扩散放置（会钳制在图片内）
            if self._paste_armed and self._clipboard is not None:
                self._paste_at((p.x(), p.y()))
                return
            # 点在图片外：当作平移拖动，不新建标注
            if not self._inside_img(p):
                self._state = ("pan", pos)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return
            if self.drag_mode == "polygon":
                # 无类别时先积累点，待闭合（右键）再弹类选择；坐标钳制在图片内
                self._tmp_pts.append(self._clamp(p))
                self.update()
                return
            # rect 模式：矩形框只允许四角拉伸、不可整体移动。
            # 命中已选框的四角 → 拉伸该框；命中其框体（非角）→ 直接原地再拉新框（便于叠加标注，
            # 不会像以前那样误触发旧框的移动）；命中多边形 → 保持原有整体移动/顶点编辑。
            hit = self._hit_at_screen(pos)
            if hit is not None and hit.is_rect:
                self.selected = hit
                self.selection_changed.emit(hit)
                vi = self._hit_vertex(pos)
                if vi is not None:
                    self._drag = ("vertex", vi)
                else:
                    # 非顶点：在已选框内继续拉新框，便于叠加，避免误拖旧框
                    self._state = ("rect", self._clamp(p), self._clamp(p))
            elif hit is not None:
                self.selected = hit
                self.selection_changed.emit(hit)
                self._start_drag(pos)
            else:
                # 无类别不在此弹窗：先正常进入拉框，待松开后统一处理类别
                self.selected = None
                self.selection_changed.emit(None)
                self._state = ("rect", self._clamp(p), self._clamp(p))
            self.update()

    def mouseMoveEvent(self, e):
        if self._img is None:
            return
        pos = e.position()
        if self._state and self._state[0] == "pan":
            dx = pos.x() - self._state[1].x()
            dy = pos.y() - self._state[1].y()
            self.pan.setX(self.pan.x() + dx)
            self.pan.setY(self.pan.y() + dy)
            self._state = ("pan", pos)
            self.update()
            return
        if self._state and self._state[0] == "rect":
            p = self._clamp(self._screen_point(pos))
            self._state = ("rect", self._state[1], p)
            self.update()
            return
        if self._drag:
            p = self._screen_point(pos)
            kind, idx = self._drag
            if kind == "move":
                self._move_selected(p)
            else:
                self._move_vertex(idx, p)
            return
        # 悬停高亮
        self._hover_vertex = self._hit_vertex(pos)
        self.update()

    def mouseReleaseEvent(self, e):
        if self._state and self._state[0] == "pan":
            self._state = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self._state and self._state[0] == "rect":
            a, b = self._state[1], self._state[2]
            self._state = None
            if abs(b[0] - a[0]) >= 3 or abs(b[1] - a[1]) >= 3:
                self._commit_rect(a, b)
            return
        if self._drag:
            self._drag = None

    def _hit_vertex(self, screen_pos):
        # 矩形也支持顶点变形（拉完框后仍可拖角改形），但角点仅用于命中、不绘制点
        if self.selected is None:
            return None
        for vi, (x, y) in enumerate(self.selected.points):
            s = self._img_point(QPointF(x, y))
            if (s.x() - screen_pos.x()) ** 2 + (s.y() - screen_pos.y()) ** 2 <= \
                    9 * self.VERTEX_RADIUS * self.VERTEX_RADIUS:
                return vi
        return None

    def _hit_at_screen(self, screen_pos):
        imgp = self._screen_point(screen_pos)
        for sh in reversed(self.shapes):
            if sh.hit_test(imgp.x(), imgp.y(),
                           self.VERTEX_RADIUS / max(self.zoom, 0.01)):
                return sh
        return None

    def _start_drag(self, screen_pos):
        self._move_delta = None
        sh = self.selected
        if sh is None:
            return
        if sh.is_rect:
            # 矩形框不可整体移动（仅四角拉伸由 mousePressEvent 直接进入 vertex）
            self._drag = None
            return
        vi = self._hit_vertex(screen_pos)
        self._drag = ("vertex", vi) if vi is not None else ("move", 0)

    def _move_vertex(self, vi, imgp):
        if self.selected is None:
            return
        sh = self.selected
        if sh.is_rect:
            # 矩形四角拉伸：固定对角角，始终维持轴对齐矩形（不变形、不成平行四边形）
            # points 布局 [TL, TR, BR, BL]，对角配对 0↔2、1↔3
            opp = {0: 2, 2: 0, 1: 3, 3: 1}.get(vi)
            if opp is None:
                return
            rx, ry = sh.points[opp]
            x, y = self._clamp(imgp)
            sh.points = [[rx, ry], [x, ry], [x, y], [rx, y]]
        else:
            pts = list(sh.points)
            pts[vi] = self._clamp(imgp)
            sh.points = pts
        self.update()

    def _move_selected(self, imgp):
        if self.selected is None:
            return
        # 用中心移动，记录初始中心增量近似：这里直接以"当前鼠标相对上次"做简单移动
        self._move_delta = getattr(self, "_move_delta", None)
        cur = (imgp.x(), imgp.y())
        if self._move_delta is None:
            # 记录形状中心到鼠标的偏移
            xs = [p[0] for p in self.selected.points]
            ys = [p[1] for p in self.selected.points]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            self._move_delta = (cx - imgp.x(), cy - imgp.y())
        dx = cur[0] + self._move_delta[0]
        dy = cur[1] + self._move_delta[1]
        prev_center = self._shape_center()
        off_x, off_y = dx - prev_center[0], dy - prev_center[1]
        pts = [(px + off_x, py + off_y) for px, py in self.selected.points]
        self.selected.points = pts
        self._clamp_shape(self.selected)
        self.update()

    def _shape_center(self):
        xs = [p[0] for p in self.selected.points]
        ys = [p[1] for p in self.selected.points]
        if not xs:
            return (0, 0)
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    # 形状提交：若未选择类别则存入 pending 并触发类别选择
    def _commit_rect(self, a, b):
        x1, y1 = min(a[0], b[0]), min(a[1], b[1])
        x2, y2 = max(a[0], b[0]), max(a[1], b[1])
        if self._current_cls is None:
            self._pending_shape = ("rect", (x1, y1), (x2, y2))
            self.class_needed.emit()
            self.update()
            return
        self._commit_shape(Shape.rect(x1, y1, x2, y2, self._current_cls))

    def _finish_polygon(self):
        if len(self._tmp_pts) < 3:
            self._tmp_pts = []
            self.update()
            return
        pts = list(self._tmp_pts)
        self._tmp_pts = []
        if self._current_cls is None:
            self._pending_shape = ("poly", pts)
            self.class_needed.emit()
            self.update()
            return
        self._commit_shape(Shape(self._current_cls, pts))

    def _commit_shape(self, sh):
        self._clamp_shape(sh)
        self.shapes.append(sh)
        self.selected = sh
        self.selection_changed.emit(sh)
        self.shape_added.emit(sh)
        self._move_delta = None
        self.update()

    def _flush_pending(self):
        if self._pending_shape is None or self._current_cls is None:
            self._pending_shape = None
            return
        kind = self._pending_shape[0]
        if kind == "rect":
            _, _min, _max = self._pending_shape
            self._commit_shape(Shape.rect(_min[0], _min[1], _max[0], _max[1], self._current_cls))
        else:
            self._commit_shape(Shape(self._current_cls, list(self._pending_shape[1])))
        self._pending_shape = None

    # ---------- 对外 API ----------
    def set_current_class(self, cid):
        self._current_cls = cid
        if cid is not None:
            self._flush_pending()

    def clear_class(self):
        self._current_cls = None

    def current_class(self):
        return self._current_cls

    def delete_selected(self):
        if self.selected:
            self.delete_shape(self.selected)

    def delete_shape(self, sh):
        if sh in self.shapes:
            self.shapes.remove(sh)
            if self.selected is sh:
                self.selected = None
            self.shape_deleted.emit(sh)
            self.selection_changed.emit(None)
            self._move_delta = None
            self.update()

    def copy_shape(self, sh):
        if sh is None:
            return
        self._clipboard = sh.clone()
        self._paste_armed = True
        self.status.emit("已复制，点击画面以该点为中心粘贴")

    def arm_paste(self):
        self._paste_armed = self._clipboard is not None
        if self._paste_armed:
            self.status.emit("已准备粘贴：点击画面以该点为中心粘贴")

    def _paste_at(self, p):
        if self._clipboard is None:
            self._paste_armed = False
            return
        src = self._clipboard
        xs = [pt[0] for pt in src.points]
        ys = [pt[1] for pt in src.points]
        if not xs:
            self._paste_armed = False
            return
        scx = (min(xs) + max(xs)) / 2
        scy = (min(ys) + max(ys)) / 2
        dx, dy = p[0] - scx, p[1] - scy
        pts = [(round(px + dx, 1), round(py + dy, 1)) for px, py in src.points]
        sh = Shape(src.class_id, pts, src.color)
        self._paste_armed = False
        self._commit_shape(sh)

    def set_class_color(self, cid, hexcolor):
        """永久修改某个类别（class_id）的全局标注颜色，并立即重绘当前图。"""
        if hexcolor:
            self._class_colors[cid] = hexcolor
        else:
            self._class_colors.pop(cid, None)
        self.update()

    def apply_class_colors(self, mapping):
        """由外部（主窗口）按 {class_id: hex} 加载持久化配色。"""
        self._class_colors = dict(mapping or {})
        self.update()

    def class_color(self, cid):
        return self._class_colors.get(cid)

    def set_selected_class(self, cid):
        if self.selected:
            self.selected.class_id = cid
            self.update()

    def shapes_count(self):
        return len(self.shapes)