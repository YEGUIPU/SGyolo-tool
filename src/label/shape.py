# -*- coding: utf-8 -*-
# Copyright (c) 2026 SGyolo-tool.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Licensed under the GNU Affero General Public License v3.0 (see LICENSE.txt).

"""标注形状数据模型：支持矩形框与多点多边形，可在图像坐标与 YOLO 归一化标签间互转。"""
import numpy as np


class Shape:
    """一个标注目标。

    坐标一律为图像像素坐标系（x 向右，y 向下）。
    """

    def __init__(self, class_id=0, points=None, color=None):
        self.class_id = class_id
        # points: [(x,y), ...]。矩形时固定 4 点（左上->右上->右下->左下）。
        self.points = points if points is not None else []
        # color: 可选的颜色覆盖（"#rrggbb"，None 表示跟随类色）
        self.color = color

    def clone(self):
        """深拷贝一个形状（不含 Python 对象循环引用，可安全 deepcopy 前使用）。"""
        return Shape(self.class_id, list(self.points), self.color)

    # ---- 矩形快捷 ----
    @classmethod
    def rect(cls, x1, y1, x2, y2, class_id=0, color=None):
        return cls(class_id, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], color)

    @property
    def is_rect(self):
        return len(self.points) == 4

    def bbox(self):
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)

    # ---- 标签转换 ----
    def to_label(self, img_w, img_h):
        """转 YOLO 文本行。矩形 -> 检测框(cx,cy,w,h)；多边形 -> poly 点对。
        返回 "<cls> <coords...>" 字符串；img 尺寸无效返回 None。"""
        if img_w <= 0 or img_h <= 0 or not self.points:
            return None
        if self.is_rect:
            xmin, ymin, xmax, ymax = self.bbox()
            if xmax <= xmin or ymax <= ymin:
                return None
            cx = ((xmin + xmax) / 2) / img_w
            cy = ((ymin + ymax) / 2) / img_h
            w = (xmax - xmin) / img_w
            h = (ymax - ymin) / img_h
            return "%d %.6f %.6f %.6f %.6f" % (self.class_id, cx, cy, w, h)
        else:
            pts = " ".join("%.4f %.4f" % (x / img_w, y / img_h) for x, y in self.points)
            return "%d %s" % (self.class_id, pts)

    @staticmethod
    def from_label(cls_id, tokens, img_w, img_h):
        """从 YOLO 归一化文本构造 Shape。tokens 为坐标浮点序列。"""
        coords = [float(t) for t in tokens]
        if len(coords) == 4:
            cx, cy, w, h = coords
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            return Shape.rect(x1, y1, x2, y2, cls_id)
        if len(coords) < 6:  # 至少 3 个点才算多边形，否则视为非法返回空形状（调用方会跳过）
            return Shape(cls_id, [])
        pts = [(coords[i] * img_w, coords[i + 1] * img_h) for i in range(0, len(coords), 2)]
        return Shape(cls_id, pts)

    # ---- 命中测试 ----
    def hit_test(self, x, y, radius=8.0):
        """判断点是否在形状内。矩形用点面测试，多边形用点在多边形内。"""
        if not self.points:
            return False
        if self.is_rect:
            xmin, ymin, xmax, ymax = self.bbox()
            return xmin - radius <= x <= xmax + radius and ymin - radius <= y <= ymax + radius
        p = (x, y)
        pts = np.array(self.points, dtype=np.float64)
        # 先做包围盒粗判
        xmin, ymin = pts[:, 0].min(), pts[:, 1].min()
        xmax, ymax = pts[:, 0].max(), pts[:, 1].max()
        if not (xmin - radius <= x <= xmax + radius and ymin - radius <= y <= ymax + radius):
            return False
        # 射线法点在多边形内
        return _point_in_poly(p, self.points)


def _point_in_poly(point, poly):
    x, y = point
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside