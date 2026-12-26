"""The chart: draws one panel at true stitch proportions and forwards the mouse to a tool."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..design.model import FairIsleLayer
from .document import Document

BACKDROP = QColor("#d9dadd")
ACCENT = QColor("#d6336c")


class Canvas(QWidget):
    hovered = Signal(str)
    message = Signal(str)
    layerActivated = Signal(str)
    selectionChanged = Signal()

    def __init__(self, doc: Document, state):
        super().__init__()
        self.doc, self.state = doc, state
        self.tool = None
        self.scale = 10.0                  # pixels per cm
        self.offset = QPointF(0, 0)        # widget position of x = 0 cm, y = 0 cm
        self.flip = False                  # seen from the purl side
        self.show_grid = True
        self._pan = None
        self._space = False
        self._needs_fit = True
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)
        doc.changed.connect(self.update)
        doc.previewed.connect(self.update)
        doc.replaced.connect(self.fit_later)

    # ---- geometry -------------------------------------------------------------------------
    @property
    def shape(self):
        return self.doc.shapes[self.state.panel]

    @property
    def panel(self):
        return self.doc.design.panels[self.state.panel]

    def to_widget(self, x: float, y: float) -> QPointF:
        sx = -self.scale if self.flip else self.scale
        return QPointF(self.offset.x() + x * sx, self.offset.y() - y * self.scale)

    def to_cm(self, p) -> tuple[float, float]:
        sx = -self.scale if self.flip else self.scale
        return ((p.x() - self.offset.x()) / sx, (self.offset.y() - p.y()) / self.scale)

    def cell_at(self, x: float, y: float) -> tuple[int, int]:
        r, c = self.shape.cm_to_grid(x, y)
        return math.floor(r), math.floor(c)

    def _extent(self) -> tuple[float, float, float, float]:
        s = self.shape
        w, h = s.gauge.stitch_w, s.gauge.row_h
        return -s.x0 * w, (s.cols - s.x0) * w, -s.welt_rows * h, (s.rows - s.welt_rows) * h

    def fit_later(self):
        self._needs_fit = True
        self.update()

    def fit(self):
        x0, x1, y0, y1 = self._extent()
        m = 44
        self.scale = max(1.0, min((self.width() - 2 * m) / (x1 - x0), (self.height() - 2 * m) / (y1 - y0)))
        cx = (x0 + x1) / 2 * (-1 if self.flip else 1)
        self.offset = QPointF(self.width() / 2 - cx * self.scale,
                              self.height() / 2 + (y0 + y1) / 2 * self.scale)
        self._needs_fit = False
        self.update()

    def zoom(self, factor: float, at: QPointF | None = None):
        at = at or QPointF(self.width() / 2, self.height() / 2)
        new = max(2.0, min(400.0, self.scale * factor))
        f = new / self.scale
        self.offset = at + (self.offset - at) * f
        self.scale = new
        self.update()

    def set_flip(self, on: bool):
        self.flip = on
        self.fit()

    # ---- painting -------------------------------------------------------------------------
    def _image(self) -> QImage:
        cols = self.doc.raster(self.state.panel)
        ids = {c.id: QColor(c.hex) for c in self.doc.design.colours}
        lut = np.zeros((max(ids, default=0) + 2, 4), np.uint8)
        for i, q in ids.items():
            lut[i + 1] = (q.red(), q.green(), q.blue(), 255)
        a = lut[np.clip(cols + 1, 0, len(lut) - 1)][::-1]
        if self.flip:
            a = a[:, ::-1]
        a = np.ascontiguousarray(a)
        return QImage(a.data, a.shape[1], a.shape[0], 4 * a.shape[1], QImage.Format_RGBA8888).copy()

    def paintEvent(self, _):
        if self._needs_fit:
            self.fit()
        p = QPainter(self)
        p.fillRect(self.rect(), BACKDROP)
        s = self.shape
        x0, x1, y0, y1 = self._extent()
        target = QRectF(self.to_widget(x0, y1), self.to_widget(x1, y0)).normalized()
        p.drawImage(target, self._image())
        cw, ch = s.gauge.stitch_w * self.scale, s.gauge.row_h * self.scale
        if self.show_grid:
            self._draw_grid(p, target, cw, ch)
        self._draw_marks(p, target, cw, ch)
        p.setRenderHint(QPainter.Antialiasing)
        self._draw_repeat(p)
        if self.tool:
            self.tool.paint(p)
        p.end()

    def _draw_grid(self, p: QPainter, t: QRectF, cw: float, ch: float):
        s = self.shape
        clip = t.intersected(QRectF(self.rect()))
        for step, alpha, need in ((1, 45, 5.0), (10, 110, 0.9)):
            pen = QPen(QColor(0, 0, 0, alpha))
            pen.setCosmetic(True)
            p.setPen(pen)
            if cw * step >= need * 1.0:
                for c in range(s.cols + 1):
                    if (c - s.needle_zero) % step == 0:
                        x = self.to_widget((c - s.x0) * s.gauge.stitch_w, 0).x()
                        if clip.left() <= x <= clip.right():
                            p.drawLine(QPointF(x, clip.top()), QPointF(x, clip.bottom()))
            if ch * step >= need * 1.0:
                for r in range(0, s.rows + 1, step):
                    y = t.bottom() - r * ch
                    if clip.top() <= y <= clip.bottom():
                        p.drawLine(QPointF(clip.left(), y), QPointF(clip.right(), y))

    def _draw_marks(self, p: QPainter, t: QRectF, cw: float, ch: float):
        s = self.shape
        pen = QPen(QColor(60, 60, 70, 170), 1, Qt.DashLine)
        p.setPen(pen)
        y = t.bottom() - s.welt_rows * ch
        p.drawLine(QPointF(t.left() - 6, y), QPointF(t.right() + 6, y))
        x = self.to_widget(0, 0).x()
        p.drawLine(QPointF(x, t.top() - 6), QPointF(x, t.bottom() + 6))
        f = QFont(self.font())
        f.setPointSizeF(8)
        p.setFont(f)
        step = next(n for n in (10, 20, 50, 100, 200) if n * ch >= 14 or n == 200)
        left = max(0.0, t.left() - 34)
        top = min(self.height() - 16.0, t.bottom() + 4)
        # Rulers that end up on top of the chart get a background so they stay readable.
        strip = QColor(BACKDROP)
        strip.setAlpha(225)
        if left == 0.0:
            p.fillRect(QRectF(0, 0, 34, self.height()), strip)
        if top < t.bottom() + 4:
            p.fillRect(QRectF(0, self.height() - 18, self.width(), 18), strip)
        p.setPen(QColor("#33353b"))
        for r in range(step, s.rows + 1, step):
            yy = t.bottom() - (r - 0.5) * ch
            p.drawText(QRectF(left, yy - 7, 30, 14), Qt.AlignRight | Qt.AlignVCenter, str(r))
        step = next(n for n in (10, 20, 50, 100, 200) if n * cw >= 30 or n == 200)
        for c in range(s.cols):
            name = s.needle(c)
            if int(name[1:]) % step == 0:
                xx = self.to_widget(s.cell_to_cm(0, c)[0], 0).x()
                p.drawText(QRectF(xx - 20, top, 40, 13), Qt.AlignCenter, name)

    def _draw_repeat(self, p: QPainter):
        """Outline one repeat of the active fair isle layer."""
        l = self.doc.layer(self.state.panel, self.state.layer_id)
        if not isinstance(l, FairIsleLayer) or not l.visible:
            return
        s, (rows, cols) = self.shape, l.motif.shape
        g = s.gauge
        x = (s.origin_col + l.offset - s.x0) * g.stitch_w
        y = l.start_row * g.row_h
        a, b = self.to_widget(x, y), self.to_widget(x + cols * g.stitch_w, y + min(rows, l.height) * g.row_h)
        p.setPen(QPen(ACCENT, 2))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(a, b).normalized())
        p.setPen(QPen(ACCENT, 1, Qt.DashLine))
        for yy in (y, y + l.height * g.row_h):
            q = self.to_widget(0, yy).y()
            p.drawLine(QPointF(0, q), QPointF(self.width(), q))

    # ---- input ----------------------------------------------------------------------------
    def wheelEvent(self, e):
        d = e.angleDelta()
        if e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier):
            delta = QPointF(d.y() / 2, 0) if e.modifiers() & Qt.ShiftModifier else QPointF(0, d.y() / 2)
            self.offset += delta + QPointF(d.x() / 2, 0)
            self.update()
        elif d.y():
            self.zoom(1.0015 ** d.y(), e.position())
        e.accept()

    def mousePressEvent(self, e):
        self.setFocus()
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and self._space):
            self._pan = (e.position(), QPointF(self.offset))
            self.setCursor(Qt.ClosedHandCursor)
        elif self.tool and e.button() in (Qt.LeftButton, Qt.RightButton):
            self.tool.press(*self.to_cm(e.position()), e)
        self.update()

    def mouseMoveEvent(self, e):
        if self._pan:
            self.offset = self._pan[1] + (e.position() - self._pan[0])
            self.update()
            return
        x, y = self.to_cm(e.position())
        self._report(x, y)
        if self.tool:
            self.tool.move(x, y, e)
            self.update()

    def mouseReleaseEvent(self, e):
        if self._pan and e.button() in (Qt.MiddleButton, Qt.LeftButton):
            self._pan = None
            self.update_cursor()
        elif self.tool and e.button() == Qt.LeftButton:
            self.tool.release(*self.to_cm(e.position()), e)
        self.update()

    def mouseDoubleClickEvent(self, e):
        if self.tool and e.button() == Qt.LeftButton and not self._space:
            self.tool.double_click(*self.to_cm(e.position()), e)
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space:
            if not e.isAutoRepeat():
                self._space = True
                self.setCursor(Qt.OpenHandCursor)
        elif not (self.tool and self.tool.key(e)):
            super().keyPressEvent(e)
        self.update()

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._space = False
            self.update_cursor()
        else:
            super().keyReleaseEvent(e)

    def focusOutEvent(self, e):
        self._space = False
        self.update_cursor()
        # A polygon that is still being clicked is finished before a side panel changes anything.
        # Menus, dialogs and other windows leave it alone.
        if self.tool and e.reason() in (Qt.MouseFocusReason, Qt.TabFocusReason, Qt.BacktabFocusReason):
            self.tool.finish()
        super().focusOutEvent(e)

    def leaveEvent(self, e):
        self.hovered.emit("")

    def update_cursor(self):
        self.setCursor(self.tool.cursor if self.tool else Qt.ArrowCursor)

    def _report(self, x: float, y: float):
        s = self.shape
        r, c = self.cell_at(x, y)
        if 0 <= r < s.rows and 0 <= c < s.cols:
            v = int(self.doc.raster(self.state.panel)[r, c])
            col = self.doc.design.colour(v)
            self.hovered.emit(f"Row {r + 1}   needle {s.needle(c)}   "
                              f"{x:.1f} cm from centre, {y:.1f} cm above welt   "
                              f"{col.name if col else 'outside the panel'}")
        else:
            self.hovered.emit("")
