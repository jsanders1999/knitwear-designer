"""Small shared widgets."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QEvent, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox, QWidget

from ..design.model import NONE


def colour_icon(hex_: str, size: int = 16) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(QColor(hex_))
    p = QPainter(pm)
    p.setPen(QColor(0, 0, 0, 110))
    p.drawRect(0, 0, size - 1, size - 1)
    p.end()
    return QIcon(pm)


def cells_image(cells: np.ndarray, colours) -> QImage:
    """One pixel per stitch, row 0 at the bottom; transparent where there is no colour."""
    ids = {c.id: QColor(c.hex) for c in colours}
    lut = np.zeros((max(ids, default=0) + 2, 4), np.uint8)
    for i, q in ids.items():
        lut[i + 1] = (q.red(), q.green(), q.blue(), 255)
    a = np.ascontiguousarray(lut[np.clip(cells + 1, 0, len(lut) - 1)][::-1])
    return QImage(a.data, a.shape[1], a.shape[0], 4 * a.shape[1], QImage.Format_RGBA8888).copy()


class ColourCombo(QComboBox):
    """Choose one of the design's colours, optionally "none"."""
    picked = Signal(int)

    def __init__(self, none_label: str | None = None):
        super().__init__()
        self.none_label = none_label
        self.activated.connect(lambda _: self.picked.emit(self.currentData()))

    def refresh(self, design, current: int):
        self.blockSignals(True)
        self.clear()
        if self.none_label:
            self.addItem(self.none_label, NONE)
        for c in design.colours:
            self.addItem(colour_icon(c.hex), c.name, c.id)
        self.setCurrentIndex(max(0, self.findData(current)))
        self.blockSignals(False)


class _NoWheel:
    """Spin boxes in scrolling panels must not change when the wheel passes over them, and leave
    undo to the design instead of to the text in the box."""
    def event(self, e):
        if e.type() == QEvent.ShortcutOverride and (e.matches(QKeySequence.Undo) or e.matches(QKeySequence.Redo)):
            e.ignore()
            return False
        return super().event(e)

    def wheelEvent(self, e):
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


class Spin(_NoWheel, QSpinBox):
    def __init__(self, lo, hi, value, suffix="", step=1):
        super().__init__()
        self.setRange(lo, hi)
        self.setValue(value)
        self.setSuffix(suffix)
        self.setSingleStep(step)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setKeyboardTracking(False)

    def show_value(self, v):
        self.blockSignals(True)
        self.setValue(v)
        self.blockSignals(False)


class DSpin(_NoWheel, QDoubleSpinBox):
    def __init__(self, lo, hi, value, suffix="", step=0.5, decimals=1):
        super().__init__()
        self.setDecimals(decimals)
        self.setRange(lo, hi)
        self.setValue(value)
        self.setSuffix(suffix)
        self.setSingleStep(step)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setKeyboardTracking(False)

    show_value = Spin.show_value

    # A decimal point and a decimal comma both work, whatever the language of the computer.
    def _local(self, text):
        d = self.locale().decimalPoint()
        return text.replace(".", d).replace(",", d)

    def validate(self, text, pos):
        return super().validate(self._local(text), pos)

    def valueFromText(self, text):
        return super().valueFromText(self._local(text))


class MotifEditor(QWidget):
    """The single repeat of a fair isle layer; every cell painted here changes all repeats."""
    painted = Signal(int, int, bool)    # row, column, right button
    finished = Signal()

    def __init__(self):
        super().__init__()
        self.motif, self.hexes, self.aspect = None, {}, 1.4
        self._down = None
        self.setMinimumHeight(150)
        self.setToolTip("Left button: current colour. Right button: background colour.")

    def show_motif(self, motif, hexes, aspect):
        self.motif, self.hexes, self.aspect = motif, hexes, aspect
        self._fit()
        self.update()

    def _fit(self):
        """As high as the motif needs at the full width; the panel around it scrolls."""
        if self.motif is not None:
            h = math.ceil(self._cell()[1] * self.motif.shape[0]) + 1
            if h != self.minimumHeight():
                self.setFixedHeight(h)

    def resizeEvent(self, e):
        self._fit()
        super().resizeEvent(e)

    def _cell(self):
        h = min((self.width() - 1) / self.motif.shape[1] / self.aspect, 22)
        return h * self.aspect, h

    def paintEvent(self, _):
        if self.motif is None:
            return
        p = QPainter(self)
        cw, ch = self._cell()
        rows, cols = self.motif.shape
        for r in range(rows):
            for c in range(cols):
                q = QRectF(c * cw, (rows - 1 - r) * ch, cw, ch)
                p.fillRect(q, QColor(self.hexes.get(int(self.motif[r, c]), "#ffffff")))
                p.setPen(QPen(QColor(0, 0, 0, 70), 0))
                p.drawRect(q)
        p.end()

    def _paint(self, e):
        cw, ch = self._cell()
        rows, cols = self.motif.shape
        c, r = int(e.position().x() // cw), rows - 1 - int(e.position().y() // ch)
        if 0 <= r < rows and 0 <= c < cols:
            self.painted.emit(r, c, self._down == Qt.RightButton)

    def mousePressEvent(self, e):
        if self.motif is not None:
            self._down = e.button()
            self._paint(e)

    def mouseMoveEvent(self, e):
        if self._down is not None and self.motif is not None:
            self._paint(e)

    def mouseReleaseEvent(self, e):
        if self._down is not None:
            self._down = None
            self.finished.emit()
