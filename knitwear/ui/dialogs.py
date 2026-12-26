"""Dialogs: yarn and swatch, image import, neckline curve, copy artwork."""
from __future__ import annotations

import copy

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget)

from ..design.images import quantise, suggest_colours
from ..design.model import Colour, ImageLayer
from ..garment.gauge import Swatch
from ..garment.neckline import ROUNDED_CURVE
from .widgets import DSpin, Spin, colour_icon


def _buttons(dlg: QDialog) -> QDialogButtonBox:
    b = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    b.accepted.connect(dlg.accept)
    b.rejected.connect(dlg.reject)
    return b


class SwatchBox(QGroupBox):
    """Measurements of one swatch, with the resulting gauge shown while typing."""

    def __init__(self, title: str, swatch: Swatch | None, hint: str, checked: bool):
        super().__init__(title)
        self.setCheckable(True)
        self.setChecked(checked)
        s = swatch or Swatch(10, 10, 31, 44, 0)
        self.w = DSpin(0.1, 200, s.width_cm, " cm", 0.1, 2)
        self.h = DSpin(0.1, 200, s.height_cm, " cm", 0.1, 2)
        self.st = Spin(1, 1000, s.stitches)
        self.rw = Spin(1, 2000, s.rows)
        self.g = DSpin(0, 5000, s.weight_g, " g", 0.1, 2)
        self.g.setSpecialValueText("not weighed")
        self.result = QLabel()
        f = QFormLayout(self)
        note = QLabel(hint)
        note.setWordWrap(True)
        f.addRow(note)
        for label, wid in (("Width", self.w), ("Height", self.h), ("Stitches across", self.st),
                           ("Rows", self.rw), ("Weight", self.g)):
            wid.setKeyboardTracking(True)
            wid.valueChanged.connect(self._update)
            f.addRow(label, wid)
        f.addRow(self.result)
        self._update()

    def value(self) -> Swatch | None:
        if not self.isChecked():
            return None
        return Swatch(self.w.value(), self.h.value(), self.st.value(), self.rw.value(), self.g.value())

    def _update(self):
        s = Swatch(self.w.value(), self.h.value(), self.st.value(), self.rw.value(), self.g.value())
        spg = s.stitches_per_gram
        self.result.setText(f"<b>{s.gauge.stitches:.1f} stitches × {s.gauge.rows:.1f} rows</b> per 10 cm<br>" +
                            (f"<b>{spg:.0f} stitches per gram</b>" if spg else "Weigh the swatch to estimate yarn use"))


class YarnDialog(QDialog):
    def __init__(self, yarn, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Yarn and test swatches")
        self.name = QLineEdit(yarn.name)
        self.plain = SwatchBox("Plain swatch", yarn.swatch, "Measure and weigh after resting. Enter the "
                               "stitches and rows of the whole piece you weigh.", yarn.swatch is not None)
        self.rib = SwatchBox("Rib swatch (optional)", yarn.rib_swatch,
                             "Used for the weight of welts and neckbands.", yarn.rib_swatch is not None)
        self.fi = SwatchBox("Fair isle swatch (optional)", yarn.fairisle_swatch,
                            "A two-colour swatch; its weight includes the floats.", yarn.fairisle_swatch is not None)
        lay = QVBoxLayout(self)
        f = QFormLayout()
        f.addRow("Yarn name", self.name)
        lay.addLayout(f)
        row = QHBoxLayout()
        for b in (self.plain, self.rib, self.fi):
            row.addWidget(b)
        lay.addLayout(row)
        lay.addWidget(_buttons(self))

    def apply(self, yarn):
        yarn.name = self.name.text().strip() or "Yarn"
        yarn.swatch, yarn.rib_swatch, yarn.fairisle_swatch = self.plain.value(), self.rib.value(), self.fi.value()


class ImageDialog(QDialog):
    """Choose which yarn colours an image is reduced to, with a preview in stitches."""

    def __init__(self, data: bytes, design, w: int, h: int, aspect: float, layer: ImageLayer | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Image to stitches")
        self.data, self.cells, self.aspect = data, (max(1, w), max(1, h)), aspect
        self.colours = copy.deepcopy(design.colours)        # may get suggested colours added
        self.first_new = len(self.colours)
        self.design = design
        self.list = QListWidget()
        self.dither = QCheckBox("Mix colours for shading (many colour changes)")
        self.lines = QCheckBox("Keep lines thinner than a stitch")
        self.cut = QCheckBox("Leave out the background around the picture")
        chosen = layer.colours if layer else None
        if layer:
            self.dither.setChecked(layer.dither)
            self.lines.setChecked(layer.keep_lines)
            self.cut.setChecked(layer.cut_background)
        self.count = Spin(2, 12, 4)
        suggest = QPushButton("Take colours from the image")
        suggest.clicked.connect(self._suggest)
        self.preview = QLabel()
        self.preview.setMinimumSize(360, 360)
        self.preview.setAlignment(Qt.AlignCenter)
        left = QVBoxLayout()
        left.addWidget(QLabel("Yarn colours to use"))
        left.addWidget(self.list)
        r = QHBoxLayout()
        r.addWidget(self.count)
        r.addWidget(suggest)
        left.addLayout(r)
        for w_ in (self.dither, self.lines, self.cut):
            left.addWidget(w_)
        top = QHBoxLayout()
        top.addLayout(left)
        top.addWidget(self.preview, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        self.box = _buttons(self)
        lay.addWidget(self.box)
        self._fill(set(chosen) if chosen else {c.id for c in self.colours})
        self.list.itemChanged.connect(self._render)
        for w_ in (self.dither, self.lines, self.cut):
            w_.toggled.connect(self._render)
        self._render()

    def _fill(self, checked):
        self.list.blockSignals(True)
        self.list.clear()
        for c in self.colours:
            it = QListWidgetItem(colour_icon(c.hex), c.name)
            it.setData(Qt.UserRole, c.id)
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if c.id in checked else Qt.Unchecked)
            self.list.addItem(it)
        self.list.blockSignals(False)

    def chosen(self) -> list[int]:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def _suggest(self):
        del self.colours[self.first_new:]
        nid = max((c.id for c in self.colours), default=-1) + 1
        yarn = self.design.yarns[0].id if self.design.yarns else ""
        new = [Colour(nid + k, f"Image {h}", h, yarn) for k, h in enumerate(suggest_colours(self.data, self.count.value()))]
        self.colours += new
        self._fill({c.id for c in new})
        self._render()

    def _render(self, *_):
        ids = self.chosen()
        self.box.button(QDialogButtonBox.Ok).setEnabled(bool(ids))
        if not ids:
            self.preview.clear()
            return
        w, h = self.cells
        q = quantise(self.data, w, h, [c for c in self.colours if c.id in ids], self.dither.isChecked(),
                     self.lines.isChecked(), self.cut.isChecked())
        hexes = {c.id: QColor(c.hex).rgba() for c in self.colours}
        img = QImage(w, h, QImage.Format_ARGB32)
        for r in range(h):
            for c in range(w):
                img.setPixel(c, h - 1 - r, hexes.get(int(q[r, c]), 0))
        k = min(360 / (w * self.aspect), 360 / h)
        self.preview.setPixmap(QPixmap.fromImage(img).scaled(
            max(1, int(w * self.aspect * k)), max(1, int(h * k)), Qt.IgnoreAspectRatio, Qt.FastTransformation))

    def apply(self, layer: ImageLayer):
        layer.colours, layer.dither = self.chosen(), self.dither.isChecked()
        layer.keep_lines, layer.cut_background = self.lines.isChecked(), self.cut.isChecked()

    def new_colours(self):
        """Suggested colours that were actually kept."""
        ids = set(self.chosen())
        return [c for c in self.colours[self.first_new:] if c.id in ids]


class CurveWidget(QWidget):
    """Half of the neckline; drag the points."""
    changed = Signal()

    def __init__(self, curve):
        super().__init__()
        self.pts = self._corners(curve)
        self.drag = None
        self.setMinimumSize(380, 340)

    @staticmethod
    def _corners(curve):
        return [list(map(float, p)) for p in sorted(curve)]

    def _pos(self, p) -> QPointF:       # opening fraction to the right, depth upwards
        w, h = self.width() - 40, self.height() - 40
        return QPointF(20 + p[1] * w, 20 + (1 - p[0]) * h)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("white"))
        path = QPainterPath(self._pos((0, 0)))
        prev = 0.0
        for t, f in self.pts:
            path.lineTo(self._pos((t, prev)))
            path.lineTo(self._pos((t, f)))
            prev = f
        path.lineTo(self._pos((1, prev)))
        body = QPainterPath(path)
        body.lineTo(QPointF(self.width(), 20))
        body.lineTo(QPointF(self.width(), self.height()))
        body.lineTo(QPointF(20, self.height()))
        p.fillPath(body, QColor("#dfe6ee"))
        p.setPen(QPen(QColor("#24375c"), 2))
        p.drawPath(path)
        p.setPen(QPen(QColor("#d6336c"), 1.5))
        p.setBrush(QColor("white"))
        for q in self.pts:
            p.drawEllipse(self._pos(q), 5, 5)
        p.setPen(QColor("#44464d"))
        p.drawText(QRectF(24, 2, 200, 16), Qt.AlignLeft, "centre front")
        p.end()

    def mousePressEvent(self, e):
        d = [(self._pos(q) - e.position()).manhattanLength() for q in self.pts]
        k = min(range(len(d)), key=d.__getitem__)
        self.drag = k if d[k] < 16 else None

    def mouseMoveEvent(self, e):
        if self.drag is None:
            return
        k, pts = self.drag, self.pts
        t = 1 - (e.position().y() - 20) / (self.height() - 40)
        f = (e.position().x() - 20) / (self.width() - 40)
        lo_t, hi_t = (pts[k - 1][0] if k else 0.0), (pts[k + 1][0] if k + 1 < len(pts) else 0.99)
        lo_f, hi_f = (pts[k - 1][1] if k else 0.02), (pts[k + 1][1] if k + 1 < len(pts) else 1.0)
        # The first point stays on the first neck row and the last at the full opening.
        pts[k][0] = 0.0 if k == 0 else min(max(t, lo_t), hi_t)
        pts[k][1] = 1.0 if k == len(pts) - 1 else min(max(f, lo_f), hi_f)
        self.update()
        self.changed.emit()

    def mouseReleaseEvent(self, e):
        self.drag = None


class NecklineDialog(QDialog):
    def __init__(self, curve, preview, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Neckline curve")
        self.curve = CurveWidget(curve or ROUNDED_CURVE)
        self.curve.changed.connect(lambda: preview(self.value()))
        self._preview = preview
        note = QLabel("Half of the rounded neck, from the centre front to the shoulder. Drag the points; "
                      "the chart follows. The width of the finished opening comes from the size.")
        note.setWordWrap(True)
        reset = QPushButton("Back to my drawn neckline")
        reset.clicked.connect(self._reset)
        lay = QVBoxLayout(self)
        lay.addWidget(note)
        lay.addWidget(self.curve, 1)
        lay.addWidget(reset)
        lay.addWidget(_buttons(self))

    def _reset(self):
        self.curve.pts = CurveWidget._corners(ROUNDED_CURVE)
        self.curve.update()
        self._preview(None)

    def value(self):
        pts = [list(p) for p in self.curve.pts]
        return None if pts == CurveWidget._corners(ROUNDED_CURVE) else pts


class CopyDialog(QDialog):
    """Copy the artwork of one panel to others."""

    def __init__(self, titles: dict[str, str], source: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Copy artwork from {titles[source]}")
        self.boxes = {n: QCheckBox(t) for n, t in titles.items() if n != source}
        self.mirror = QCheckBox("Mirror left to right")
        self.replace = QCheckBox("Replace the artwork that is there now")
        self.replace.setChecked(True)
        self.colours = QCheckBox("Also copy background and welt colours")
        self.colours.setChecked(True)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Copy to"))
        for b in (*self.boxes.values(), QLabel(""), self.mirror, self.replace, self.colours, _buttons(self)):
            lay.addWidget(b)

    def targets(self):
        return [n for n, b in self.boxes.items() if b.isChecked()]
