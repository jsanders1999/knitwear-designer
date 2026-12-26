"""Side panels. Each has refresh(), called after every change of the design."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFormLayout, QGridLayout,
                               QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem, QMenu,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..design.fairisle import allowed_widths, background, resize_motif
from ..design.model import (NONE, FairIsleLayer, ImageLayer, StitchLayer, VectorLayer, Yarn, new_id)
from ..design.transform import scale_artwork
from ..garment.engine import KEEP_SIZE, KEEP_STITCHES, NECKLINES
from ..templates import loader
from . import ask
from .dialogs import NecklineDialog, YarnDialog
from .widgets import ColourCombo, DSpin, MotifEditor, Spin, colour_icon


def _combo(items) -> QComboBox:
    c = QComboBox()
    for data, text in items:
        c.addItem(text, data)
    return c


def _wrap(text="") -> QLabel:
    l = QLabel(text)
    l.setWordWrap(True)
    return l


class GarmentPanel(QWidget):
    def __init__(self, doc):
        super().__init__()
        self.doc = doc
        self.template = _combo((t.id, t.name) for t in loader.load_all().values())
        self.garment = _combo((("jumper", "Jumper"), ("cardigan", "Cardigan")))
        self.size = QComboBox()
        self.neck = _combo(NECKLINES.items())
        self.polo = QCheckBox("Polo collar")
        self.sleeve = _combo((("long", "Long"), ("short", "Short")))
        self.welt = _combo((("rib", "Rib (ribber)"), ("hem", "Folded hem")))
        self.gauge = QComboBox()
        self.scaling = _combo(((KEEP_STITCHES, "Booklet stitch counts"), (KEEP_SIZE, "Booklet size in cm")))
        self.scaling.setToolTip("Booklet stitch counts: your swatch changes the finished size.\n"
                                "Booklet size in cm: stitches and rows are recalculated from your swatch.")
        self.body = DSpin(-30, 40, 0, " cm")
        self.slv = DSpin(-30, 40, 0, " cm")
        self.depth = DSpin(-10, 20, 0, " cm")
        self.width = DSpin(-10, 15, 0, " cm")
        self.curve = QPushButton("Edit curve…")
        self.follow = QCheckBox("Scale artwork when the size changes")
        self.follow.setChecked(True)
        self.info = _wrap()
        f = QFormLayout(self)
        for label, w in (("Pattern", self.template), ("Garment", self.garment), ("Size", self.size),
                         ("Neckline", self.neck), ("", self.polo), ("", self.curve), ("Sleeves", self.sleeve),
                         ("Welt", self.welt), ("Gauge from", self.gauge), ("Keep", self.scaling),
                         ("Body length", self.body), ("Sleeve length", self.slv), ("Neck depth", self.depth),
                         ("Neck width", self.width)):
            f.addRow(label, w)
        f.addRow(self.follow)
        f.addRow(self.info)
        for c in (self.template, self.garment, self.size, self.neck, self.sleeve, self.welt, self.gauge, self.scaling):
            c.activated.connect(lambda *_: self.apply())
        self.polo.toggled.connect(lambda *_: self.apply())
        for s, key in ((self.body, "body"), (self.slv, "sleeve"), (self.depth, "depth"), (self.width, "width")):
            s.valueChanged.connect(lambda *_, k=key: self.apply(k))
        self.curve.clicked.connect(self.edit_curve)

    def apply(self, key=""):
        d, g = self.doc.design, self.doc.design.garment
        before = (g.template_id, g.garment, g.size, g.scaling, d.gauge_yarn_id)
        old = {n: (s.width_cm, s.height_cm - s.welt_rows * s.gauge.row_h) for n, s in self.doc.shapes.items()}
        g.template_id = self.template.currentData()
        t = d.template()
        g.garment = self.garment.currentData()
        if g.garment not in t.garments():
            g.garment = t.garments()[0]
        g.size = self.size.currentData() if self.size.currentData() in t.sizes else t.sizes[0]
        g.neckline, g.polo = self.neck.currentData(), self.polo.isChecked() and self.neck.currentData() != "v"
        g.sleeve = self.sleeve.currentData()
        if g.sleeve not in t.sleeves(g.garment):
            g.sleeve = "long"
        g.welt, g.scaling = self.welt.currentData(), self.scaling.currentData()
        g.body_adjust_cm, g.sleeve_adjust_cm = self.body.value(), self.slv.value()
        g.neck_depth_adjust_cm, g.neck_width_adjust_cm = self.depth.value(), self.width.value()
        d.gauge_yarn_id = self.gauge.currentData() or ""
        # Lengthening or changing the neck or welt must not stretch the artwork.
        if self.follow.isChecked() and before != (g.template_id, g.garment, g.size, g.scaling, d.gauge_yarn_id):
            rescale(d, old)
        self.doc.commit("Change garment", key=f"garment-{key}" if key else "", outline=True)

    def change(self, edit, label):
        """Do an edit that may change the gauge, and let the artwork follow it."""
        d = self.doc.design
        old = {n: (s.width_cm, s.height_cm - s.welt_rows * s.gauge.row_h) for n, s in self.doc.shapes.items()}
        gauge = d.gauge()
        edit()
        if self.follow.isChecked() and d.gauge() != gauge:
            rescale(d, old)
        self.doc.commit(label, outline=True)

    def edit_curve(self):
        g = self.doc.design.garment

        def preview(curve):
            self.doc.design.garment.neck_curve = curve
            self.doc.touch(outline=True)
        dlg = NecklineDialog(g.neck_curve, preview, self)
        if dlg.exec():
            self.doc.design.garment.neck_curve = dlg.value()
            self.doc.commit("Edit neckline", outline=True)
        else:
            self.doc.rollback()

    def refresh(self):
        d, g = self.doc.design, self.doc.design.garment
        t = d.template()
        widgets = (self.template, self.garment, self.size, self.neck, self.polo, self.sleeve, self.welt, self.gauge,
                   self.scaling)
        blockers = [QSignalBlocker(w) for w in widgets]
        m = t.measurements.get(g.garment, {})
        chest = m.get("chest")
        self.size.clear()
        for i, s in enumerate(t.sizes):
            self.size.addItem(f"{s}  (chest {chest[i]:g} cm)" if chest and chest[i] else s, s)
        self.gauge.clear()
        self.gauge.addItem(f"Booklet ({t.gauge.stitches:g} × {t.gauge.rows:g})", "")
        for y in d.yarns:
            if y.swatch and y.swatch.is_valid():
                self.gauge.addItem(f"{y.name} ({y.swatch.gauge.stitches:.1f} × {y.swatch.gauge.rows:.1f})", y.id)
        for w, v in ((self.template, g.template_id), (self.garment, g.garment), (self.size, g.size),
                     (self.neck, g.neckline), (self.sleeve, g.sleeve), (self.welt, g.welt),
                     (self.gauge, d.gauge_yarn_id), (self.scaling, g.scaling)):
            w.setCurrentIndex(max(0, w.findData(v)))
        self.polo.setChecked(g.polo)
        self.polo.setEnabled(g.neckline != "v" and g.garment == "jumper")
        self.curve.setEnabled(g.neckline == "rounded")
        self.sleeve.setEnabled(len(t.sleeves(g.garment)) > 1)
        self.garment.setEnabled(len(t.garments()) > 1)
        for w, v in ((self.body, g.body_adjust_cm), (self.slv, g.sleeve_adjust_cm),
                     (self.depth, g.neck_depth_adjust_cm), (self.width, g.neck_width_adjust_cm)):
            w.show_value(v)
        del blockers
        b, s = self.doc.shapes["back"], self.doc.shapes["left_sleeve"]
        self.info.setText(
            f"<b>Back</b> {b.cols} stitches × {b.rows} rows, {b.width_cm:.1f} × {b.height_cm:.1f} cm<br>"
            f"<b>Sleeve</b> {s.cols} stitches × {s.rows} rows, {s.width_cm:.1f} × {s.height_cm:.1f} cm<br>"
            f"One stitch is {b.gauge.stitch_w * 10:.2f} mm wide and {b.gauge.row_h * 10:.2f} mm high")


def rescale(design, old):
    """Stretch shapes and images from the old panel sizes to the new ones. Panels that the garment
    does not have (the front of a cardigan) follow the back, so that they fit when they return."""
    shapes = design.shapes()
    new = {n: (s.width_cm, s.height_cm - s.welt_rows * s.gauge.row_h) for n, s in shapes.items()}
    for n, p in design.panels.items():
        k = n if n in old and n in new else "back"
        if min(old[k]) > 0:
            sx, sy = new[k][0] / old[k][0], new[k][1] / old[k][1]
            if abs(sx - 1) > 1e-6 or abs(sy - 1) > 1e-6:
                scale_artwork(p, sx, sy)


class ColourPanel(QWidget):
    def __init__(self, doc, state):
        super().__init__()
        self.doc, self.state = doc, state
        self.list = QListWidget()
        self.list.setMinimumHeight(120)
        self._shown = None
        self.list.currentItemChanged.connect(self._picked)
        self.list.itemDoubleClicked.connect(lambda *_: self.edit())
        add, edit, name, rm = (QPushButton(t) for t in ("Add", "Colour…", "Rename", "Delete"))
        add.clicked.connect(self.add)
        edit.clicked.connect(self.edit)
        name.clicked.connect(self.rename)
        rm.clicked.connect(self.remove)
        self.yarn = QComboBox()
        self.yarn.activated.connect(self._yarn)
        self.base, self.welt, self.band = ColourCombo(), ColourCombo("As the panel"), ColourCombo()
        self.base.picked.connect(lambda c: self._panel("base_colour", c, "Panel colour"))
        self.welt.picked.connect(lambda c: self._panel("welt_colour", c, "Welt colour"))
        self.band.picked.connect(self._band)
        self.welt.setToolTip("A welt colour covers the artwork on the welt")
        self.all = QCheckBox("Change panel and welt on all panels")
        lay = QVBoxLayout(self)
        lay.addWidget(self.list)
        row = QHBoxLayout()
        for b in (add, edit, name, rm):
            b.setMinimumWidth(40)
            row.addWidget(b)
        lay.addLayout(row)
        f = QFormLayout()
        f.addRow("Yarn of this colour", self.yarn)
        f.addRow("Panel", self.base)
        f.addRow("Welt", self.welt)
        f.addRow("Neckband", self.band)
        f.addRow(self.all)
        lay.addLayout(f)
        state.colourChanged.connect(self.refresh)

    def _picked(self, it, _=None):
        if it is not None:
            self.state.set_colour(it.data(Qt.UserRole))

    def current(self):
        return self.doc.design.colour(self.state.colour)

    def add(self):
        q = ask.colour(self, "New yarn colour")
        if q:
            c = self.doc.design.add_colour(f"Colour {len(self.doc.design.colours) + 1}", q)
            self.state.colour = c.id
            self.doc.commit("Add colour")

    def edit(self):
        c = self.current()
        if c:
            q = ask.colour(self, "Yarn colour", c.hex)
            if q:
                c.hex = q
                self.doc.commit("Change colour")

    def rename(self):
        c = self.current()
        if c:
            text = ask.text(self, "Rename colour", "Name", c.name)
            if text:
                c.name = text
                self.doc.commit("Rename colour")

    def remove(self):
        d, c = self.doc.design, self.current()
        if not c:
            return
        if len(d.colours) < 2 or c.id in d.used_colour_ids():
            ask.inform(self, "Colour in use", f"{c.name} is used in the design (possibly on another "
                                              "panel or a hidden layer), so it cannot be deleted.")
            return
        d.colours.remove(c)
        self.state.colour = d.colours[0].id
        self.doc.commit("Delete colour")

    def _yarn(self, *_):
        c = self.current()
        if c:
            c.yarn_id = self.yarn.currentData()
            self.doc.commit("Yarn of colour")

    def _panel(self, attr, colour, label):
        d = self.doc.design
        for n in (self.doc.shapes if self.all.isChecked() else [self.state.panel]):
            setattr(d.panels[n], attr, colour)
        self.doc.commit(label)

    def _band(self, colour):
        self.doc.design.neckband_colour = colour
        self.doc.commit("Neckband colour")

    def refresh(self):
        d = self.doc.design
        if d.colour(self.state.colour) is None and d.colours:
            self.state.colour = d.colours[0].id
        if d.colour(self.state.outline) is None:
            self.state.outline = NONE
        # Rebuilt only when it differs: refresh() also runs inside this list's own signals.
        want = [(c.id, c.name, c.hex) for c in d.colours]
        b = QSignalBlocker(self.list)
        if want != self._shown:
            self._shown = want
            self.list.clear()
            for c in d.colours:
                it = QListWidgetItem(colour_icon(c.hex), c.name)
                it.setData(Qt.UserRole, c.id)
                self.list.addItem(it)
        row = next((k for k, c in enumerate(d.colours) if c.id == self.state.colour), -1)
        if row != self.list.currentRow():
            self.list.setCurrentRow(row)
        del b
        self.yarn.clear()
        for y in d.yarns:
            self.yarn.addItem(y.name, y.id)
        c = self.current()
        self.yarn.setCurrentIndex(self.yarn.findData(c.yarn_id) if c else -1)
        p = d.panels[self.state.panel]
        self.base.refresh(d, p.base_colour)
        self.welt.refresh(d, p.welt_colour)
        self.band.refresh(d, d.neckband_colour)


CLOSED = ("polygon", "rect", "ellipse")


class ToolOptions(QWidget):
    """Thickness, fill and outline; also applied to the selected shapes."""

    def __init__(self, doc, state, select_tool):
        super().__init__()
        self.doc, self.state, self.select = doc, state, select_tool
        self.help = _wrap()
        self.thick = DSpin(0, 30, state.thickness, " cm", 0.25, 2)
        self.thick.setSpecialValueText("one stitch")
        self.fill = QCheckBox("Fill closed shapes")
        self.fill.setChecked(state.fill)
        self.outline = ColourCombo("No outline")
        self.brush = Spin(1, 40, state.brush, " stitches")
        self.recolour = QPushButton("Give selection the current colour")
        self.up, self.down = QPushButton("Bring forward"), QPushButton("Send back")
        f = QFormLayout(self)
        f.addRow(self.help)
        f.addRow("Line thickness", self.thick)
        f.addRow(self.fill)
        f.addRow("Outline", self.outline)
        f.addRow("Stitch brush", self.brush)
        f.addRow(self.recolour)
        row = QHBoxLayout()
        row.addWidget(self.up)
        row.addWidget(self.down)
        f.addRow(row)
        self.thick.valueChanged.connect(self._thick)
        self.fill.toggled.connect(self._fill)
        self.outline.picked.connect(self._outline)
        self.brush.valueChanged.connect(lambda v: setattr(state, "brush", v))
        self.recolour.clicked.connect(self._recolour)
        self.up.clicked.connect(lambda: self.select.restack(True))
        self.down.clicked.connect(lambda: self.select.restack(False))

    def _shapes(self, closed=False):
        """The selected shapes. While another tool is active the settings are for the next shape."""
        if self.select.canvas.tool is not self.select:
            return []
        return [o for l, o in self.select.items() if o is not l and (not closed or o.kind in CLOSED)]

    def _thick(self, v):
        self.state.thickness = v
        shapes = self._shapes()
        for s in shapes:
            s.thickness_cm = v
        if shapes:
            self.doc.commit("Line thickness", key="thickness")

    def _fill(self, on):
        self.state.fill = on
        shapes = self._shapes(closed=True)
        for s in shapes:
            s.fill = (self.state.colour if s.fill == NONE else s.fill) if on else NONE
            if s.fill == NONE and s.stroke == NONE:
                s.stroke = self.state.colour
        if shapes:
            self.doc.commit("Fill")

    def _outline(self, c):
        self.state.outline = c
        shapes = self._shapes(closed=True)
        for s in shapes:
            s.stroke = c
            if s.fill == NONE and c == NONE:
                s.fill = self.state.colour
        if shapes:
            self.doc.commit("Outline")

    def _recolour(self):
        shapes = self._shapes()
        for s in shapes:
            if s.kind in ("line", "freehand") or s.fill == NONE:
                s.stroke = self.state.colour
            else:
                s.fill = self.state.colour
        if shapes:
            self.doc.commit("Recolour")

    def show_selection(self):
        shapes, closed = self._shapes(), self._shapes(closed=True)
        if shapes:
            self.thick.show_value(shapes[-1].thickness_cm)
            if closed:
                s = closed[-1]
                b = QSignalBlocker(self.fill)
                self.fill.setChecked(s.fill != NONE)
                del b
                self.outline.refresh(self.doc.design, s.stroke)
        else:
            self.thick.show_value(self.state.thickness)
            b = QSignalBlocker(self.fill)
            self.fill.setChecked(self.state.fill)
            del b
            self.outline.refresh(self.doc.design, self.state.outline)
        self.recolour.setEnabled(bool(shapes))
        for w in (self.up, self.down):
            w.setEnabled(len(shapes) == 1 and len(self.state.selection) == 1)

    refresh = show_selection


class LayerPanel(QWidget):
    editImage = Signal(object)
    addImage = Signal()

    KINDS = {VectorLayer: "shapes", StitchLayer: "stitches", FairIsleLayer: "fair isle", ImageLayer: "image"}

    def __init__(self, doc, state):
        super().__init__()
        self.doc, self.state = doc, state
        self.list = QListWidget()
        self.list.setMinimumHeight(110)
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.currentItemChanged.connect(self._picked)
        self.list.itemChanged.connect(self._edited)
        add = QPushButton("Add")
        menu = QMenu(add)
        menu.addAction("Fair isle", self.add_fairisle)
        menu.addAction("Shapes", lambda: self._add(VectorLayer(name="Shapes")))
        menu.addAction("Stitches", lambda: self._add(StitchLayer(name="Stitches")))
        menu.addAction("Image…", self.addImage.emit)
        add.setMenu(menu)
        up, down, rm = QPushButton("Up"), QPushButton("Down"), QPushButton("Delete")
        up.clicked.connect(lambda: self._shift(1))
        down.clicked.connect(lambda: self._shift(-1))
        rm.clicked.connect(self._remove)
        self.image = QPushButton("Image size and colours…")
        self.image.clicked.connect(lambda: self.editImage.emit(self.layer()))
        # Fair isle settings
        self.fi = QWidget()
        g = QGridLayout(self.fi)
        g.setContentsMargins(0, 0, 0, 0)
        self.cols, self.rows = QComboBox(), Spin(1, 200, 8)
        self.start, self.height = Spin(0, 1000, 0), Spin(0, 1000, 24)
        self.height.setSpecialValueText("up to the top")
        self.offset = Spin(-24, 24, 0)
        for k, (t, w) in enumerate((("Repeat width", self.cols), ("Repeat rows", self.rows),
                                    ("Starts at row", self.start), ("Rows covered", self.height),
                                    ("Shift sideways", self.offset))):
            g.addWidget(QLabel(t), k, 0)
            g.addWidget(w, k, 1)
        self.start.setToolTip("Rows above the welt")
        whole = QPushButton("Cover the whole panel")
        whole.clicked.connect(self._whole)
        g.addWidget(whole, 5, 0, 1, 2)
        self.motif = MotifEditor()
        g.addWidget(QLabel("One repeat (edits every copy)"), 6, 0, 1, 2)
        g.addWidget(self.motif, 7, 0, 1, 2)
        self.motif.painted.connect(self._paint)
        self.motif.finished.connect(lambda: self.doc.commit("Edit motif"))
        self.cols.activated.connect(lambda *_: self._resize())
        self.rows.valueChanged.connect(lambda *_: self._resize())
        for w, a in ((self.start, "start_row"), (self.height, "height"), (self.offset, "offset")):
            w.valueChanged.connect(lambda v, a=a: self._set(a, v))
        lay = QVBoxLayout(self)
        lay.addWidget(self.list)
        row = QHBoxLayout()
        for b in (add, up, down, rm):
            b.setMinimumWidth(40)
            row.addWidget(b)
        lay.addLayout(row)
        lay.addWidget(self.image)
        lay.addWidget(self.fi)

    def panel(self):
        return self.doc.design.panels[self.state.panel]

    def layer(self):
        return self.doc.layer(self.state.panel, self.state.layer_id)

    def _picked(self, it, _=None):
        if it is not None:
            self.state.layer_id = it.data(Qt.UserRole)
            self.state.selection = [s for s in self.state.selection if s[0] == self.state.layer_id]
            self.doc.changed.emit()

    def _edited(self, it):
        l = self.doc.layer(self.state.panel, it.data(Qt.UserRole))
        if l:
            l.visible, l.name = it.checkState() == Qt.Checked, it.text().strip() or l.name
            self.doc.commit("Layer")

    def _add(self, l):
        self.panel().layers.append(l)
        self.state.layer_id, self.state.selection = l.id, []
        self.doc.commit("Add layer")

    def add_fairisle(self):
        base = self.panel().base_colour
        contrast = self.state.colour
        if contrast == base:
            contrast = next((c.id for c in self.doc.design.colours if c.id != base), base)
        m = np.full((8, 8), base, np.int16)
        for r, cells in enumerate(((3, 4), (2, 5), (1, 6), (0, 7), (0, 7), (1, 6), (2, 5), (3, 4))):
            m[r, list(cells)] = contrast
        self._add(FairIsleLayer(name="Fair isle", motif=m, start_row=10, height=24))

    def _shift(self, d):
        ls, l = self.panel().layers, self.layer()
        if l:
            k = ls.index(l)
            if 0 <= k + d < len(ls):
                ls[k], ls[k + d] = ls[k + d], ls[k]
                self.doc.commit("Layer order")

    def _remove(self):
        l = self.layer()
        if l:
            self.panel().layers.remove(l)
            self.state.layer_id, self.state.selection = None, []
            self.doc.commit("Delete layer")

    def _set(self, attr, v):
        l = self.layer()
        if isinstance(l, FairIsleLayer):
            setattr(l, attr, v)
            self.doc.commit("Fair isle settings", key=f"fi-{attr}-{l.id}")

    def _resize(self):
        l = self.layer()
        if isinstance(l, FairIsleLayer):
            l.motif = resize_motif(l.motif, self.cols.currentData() or l.motif.shape[1], self.rows.value())
            self.doc.commit("Resize repeat", key=f"fi-size-{l.id}")

    def _whole(self):
        l = self.layer()
        if isinstance(l, FairIsleLayer):
            l.start_row, l.height = 0, 0
            self.doc.commit("Cover panel")

    def _paint(self, r, c, back):
        l = self.layer()
        if isinstance(l, FairIsleLayer):
            l.motif[r, c] = background(l.motif, r, self.panel().base_colour) if back else self.state.colour
            self.doc.touch(self.state.panel)
            self.motif.update()

    def refresh(self):
        if self.layer() is None:
            self.state.layer_id = None
        # Rebuilt only when it differs: refresh() also runs inside this list's own signals.
        layers = list(reversed(self.panel().layers))
        want = [(l.id, l.name, l.visible) for l in layers]
        have = [(it.data(Qt.UserRole), it.text(), it.checkState() == Qt.Checked)
                for it in map(self.list.item, range(self.list.count()))]
        b = QSignalBlocker(self.list)
        if want != have:
            self.list.clear()
            for l in layers:
                it = QListWidgetItem(l.name)
                it.setToolTip(self.KINDS[type(l)])
                it.setData(Qt.UserRole, l.id)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
                it.setCheckState(Qt.Checked if l.visible else Qt.Unchecked)
                self.list.addItem(it)
        row = next((k for k, l in enumerate(layers) if l.id == self.state.layer_id), -1)
        if row != self.list.currentRow():
            self.list.setCurrentRow(row)
        del b
        l = self.layer()
        self.image.setVisible(isinstance(l, ImageLayer))
        self.fi.setVisible(isinstance(l, FairIsleLayer))
        if isinstance(l, FairIsleLayer):
            rows, cols = l.motif.shape
            widths = allowed_widths(self.doc.design.machine.repeat)
            self.cols.clear()
            for w in sorted(set(widths) | {cols}):
                self.cols.addItem(f"{w} stitches", w)
            self.cols.setCurrentIndex(self.cols.findData(cols))
            for w, v in ((self.rows, rows), (self.start, l.start_row), (self.height, l.height), (self.offset, l.offset)):
                w.show_value(v)
            d = self.doc.design
            self.motif.show_motif(l.motif, {c.id: c.hex for c in d.colours}, self.doc.shapes[self.state.panel].gauge.aspect)


class YarnPanel(QWidget):
    """Yarns with their swatches, and the estimate per colour."""

    def __init__(self, doc, change):
        super().__init__()
        self.doc, self.change = doc, change     # change: GarmentPanel.change
        self.list = QListWidget()
        self.list.setMaximumHeight(90)
        self.list.itemDoubleClicked.connect(lambda *_: self.edit())
        add, edit, rm = QPushButton("Add yarn"), QPushButton("Swatch…"), QPushButton("Delete")
        add.clicked.connect(self.add)
        edit.clicked.connect(self.edit)
        rm.clicked.connect(self.remove)
        self.waste = DSpin(0, 100, 10, " %", 1, 0)
        self.waste.valueChanged.connect(self._waste)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Colour", "Stitches", "Yarn"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setMinimumHeight(150)
        self.note = _wrap()
        lay = QVBoxLayout(self)
        lay.addWidget(self.list)
        row = QHBoxLayout()
        for b in (add, edit, rm):
            row.addWidget(b)
        lay.addLayout(row)
        f = QFormLayout()
        f.addRow("Extra for waste", self.waste)
        lay.addLayout(f)
        lay.addWidget(self.table)
        lay.addWidget(self.note)

    def _current(self):
        k = self.list.currentRow()
        ys = self.doc.design.yarns
        return ys[k] if 0 <= k < len(ys) else (ys[0] if ys else None)

    def add(self):
        y = Yarn(new_id(), f"Yarn {len(self.doc.design.yarns) + 1}")
        dlg = YarnDialog(y, self)
        if dlg.exec():
            dlg.apply(y)
            self.doc.design.yarns.append(y)
            self.doc.commit("Add yarn")

    def edit(self):
        y, d = self._current(), self.doc.design
        if y is None:
            return self.add()
        had = y.swatch is not None
        dlg = YarnDialog(y, self)
        if dlg.exec():
            def edit():
                dlg.apply(y)
                if y.swatch and not had and not d.gauge_yarn_id:
                    d.gauge_yarn_id = y.id      # the first swatch sets the gauge
                if not y.swatch and d.gauge_yarn_id == y.id:
                    d.gauge_yarn_id = ""
            self.change(edit, "Yarn swatch")

    def remove(self):
        d, y = self.doc.design, self._current()
        if y is None:
            return
        if len(d.yarns) < 2 or any(c.yarn_id == y.id for c in d.colours):
            ask.inform(self, "Yarn in use", f"{y.name} still has colours. Give those colours another yarn first.")
            return
        def edit():
            d.yarns.remove(y)
            if d.gauge_yarn_id == y.id:
                d.gauge_yarn_id = ""
        self.change(edit, "Delete yarn")

    def _waste(self, v):
        self.doc.design.waste_percent = v
        self.doc.commit("Waste", key="waste")

    def refresh(self):
        d = self.doc.design
        k = max(0, self.list.currentRow())
        self.list.clear()
        for y in d.yarns:
            spg = y.swatch.stitches_per_gram if y.swatch else None
            self.list.addItem(f"{y.name}: " + (f"{spg:.0f} stitches per gram" if spg else
                                               "swatch not weighed" if y.swatch else "no swatch yet"))
        self.list.setCurrentRow(min(k, len(d.yarns) - 1))
        self.waste.show_value(d.waste_percent)

    def show_usage(self, usages):
        d = self.doc.design
        self.table.setRowCount(len(usages) + 1)
        total, missing = 0.0, False
        for r, u in enumerate(usages):
            c = d.colour(u.colour_id)
            it = QTableWidgetItem(colour_icon(c.hex if c else "#fff"), c.name if c else "?")
            self.table.setItem(r, 0, it)
            self._num(r, 1, f"{u.stitches:,}")
            self._num(r, 2, "–" if u.grams is None else f"{math.ceil(u.grams)} g")
            total += u.grams or 0
            missing |= u.grams is None
        r = len(usages)
        self.table.setItem(r, 0, QTableWidgetItem("Total"))
        self._num(r, 1, f"{sum(u.stitches for u in usages):,}")
        self._num(r, 2, "–" if missing else f"{math.ceil(total)} g")
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.note.setText("Whole garment including the neckband and waste." + (
            " Enter the size and weight of a test swatch to see grams." if missing else ""))

    def _num(self, r, c, text):
        it = QTableWidgetItem(text)
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.table.setItem(r, c, it)
