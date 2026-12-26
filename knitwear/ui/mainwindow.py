"""Main window: menus, tool bar, panel tabs and docks."""
from __future__ import annotations

import traceback
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDialog, QDockWidget,
                               QFileDialog, QHBoxLayout, QLabel, QListWidget, QMainWindow, QPushButton, QScrollArea, QTabBar,
                               QToolBar, QVBoxLayout, QWidget)
from shiboken6 import isValid

from ..design import fairisle
from ..design.images import image_size, load_image
from ..design.model import Design, FairIsleLayer, ImageLayer, PanelDesign, new_id
from ..design.transform import mirror_in_panel, mirror_layers
from ..storage import export, project
from ..yarn.estimate import estimate
from . import ask
from .canvas import Canvas
from .dialogs import CopyDialog, ImageDialog
from .docks import ColourPanel, GarmentPanel, LayerPanel, ToolOptions, YarnPanel
from .document import Document
from .preview import PreviewWindow
from .state import UiState
from .tools import ALL_TOOLS, Select, StitchTool

FILTER = "Knitwear design (*.zip)"
OPEN_FILTER = "Knitwear design (*.zip *.knit)"      # .knit: the name used at first for the same zip file


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("knitwear-designer", "knitwear-designer")
        self.doc = Document()
        self.state = UiState()
        self.canvas = Canvas(self.doc, self.state)
        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        self.tabs.currentChanged.connect(self._tab)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 6, 0)
        row.addWidget(self.tabs, 1)
        self.preview = None                 # the 3D window, made when it is first opened
        self.ghosts = QCheckBox("Attached pieces")
        self.ghosts.setToolTip("Show the pieces that are sewn to this one, laid against its seams (A)")
        self.ghost_depth = QComboBox()
        for cm in (5, 10, 20, 40):
            self.ghost_depth.addItem(f"{cm} cm", cm)
        self.ghost_depth.setToolTip("How much of the attached pieces is shown")
        row.addWidget(self.ghosts)
        row.addWidget(self.ghost_depth)
        show = QPushButton("3D preview")
        show.setToolTip("See the pieces sewn together, from all sides (Ctrl+3)")
        show.clicked.connect(self.show_preview)
        row.addWidget(show)
        lay.addLayout(row)
        lay.addWidget(self.canvas, 1)
        self.setCentralWidget(w)

        self.tools = {t.name: t(self.canvas) for t in ALL_TOOLS}
        self.garment = GarmentPanel(self.doc)
        self.colours = ColourPanel(self.doc, self.state)
        self.options = ToolOptions(self.doc, self.state, self.tools["select"])
        self.layers = LayerPanel(self.doc, self.state)
        self.yarns = YarnPanel(self.doc, self.garment.change)
        self.checks = QListWidget()
        self.checks.setWordWrap(True)
        self.checks.setMinimumHeight(90)
        left = Qt.LeftDockWidgetArea
        right = Qt.RightDockWidgetArea
        self.docks = [self._dock("Garment", self.garment, left), self._dock("Yarn and swatches", self.yarns, left),
                      self._dock("Tool", self.options, left), self._dock("Colours", self.colours, right),
                      self._dock("Layers", self.layers, right), self._dock("Checks", self.checks, right)]
        self.tabifyDockWidget(self.docks[0], self.docks[1])
        self.docks[0].raise_()
        self.tabifyDockWidget(self.docks[4], self.docks[5])
        self.docks[4].raise_()
        self.resizeDocks([self.docks[0], self.docks[2]], [560, 290], Qt.Vertical)
        self.resizeDocks([self.docks[3], self.docks[4]], [330, 520], Qt.Vertical)

        self.ghosts.setChecked(self.settings.value("ghosts", "false") == "true")
        k = self.ghost_depth.findText(f"{self.settings.value('ghost_depth', 10)} cm")
        self.ghost_depth.setCurrentIndex(k if k >= 0 else self.ghost_depth.findData(10))
        self._ghosts()
        self.ghosts.toggled.connect(self._ghosts)
        self.ghost_depth.currentIndexChanged.connect(self._ghosts)
        self.where = QLabel()
        self.statusBar().addPermanentWidget(self.where)
        self.canvas.hovered.connect(self.where.setText)
        self.canvas.message.connect(lambda t: self.statusBar().showMessage(t, 8000))
        self.canvas.selectionChanged.connect(self.options.show_selection)
        self.canvas.layerActivated.connect(lambda _: self.layers.refresh())
        self.layers.addImage.connect(self.import_image)
        self.layers.editImage.connect(self.edit_image)
        self.state.colourChanged.connect(self.canvas.update)

        self._actions()
        self.later = QTimer(self, singleShot=True, interval=120)
        self.later.timeout.connect(self._slow_refresh)
        self.doc.changed.connect(self.refresh)
        self.doc.previewed.connect(self.later.start)
        self.doc.undo.cleanChanged.connect(self._title)
        self.resize(1440, 900)
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        self.refresh()
        self.use_tool("select")

    def settle(self):
        """Finish what is being drawn or typed, before the design is saved, exported or replaced."""
        self.canvas.tool.finish()
        w = QApplication.focusWidget()
        if isinstance(w, QAbstractSpinBox) and self.isAncestorOf(w):
            w.interpretText()

    # ---- construction -----------------------------------------------------------------------
    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setObjectName(title)
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        s.setMinimumWidth(max(330, widget.minimumSizeHint().width() + 24))
        s.setWidget(widget)
        d.setWidget(s)
        self.addDockWidget(area, d)
        return d

    def _action(self, menu, text, slot, key=None, checkable=False, checked=False):
        a = QAction(text, self, checkable=checkable)
        if key:
            a.setShortcut(QKeySequence(key))
        if checkable:
            a.setChecked(checked)
            a.toggled.connect(slot)
        else:
            a.triggered.connect(lambda *_: slot())
        menu.addAction(a)
        return a

    def _actions(self):
        m = self.menuBar().addMenu("&File")
        self._action(m, "&New", self.new, QKeySequence.New)
        self._action(m, "&Open…", self.open, QKeySequence.Open)
        self._action(m, "&Save", self.save, QKeySequence.Save)
        self._action(m, "Save &as…", self.save_as, "Ctrl+Shift+S")
        m.addSeparator()
        self._action(m, "Import &image…", self.import_image, "Ctrl+I")
        m.addSeparator()
        self._action(m, "Export charts as &PDF…", self.export_pdf, "Ctrl+E")
        self._action(m, "Export this panel as P&NG…", self.export_png)
        self._action(m, "Export p&unchcard…", self.export_card)
        m.addSeparator()
        self._action(m, "&Quit", self.close, QKeySequence.Quit)

        m = self.menuBar().addMenu("&Edit")
        u = self._action(m, "&Undo", lambda: self._undo(self.doc.undo.undo), QKeySequence.Undo)
        r = self._action(m, "&Redo", lambda: self._undo(self.doc.undo.redo))
        r.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        self.undo_action, self.redo_action = u, r
        self.doc.undo.indexChanged.connect(self._undo_state)
        self._undo_state()
        m.addSeparator()
        sel = self.tools["select"]
        self._action(m, "&Duplicate selection", lambda: (self.settle(), sel.duplicate()), "Ctrl+D")
        self._action(m, "De&lete selection", lambda: (self.settle(), sel.delete()), QKeySequence.Delete)
        m.addSeparator()
        self._action(m, "&Copy artwork to other panels…", self.copy_artwork)
        self._action(m, "&Mirror this panel's artwork", self.mirror_panel)

        m = self.menuBar().addMenu("&View")
        self._action(m, "&Fit panel", lambda: (self._end_stroke(), self.canvas.fit()), "Ctrl+0")
        self._action(m, "Zoom &in", lambda: self.canvas.zoom(1.25), QKeySequence.ZoomIn)
        self._action(m, "Zoom &out", lambda: self.canvas.zoom(0.8), QKeySequence.ZoomOut)
        self._action(m, "&Grid", self._grid, "Ctrl+G", True, True)
        self._action(m, "&Attached pieces", self.ghosts.toggle, "A")
        self._action(m, "&3D preview", self.show_preview, "Ctrl+3")
        self.purl = self._action(m, "&Purl side (as on the machine)", self.canvas.set_flip, None, True, False)
        m.addSeparator()
        for d in self.docks:
            m.addAction(d.toggleViewAction())

        bar = QToolBar("Tools")
        bar.setObjectName("Tools")
        bar.setMovable(False)
        self.addToolBar(bar)
        group = QActionGroup(self)
        self.tool_actions = {}
        for t in ALL_TOOLS:
            a = QAction(t.label, self, checkable=True)
            a.setShortcut(QKeySequence(t.key_hint))
            a.setToolTip(f"{t.label} ({t.key_hint})\n{t.help}")
            a.triggered.connect(lambda *_, n=t.name: self.use_tool(n))
            group.addAction(a)
            bar.addAction(a)
            self.tool_actions[t.name] = a

    # ---- refresh -----------------------------------------------------------------------------
    def refresh(self):
        names = list(self.doc.shapes)
        if self.state.panel not in names:
            self.state.panel = "front" if "front" in names else "left_front"
            self.state.layer_id, self.state.selection = None, []
            self.canvas.fit_later()
        if [self.tabs.tabData(i) for i in range(self.tabs.count())] != names:
            self.tabs.blockSignals(True)
            while self.tabs.count():
                self.tabs.removeTab(0)
            for n in names:
                self.tabs.setTabData(self.tabs.addTab(self.doc.shapes[n].title), n)
            self.tabs.blockSignals(False)
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(names.index(self.state.panel))
        self.tabs.blockSignals(False)
        for d in (self.garment, self.colours, self.options, self.layers, self.yarns):
            d.refresh()
        self._title()
        self.canvas.update()
        self.later.start()

    def _slow_refresh(self):
        d, shapes, ras = self.doc.design, self.doc.shapes, self.doc.rasters()
        self.yarns.show_usage(estimate(d, shapes, ras))
        msgs = []
        for n, s in shapes.items():
            if s.cols > d.machine.needles:
                msgs.append(f"{s.title}: {s.cols} stitches do not fit on {d.machine.needles} needles.")
            msgs += [f"{s.title}: {w}" for w in s.warnings]
            fair = [l for l in d.panels[n].layers if isinstance(l, FairIsleLayer) and l.visible]
            for k, l in enumerate(fair):
                found = fairisle.layer_problems(l, s, ras[n], d.machine, tuple(fair[k + 1:]))
                msgs += [f"{s.title}, {l.name}: {t}" for t in found]
        msgs += fairisle.seam_problems(d.panels, shapes)
        self.checks.clear()
        self.checks.addItems(msgs or ["No problems found."])
        self.docks[5].setWindowTitle(f"Checks ({len(msgs)})" if msgs else "Checks")

    def _title(self, *_):
        if isValid(self.doc.undo):
            self.setWindowTitle(f"{'' if self.doc.undo.isClean() else '• '}{self._name()} – Knitwear designer")

    def _name(self):
        return Path(self.doc.path).stem if self.doc.path else self.doc.design.name

    def _tab(self, i):
        n = self.tabs.tabData(i)
        if n and n != self.state.panel:
            self.canvas.tool.finish()
            self.state.panel, self.state.layer_id, self.state.selection = n, None, []
            self._top_layer()
            self.canvas.fit_later()
            self.refresh()

    def use_tool(self, name):
        if self.canvas.tool:
            self.canvas.tool.finish()
        self.canvas.tool = self.tools[name]
        if not isinstance(self.canvas.tool, Select):
            self.state.selection = []
        self.tool_actions[name].setChecked(True)
        self.options.help.setText(f"<b>{self.canvas.tool.label}</b>: {self.canvas.tool.help}")
        self.options.show_selection()
        self.canvas.update_cursor()
        self.canvas.update()

    def _undo_state(self, *_):
        s = self.doc.undo
        if not isValid(s):      # Qt still reports changes while it takes the window apart
            return
        self.undo_action.setEnabled(s.canUndo())
        self.undo_action.setText(f"&Undo {s.undoText()}".strip())
        self.redo_action.setEnabled(s.canRedo())
        self.redo_action.setText(f"&Redo {s.redoText()}".strip())

    def _undo(self, step):
        self.settle()       # never pull the design from under a drag
        s = self.doc.undo
        k = s.index()
        step()
        # The selection counts shapes by position, so it must not outlive a change of positions.
        sel = self.tools["select"]
        moved = s.text(min(k, s.index())) == "Change order"
        self.state.selection = [] if moved else [i for i in self.state.selection if sel.item(i)]
        self.options.show_selection()

    def _end_stroke(self):
        """Finish a pencil stroke before the chart moves away under it."""
        if isinstance(self.canvas.tool, StitchTool):
            self.canvas.tool.finish()

    def _ghosts(self, *_):
        self._end_stroke()
        on = self.ghosts.isChecked()
        self.ghost_depth.setEnabled(on)
        self.canvas.set_ghosts(on, self.ghost_depth.currentData())

    def show_preview(self, *_):
        if self.preview is None:
            self.preview = PreviewWindow(self.doc, self)
        self.preview.show()
        self.preview.raise_()
        self.preview.activateWindow()

    def _grid(self, on):
        self.canvas.show_grid = on
        self.canvas.update()

    # ---- files -------------------------------------------------------------------------------
    def _error(self, title, exc):
        ask.warn(self, title, str(exc) or exc.__class__.__name__)

    def _dir(self):
        return self.settings.value("dir", str(Path.home()))

    def confirm_discard(self) -> bool:
        self.settle()
        if self.doc.undo.isClean():
            return True
        save = ask.save_first(self)
        return self.save() if save else save is False

    def _opened(self):
        self.state.layer_id, self.state.selection = None, []
        self.state.panel = "front" if "front" in self.doc.shapes else "left_front"
        self._top_layer()
        self.refresh()

    def _top_layer(self):
        layers = self.canvas.panel.layers
        self.state.layer_id = layers[-1].id if layers else None

    def new(self):
        if self.confirm_discard():
            self.doc.open(Design.new())
            self._opened()

    def open(self):
        if not self.confirm_discard():
            return
        p, _ = QFileDialog.getOpenFileName(self, "Open design", self._dir(), OPEN_FILTER)
        if p:
            self.open_path(p)

    def open_path(self, p):
        try:
            d = project.load(p)
        except project.ProjectError as e:
            return self._error("Cannot open this design", e)
        self.settings.setValue("dir", str(Path(p).parent))
        self.doc.open(d, p)
        self._opened()

    def save(self) -> bool:
        self.settle()
        if not self.doc.path or str(self.doc.path).lower().endswith(".knit"):
            return self.save_as()       # an old design continues as .zip; the .knit file stays as it is
        return self._write(self.doc.path)

    def save_as(self) -> bool:
        self.settle()
        p = self._ask("Save design", f"{self._name()}.zip", FILTER, ".zip")
        return self._write(p) if p else False

    def _ask(self, title, name, flt, ext):
        p, _ = QFileDialog.getSaveFileName(self, title, str(Path(self._dir()) / name.replace("/", "-")), flt)
        if p and not p.lower().endswith(ext):
            p += ext
            if Path(p).exists() and not ask.confirm(self, title, f"{Path(p).name} exists. Replace it?"):
                return None
        return p or None

    def _write(self, p) -> bool:
        self.doc.design.name = Path(p).stem
        try:
            project.save(self.doc.design, p)
        except (OSError, project.ProjectError) as e:
            self._error("The design was not saved", e)
            return False
        self.settings.setValue("dir", str(Path(p).parent))
        self.doc.path = p
        self.doc.undo.setClean()
        self._title()
        self.statusBar().showMessage(f"Saved {p}", 5000)
        return True

    def import_image(self):
        self.settle()
        p, _ = QFileDialog.getOpenFileName(self, "Import image", self._dir(),
                                           "Images (*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff)")
        if not p:
            return
        try:
            data = load_image(p)
            iw, ih = image_size(data)
        except (OSError, ValueError) as e:
            return self._error("Cannot use this image", e)
        self.place_image(data, iw, ih, Path(p).stem)

    def place_image(self, data, iw, ih, name):
        s = self.canvas.shape
        l = ImageLayer(name=name, image_key=new_id(), w=s.width_cm, h=s.width_cm * ih / iw)
        dlg = ImageDialog(data, self.doc.design, self.canvas.panel, s, l, self)
        ok = dlg.exec() == QDialog.Accepted
        dlg.deleteLater()               # it is still usable until this function returns
        if not ok:
            return
        d = self.doc.design
        d.colours += dlg.new_colours()
        dlg.apply(l)
        d.images[l.image_key] = data
        self.canvas.panel.layers.append(l)
        self.state.layer_id = l.id
        self.use_tool("select")
        self.state.selection = [(l.id, None)]
        self.doc.commit("Import image")

    def edit_image(self, l):
        d = self.doc.design
        if not isinstance(l, ImageLayer) or l.image_key not in d.images:
            return
        dlg = ImageDialog(d.images[l.image_key], d, self.canvas.panel, self.canvas.shape, l, self)
        ok = dlg.exec() == QDialog.Accepted
        dlg.deleteLater()
        if ok:
            d.colours += dlg.new_colours()
            dlg.apply(l)
            self.doc.commit("Image size and colours")

    def _ask_side(self):
        """Which side the chart shows; None when cancelled."""
        items = ["Right side (as worn)", "Purl side (as you see it on the machine)"]
        k = ask.choose(self, "Chart side", "Draw the charts from the", items, 1 if self.canvas.flip else 0)
        return None if k is None else k == 1

    def export_pdf(self):
        self.settle()
        side = self._ask_side()
        p = side is not None and self._ask("Export charts", f"{self._name()}.pdf", "PDF (*.pdf)", ".pdf")
        if p:
            self._export(lambda: export.export_pdf(self.doc.design, self.doc.shapes, self.doc.rasters(), p, mirror=side), p)

    def export_png(self):
        self.settle()
        side = self._ask_side()
        n = self.state.panel
        p = side is not None and self._ask("Export panel", f"{self._name()} {n}.png", "PNG (*.png)", ".png")
        if p:
            self._export(lambda: export.export_png(self.doc.design, n, self.doc.shapes[n], self.doc.raster(n), p, mirror=side), p)

    def export_card(self):
        self.settle()
        l = self.doc.layer(self.state.panel, self.state.layer_id)
        if not isinstance(l, FairIsleLayer):
            ask.inform(self, "Export punchcard", "Choose a fair isle layer in the Layers panel first.")
            return
        try:
            card = fairisle.punchcard(l, self.doc.design.machine)
        except ValueError as e:
            return self._error("No punchcard for this motif", e)
        p = self._ask("Export punchcard", f"{self._name()} {l.name}.png", "PNG (*.png)", ".png")
        if p:
            names = {c.id: c.name for c in self.doc.design.colours}
            first = self.canvas.shape.welt_rows + l.start_row + 1
            self._export(lambda: export.export_punchcard_png(card, p, names, l.name, first), p)

    def _export(self, job, p):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            job()
        except Exception as e:      # show it; the design itself is untouched
            traceback.print_exc()
            QApplication.restoreOverrideCursor()
            return self._error("Export failed", e)
        QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"Exported {p}", 8000)

    # ---- artwork -----------------------------------------------------------------------------
    def copy_artwork(self):
        self.settle()
        dlg = CopyDialog({n: s.title for n, s in self.doc.shapes.items()}, self.state.panel, self)
        if dlg.exec() and dlg.targets():
            self.copy_to(dlg.targets(), dlg.mirror.isChecked(), dlg.replace.isChecked(), dlg.colours.isChecked())

    def copy_to(self, targets, mirror, replace, colours):
        src: PanelDesign = self.canvas.panel
        for n in targets:
            dst = self.doc.design.panels[n]
            new = mirror_layers(src.layers, float(self.doc.shapes[n].x0).is_integer() and mirror)
            if not mirror:
                new = mirror_layers(new)        # twice is a plain copy with fresh ids
            dst.layers = new if replace else dst.layers + new
            if colours:
                dst.base_colour, dst.welt_colour = src.base_colour, src.welt_colour
        self.doc.commit("Copy artwork")

    def mirror_panel(self):
        self.settle()
        self.canvas.panel.layers = mirror_in_panel(self.canvas.panel.layers, self.canvas.shape)
        self.state.selection = []
        self._top_layer()
        self.doc.commit("Mirror artwork")

    def closeEvent(self, e):
        if self.confirm_discard():
            if self.preview is not None:
                self.preview.shut_down()
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("ghosts", "true" if self.ghosts.isChecked() else "false")
            self.settings.setValue("ghost_depth", self.ghost_depth.currentData())
            self.later.stop()
            self.doc.undo.blockSignals(True)    # Qt still emits while it takes the window apart
            e.accept()
        else:
            e.ignore()
