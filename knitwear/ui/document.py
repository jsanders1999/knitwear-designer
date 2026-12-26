"""The open design plus undo history, cached outlines and cached colour grids.

Editing pattern used everywhere: change ``doc.design`` directly, call ``touch()`` for a live
preview while dragging, then ``commit("What happened")`` once. ``rollback()`` drops the changes
made since the last commit.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from ..design.model import Design, Layer
from ..design.raster import rasterise
from ..garment.shape import PanelShape


class _Snapshot(QUndoCommand):
    def __init__(self, doc: "Document", label: str, before: Design, after: Design, key: str):
        super().__init__(label)
        self.doc, self.before, self.after, self.key = doc, before, after, key
        self._done = True       # the change is already applied when the command is pushed

    def id(self) -> int:
        return 1 if self.key else -1

    def mergeWith(self, other) -> bool:
        if self.key and self.key == other.key:
            self.after = other.after
            return True
        return False

    def undo(self):
        self.doc._restore(self.before)

    def redo(self):
        if self._done:
            self._done = False
        else:
            self.doc._restore(self.after)


class Document(QObject):
    changed = Signal()      # design content changed: every panel refreshes
    previewed = Signal()    # one panel's picture changed during a drag: only the chart redraws
    replaced = Signal()     # another design was opened

    def __init__(self, design: Design | None = None):
        super().__init__()
        self.undo = QUndoStack(self)
        self.undo.setUndoLimit(200)
        self.path = None
        self._set(design or Design.new())

    def _set(self, design: Design):
        self.design = design
        self.shapes: dict[str, PanelShape] = design.shapes()
        self._rasters: dict[str, np.ndarray] = {}
        self._last = design.snapshot()

    def open(self, design: Design, path=None):
        self.undo.clear()
        self.path = path
        self._set(design)
        self.undo.setClean()
        self.replaced.emit()
        self.changed.emit()

    def _restore(self, snap: Design):
        self._last = snap
        self.design = snap.snapshot()
        self.shapes = self.design.shapes()
        self._rasters.clear()
        self.changed.emit()

    def touch(self, panel: str | None = None, outline: bool = False):
        """Show the current state of the design without adding an undo step."""
        if panel and not outline:
            self._rasters.pop(panel, None)
            self.previewed.emit()
            return
        if outline:
            self.shapes = self.design.shapes()
        self._rasters.clear()
        self.changed.emit()

    def commit(self, label: str, key: str = "", outline: bool = False):
        """Record everything changed since the last commit as one undo step. Consecutive commits
        with the same ``key`` (a spin box being turned) become a single step. Nothing is recorded
        when the design is still the same."""
        if outline:
            self.design.shapes()        # may add panels, which belong to this step
        before, after = self._last, self.design.snapshot(self._last)
        if after is not before:
            self._last = after
            self.undo.push(_Snapshot(self, label, before, after, key))
        self.touch(outline=outline)

    def rollback(self):
        self._restore(self._last)

    def raster(self, panel: str) -> np.ndarray:
        if panel not in self._rasters:
            self._rasters[panel] = rasterise(self.design.panels[panel], self.shapes[panel], self.design)
        return self._rasters[panel]

    def rasters(self) -> dict[str, np.ndarray]:
        return {n: self.raster(n) for n in self.shapes}

    def layer(self, panel: str, layer_id: str | None) -> Layer | None:
        return next((l for l in self.design.panels[panel].layers if l.id == layer_id), None)
