"""Drawing tools. Coordinates arrive in cm; a tool edits the design and commits once per action."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen

from ..design.fairisle import background, fill_motif
from ..design.model import (NONE, FairIsleLayer, ImageLayer, Shape, StitchLayer, VectorLayer, new_id)
from ..design.raster import flood_region, hit_test, layer_cells
from ..design.transform import translate_shape
from .canvas import ACCENT


def simplify(pts, tol):
    """Douglas-Peucker: drop points closer than ``tol`` to the line that remains."""
    if len(pts) < 3:
        return pts
    a = np.array(pts, float)
    keep = np.zeros(len(a), bool)
    keep[[0, -1]] = True
    todo = [(0, len(a) - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        d, q = a[j] - a[i], a[i + 1:j] - a[i]
        t = np.clip(q @ d / max(d @ d, 1e-12), 0, 1)
        dist = np.hypot(*(q - t[:, None] * d).T)
        k = int(dist.argmax())
        if dist[k] > tol:
            k += i + 1
            keep[k] = True
            todo += [(i, k), (k, j)]
    return [p for p, k in zip(pts, keep) if k]


class Tool:
    name = ""
    label = ""
    key_hint = ""
    help = ""
    cursor = Qt.CrossCursor
    hover = None        # what is under the mouse; cleared when the mouse leaves the chart

    def __init__(self, canvas):
        self.canvas = canvas
        self.doc = canvas.doc
        self.state = canvas.state

    # Convenience -------------------------------------------------------------------------
    @property
    def panel(self):
        return self.canvas.panel

    @property
    def shape(self):
        return self.canvas.shape

    def target_layer(self, kind, name):
        """The active layer if it has the right kind, else the topmost one, else a new one."""
        l = self.doc.layer(self.state.panel, self.state.layer_id)
        if not isinstance(l, kind):
            l = self.panel.layers[-1] if self.panel.layers and isinstance(self.panel.layers[-1], kind) else None
        if l is None:
            l = kind(name=name)
            self.panel.layers.append(l)
        l.visible = True
        self.activate(l)
        return l

    def fairisle_at(self, r, c) -> FairIsleLayer | None:
        """The fair isle layer whose motif is meant by a click on a stitch: the topmost one
        on that stitch, unless a layer of loose stitches is active."""
        s = self.shape
        if not (0 <= r < s.rows and 0 <= c < s.cols and s.mask[r, c]):
            return None
        if isinstance(self.doc.layer(self.state.panel, self.state.layer_id), StitchLayer):
            return None
        l = next((l for l in reversed(self.panel.layers) if l.visible
                  and layer_cells(l, s, self.doc.design)[r, c] != NONE), None)
        if not isinstance(l, FairIsleLayer):
            return None
        self.activate(l)
        return l

    def activate(self, l):
        if self.state.layer_id != l.id:
            self.state.layer_id = l.id
            self.canvas.layerActivated.emit(l.id)

    def hidden_welt(self, r) -> bool:
        """True, with a message, for a row of a welt that has its own colour and hides artwork."""
        if self.panel.welt_colour == NONE or not 0 <= r < self.shape.welt_rows:
            return False
        self.canvas.message.emit("The welt has its own colour, which covers artwork. Set Welt to "
                                 "'As the panel' in Colours to draw on it.")
        return True

    def press(self, x, y, e): ...
    def move(self, x, y, e): ...
    def release(self, x, y, e): ...
    def double_click(self, x, y, e): self.press(x, y, e)
    def key(self, e) -> bool: return False
    def paint(self, p): ...
    def finish(self): ...       # called when another tool or panel is chosen


class StitchTool(Tool):
    """Common part of pencil and eraser: paints cells along the mouse path."""
    def __init__(self, canvas):
        super().__init__(canvas)
        self.last = None
        self.hover = None

    colour = property(lambda self: self.state.colour)

    def press(self, x, y, e):
        if e.button() != Qt.LeftButton:
            return
        cell = self.canvas.cell_at(x, y)
        if self.hidden_welt(cell[0]):
            return
        self.layer = self.fairisle_at(*cell) or self.stitches()
        if self.layer is None:
            return
        self.last = cell
        self._stamp([self.last])
        r, c = cell
        s = self.shape
        if self.colour != NONE and 0 <= r < s.rows and 0 <= c < s.cols and s.mask[r, c] \
                and self.doc.raster(self.state.panel)[r, c] != self.colour:
            self.canvas.message.emit(f"This stitch is covered by a layer above '{self.layer.name}'. "
                                     f"Move '{self.layer.name}' up in Layers to see your changes.")

    def move(self, x, y, e):
        cell = self.canvas.cell_at(x, y)
        self.hover = cell
        if self.last is not None and cell != self.last:
            (r0, c0), (r1, c1) = self.last, cell
            n = max(abs(r1 - r0), abs(c1 - c0))
            self._stamp([(round(r0 + (r1 - r0) * k / n), round(c0 + (c1 - c0) * k / n)) for k in range(1, n + 1)])
            self.last = cell

    def release(self, x, y, e):
        if self.last is not None:
            self.last = None
            self.doc.commit(self.label)

    def finish(self):
        self.release(0, 0, None)

    def stitches(self):
        return self.target_layer(StitchLayer, "Stitches")

    def _brush(self):
        n = self.state.brush
        return range(-((n - 1) // 2), n // 2 + 1)

    def _stamp(self, cells):
        s, l = self.shape, self.layer
        br = self._brush()
        pts = {(r + a, c + b) for r, c in cells for a in br for b in br}
        if isinstance(l, FairIsleLayer):
            rows, cols = l.motif.shape
            covered = l.panel_rows(s)
            for r, c in pts:
                if r in covered and 0 <= c < s.cols and s.mask[r, c]:
                    k = (r - s.welt_rows - l.start_row) % rows
                    l.motif[k, (c - s.origin_col - l.offset) % cols] = self.motif_colour(l.motif, k)
        else:
            pts = [(r, c) for r, c in pts if 0 <= r < s.rows and 0 <= c < s.cols]
            if pts:
                rs, cs = np.array(pts).T
                i, j = cs - s.origin_col, rs - s.welt_rows
                l.ensure(int(i.min()), int(j.min()), int(i.max()) + 1, int(j.max()) + 1)
                l.cells[j - l.row0, i - l.col0] = self.colour
        self.doc.touch(self.state.panel)

    def motif_colour(self, motif, row):
        return self.colour

    def paint(self, p):
        if self.hover is None:
            return
        g, s, br = self.shape.gauge, self.shape, self._brush()
        r, c = self.hover
        a = self.canvas.to_widget((c + br[0] - s.x0) * g.stitch_w, (r + br[0] - s.welt_rows) * g.row_h)
        b = self.canvas.to_widget((c + br[-1] + 1 - s.x0) * g.stitch_w, (r + br[-1] + 1 - s.welt_rows) * g.row_h)
        p.setPen(QPen(ACCENT, 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(a, b).normalized())


class Pencil(StitchTool):
    name, label, key_hint = "pencil", "Stitches", "B"
    help = ("Colour single stitches. On fair isle this edits the motif, and every repeat follows. To change one "
            "stitch only, choose or add a Stitches layer first.")


class Eraser(StitchTool):
    name, label, key_hint = "eraser", "Erase", "E"
    help = "Remove hand-coloured stitches. On a fair isle layer this puts the background colour back."
    colour = property(lambda self: NONE)

    def stitches(self):
        l = self.doc.layer(self.state.panel, self.state.layer_id)
        if not isinstance(l, StitchLayer):
            l = next((k for k in reversed(self.panel.layers) if isinstance(k, StitchLayer)), None)
        if l is not None:
            self.activate(l)
        return l        # None: there is nothing to erase

    def motif_colour(self, motif, row):
        return background(motif, row, self.panel.base_colour)


class ShapeTool(Tool):
    """Tools that create vector shapes. The shape being drawn is live in the design."""
    kind = "line"
    closed = False

    def __init__(self, canvas):
        super().__init__(canvas)
        self.current: Shape | None = None

    def begin(self, pts):
        l = self.target_layer(VectorLayer, "Shapes")
        st = self.state
        fill = st.colour if self.closed and st.fill else NONE
        stroke = st.stroke_colour() if self.closed else st.colour
        if self.closed and fill == NONE and stroke == NONE:
            stroke = st.colour
        self.current = Shape(self.kind, pts, stroke, fill, st.thickness)
        l.shapes.append(self.current)
        self.layer = l
        self.doc.touch(self.state.panel)

    def commit(self):
        if self.current is not None:
            # The layer or the shape may have been removed while drawing.
            if not any(l is self.layer for l in self.panel.layers) or not any(s is self.current for s in self.layer.shapes):
                self.current = None
                return
            if self.kind == "freehand":
                self.current.points = simplify(self.current.points, self.shape.gauge.row_h / 5)
            self.state.selection = [(self.layer.id, len(self.layer.shapes) - 1)]
            self.current = None
            self.doc.commit(self.label)

    def cancel(self):
        if self.current is not None:
            self.current = None
            self.doc.rollback()

    def constrain(self, x, y, e, square=False):
        """With Shift: 45 degree steps, or equal width and height."""
        if e is None or not e.modifiers() & Qt.ShiftModifier or not self.current:
            return x, y
        ax, ay = self.current.points[0 if len(self.current.points) < 3 else -2]
        dx, dy = x - ax, y - ay
        if square:
            d = max(abs(dx), abs(dy))
            return ax + math.copysign(d, dx), ay + math.copysign(d, dy)
        ang = round(math.atan2(dy, dx) / (math.pi / 4)) * math.pi / 4
        d = math.hypot(dx, dy)
        return ax + d * math.cos(ang), ay + d * math.sin(ang)

    def key(self, e):
        if e.key() == Qt.Key_Escape and self.current is not None:
            self.cancel()
            return True
        return False


class DragShape(ShapeTool):
    """Press, drag, release."""
    square = True

    def press(self, x, y, e):
        if e.button() == Qt.LeftButton and self.current is None:
            self.begin([(x, y), (x, y)])

    def move(self, x, y, e):
        if self.current is not None:
            self.current.points[1] = self.constrain(x, y, e, self.square)
            self.doc.touch(self.state.panel)

    def release(self, x, y, e):
        if self.current is None:
            return
        (ax, ay), (bx, by) = self.current.points
        if math.hypot(bx - ax, by - ay) * self.canvas.scale < 3 and self.closed:
            self.cancel()       # a click, not a drag
        else:
            self.commit()

    def finish(self):
        self.release(0, 0, None)


class Line(DragShape):
    name, label, key_hint = "line", "Line", "L"
    square = False
    help = "Drag a straight line. Shift: steps of 45 degrees."


class Rect(DragShape):
    name, label, key_hint, kind, closed = "rect", "Rectangle", "R", "rect", True
    help = "Drag a rectangle; the stitches where you start and stop are included. Shift: square."

    def press(self, x, y, e):
        if e.button() == Qt.LeftButton and self.current is None:
            self.start = self.end = (x, y)
            self.begin(self._stitches())

    def move(self, x, y, e):
        if self.current is not None:
            self.current.points[0] = self.start         # Shift measures from here
            self.end = self.constrain(x, y, e, True)
            self.current.points[:] = self._stitches()
            self.doc.touch(self.state.panel)

    def release(self, x, y, e):
        if self.current is not None and math.dist(self.start, self.end) * self.canvas.scale < 3:
            self.cancel()
        else:
            self.commit()

    def _stitches(self):
        """The corners moved outwards to the edges of the stitches they are in."""
        s = self.shape
        (r0, c0), (r1, c1) = (self.canvas.cell_at(*p) for p in (self.start, self.end))
        edge = lambda r, c: ((c - s.x0) * s.gauge.stitch_w, (r - s.welt_rows) * s.gauge.row_h)
        return [edge(min(r0, r1), min(c0, c1)), edge(max(r0, r1) + 1, max(c0, c1) + 1)]


class Ellipse(DragShape):
    name, label, key_hint, kind, closed = "ellipse", "Ellipse", "O", "ellipse", True
    help = "Drag an ellipse. Shift: circle that knits up round."


class Freehand(ShapeTool):
    name, label, key_hint, kind = "freehand", "Freehand", "F", "freehand"
    help = "Draw freely. The line stays editable as an object."

    def press(self, x, y, e):
        if e.button() == Qt.LeftButton:
            self.begin([(x, y)])

    def move(self, x, y, e):
        if self.current is not None:
            ax, ay = self.current.points[-1]
            if math.hypot(x - ax, y - ay) >= self.shape.gauge.row_h / 3:
                self.current.points.append((x, y))
                self.doc.touch(self.state.panel)

    def release(self, x, y, e):
        self.commit()

    def finish(self):
        self.commit()


class ClickShape(ShapeTool):
    """Click for each corner; double-click, Enter or right-click finishes."""
    minimum = 2

    def press(self, x, y, e):
        if e.button() == Qt.RightButton:
            self.complete()
        elif self.current is None:
            self.begin([(x, y), (x, y)])
        else:
            self.current.points[-1] = self.constrain(x, y, e)
            self.current.points.append(self.current.points[-1])
            self.doc.touch(self.state.panel)

    def move(self, x, y, e):
        if self.current is not None:
            self.current.points[-1] = self.constrain(x, y, e)
            self.doc.touch(self.state.panel)

    def double_click(self, x, y, e):
        self.complete()

    def complete(self):
        if self.current is None:
            return
        pts = []
        for q in self.current.points[:-1]:      # the last point only follows the mouse
            if not pts or math.dist(q, pts[-1]) > 1e-6:
                pts.append(q)
        if len(pts) >= self.minimum:
            self.current.points = pts
            self.commit()
        else:
            self.cancel()

    def key(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and self.current is not None:
            self.complete()
            return True
        if e.key() == Qt.Key_Backspace and self.current is not None and len(self.current.points) > 2:
            del self.current.points[-2]
            self.doc.touch(self.state.panel)
            return True
        return super().key(e)

    def finish(self):
        self.complete()


class Polyline(ClickShape):
    name, label, key_hint = "polyline", "Polyline", "K"
    help = "Click the corners; double-click, Enter or right-click to finish. Backspace removes a corner."


class Polygon(ClickShape):
    name, label, key_hint, kind, closed, minimum = "polygon", "Polygon", "P", "polygon", True, 3
    help = "Click the corners; double-click, Enter or right-click closes it. Backspace removes a corner."


class Fill(Tool):
    name, label, key_hint = "fill", "Fill", "G"
    help = "Fill an area of one colour. On fair isle this fills the motif, and every repeat follows."

    def press(self, x, y, e):
        r, c = self.canvas.cell_at(x, y)
        s = self.shape
        if e.button() != Qt.LeftButton or not (0 <= r < s.rows and 0 <= c < s.cols) or not s.mask[r, c]:
            return
        if self.hidden_welt(r):
            return
        fair = self.fairisle_at(r, c)
        if fair is not None:
            rows, cols = fair.motif.shape
            fill_motif(fair.motif, (r - s.welt_rows - fair.start_row) % rows, (c - s.origin_col - fair.offset) % cols,
                       self.state.colour)
            self.doc.commit(self.label)
            return
        region = flood_region(self.doc.raster(self.state.panel), r, c) & s.mask
        if self.panel.welt_colour != NONE:
            region[:s.welt_rows] = False
        # Always on top of everything visible, otherwise the fill could be hidden.
        top = self.panel.layers[-1] if self.panel.layers else None
        if not isinstance(top, StitchLayer) or not top.visible:
            top = StitchLayer(name="Stitches")
            self.panel.layers.append(top)
        self.state.layer_id = top.id
        rs, cs = np.nonzero(region)
        i, j = cs - s.origin_col, rs - s.welt_rows
        top.ensure(int(i.min()), int(j.min()), int(i.max()) + 1, int(j.max()) + 1)
        top.cells[j - top.row0, i - top.col0] = self.state.colour
        self.canvas.layerActivated.emit(top.id)
        self.doc.commit(self.label)

    def double_click(self, x, y, e): ...


class Picker(Tool):
    name, label, key_hint = "picker", "Pick colour", "I"
    help = "Click a stitch to use its colour."

    def press(self, x, y, e):
        r, c = self.canvas.cell_at(x, y)
        s = self.shape
        if 0 <= r < s.rows and 0 <= c < s.cols and s.mask[r, c]:
            self.state.set_colour(int(self.doc.raster(self.state.panel)[r, c]))


class Select(Tool):
    name, label, key_hint = "select", "Select", "V"
    cursor = Qt.ArrowCursor
    help = ("Click a shape or image, or drag a box around several. Shift adds or removes. Drag to move, corners "
            "reshape, arrows nudge by one stitch, Delete removes, Ctrl+D duplicates.")

    def __init__(self, canvas):
        super().__init__(canvas)
        self.drag = None
        self.moved = False

    # The selection is a list of (layer id, shape index), or (layer id, None) for an image layer.
    def item(self, key):
        """(layer, shape or image) of a selection entry, or None if it is gone. An image is its own layer."""
        l = self.doc.layer(self.state.panel, key[0]) if key else None
        if isinstance(l, ImageLayer) and key[1] is None:
            return l, l
        if isinstance(l, VectorLayer) and key[1] is not None and key[1] < len(l.shapes):
            return l, l.shapes[key[1]]
        return None

    def items(self) -> list[tuple]:
        return [i for i in map(self.item, self.state.selection) if i]

    def selected(self):
        """The layer and the shape or image, if exactly one is selected."""
        items = self.items()
        return items[0] if len(items) == 1 else (None, None)

    def choose(self, keys):
        if keys != self.state.selection:
            self.state.selection = keys
            self.canvas.selectionChanged.emit()

    def hit(self, x, y):
        """Selection entry of the topmost shape or image at a point."""
        for l in reversed(self.panel.layers):
            if not l.visible:
                continue
            if isinstance(l, VectorLayer):
                k = hit_test(l, self.shape, x, y, 5 / self.canvas.scale)
                if k is not None:
                    return l.id, k
            elif isinstance(l, ImageLayer) and l.x <= x <= l.x + l.w and l.y <= y <= l.y + l.h:
                return l.id, None
        return None

    def inside(self, x0, y0, x1, y1) -> list[tuple]:
        """Everything that lies completely inside a box."""
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)

        def fits(o):
            a, b, c, d = self.box(o)
            return x0 <= a and y0 <= b and c <= x1 and d <= y1
        out = []
        for l in self.panel.layers:
            if l.visible and isinstance(l, VectorLayer):
                out += [(l.id, k) for k, s in enumerate(l.shapes) if s.points and fits(s)]
            elif l.visible and isinstance(l, ImageLayer) and fits(l):
                out.append((l.id, None))
        return out

    def handles(self, o) -> list[tuple[float, float]]:
        if isinstance(o, Shape) and o.kind in ("line", "polygon"):
            return list(o.points)
        x0, y0, x1, y1 = self.box(o)
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    @staticmethod
    def box(o):
        if isinstance(o, ImageLayer):
            return o.x, o.y, o.x + o.w, o.y + o.h
        xs, ys = zip(*o.points)
        return min(xs), min(ys), max(xs), max(ys)

    def press(self, x, y, e):
        if e.button() != Qt.LeftButton:
            return
        self.hover, self.moved = None, False
        _, o = self.selected()
        pos = self.canvas.to_widget(x, y)
        if o is not None:
            for k, h in enumerate(self.handles(o)):
                if (self.canvas.to_widget(*h) - pos).manhattanLength() <= 10:
                    self.drag = ("handle", k, x, y, [self._copy(o)])
                    return
        key, shift = self.hit(x, y), bool(e.modifiers() & Qt.ShiftModifier)
        if key is None or shift:
            if not shift:
                self.choose([])
            self.end = (x, y)
            self.drag = ("box", key, x, y, [i for i in self.state.selection if self.item(i)])
            return
        if key not in self.state.selection:
            self.choose([key])
        self.activate(self.item(key)[0])
        self.drag = ("move", key, x, y, [self._copy(o) for _, o in self.items()])

    @staticmethod
    def _copy(o):
        return (o.x, o.y, o.w, o.h) if isinstance(o, ImageLayer) else list(o.points)

    def move(self, x, y, e):
        if not self.drag:
            self.hover = self.hit(x, y)
            return
        mode, k, x0, y0, orig = self.drag
        dx, dy = x - x0, y - y0
        if not self.moved and math.hypot(dx, dy) * self.canvas.scale < 3:
            return
        if mode == "box":
            self.moved, self.end = True, (x, y)
            self.choose(orig + [i for i in self.inside(x0, y0, x, y) if i not in orig])
            return
        items = self.items()
        if len(items) != len(orig):         # the design was replaced underneath
            self.drag = None
            return
        self.moved = True
        if mode == "move":
            for (_, o), was in zip(items, orig):
                if isinstance(o, ImageLayer):
                    o.x, o.y = was[0] + dx, was[1] + dy
                else:
                    o.points = [(a + dx, b + dy) for a, b in was]
        else:
            o, was = items[0][1], orig[0]
            if isinstance(o, Shape) and o.kind in ("line", "polygon"):
                o.points = list(was)
                o.points[k] = (was[k][0] + dx, was[k][1] + dy)
            else:
                self._resize(o, k, was, dx, dy, bool(e.modifiers() & Qt.ShiftModifier))
        self.doc.touch(self.state.panel)

    def _resize(self, o, k, orig, dx, dy, shift):
        image = isinstance(o, ImageLayer)
        if image:
            bx0, by0, bx1, by1 = orig[0], orig[1], orig[0] + orig[2], orig[1] + orig[3]
        else:
            xs, ys = zip(*orig)
            bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
        left, bottom = k in (0, 3), k in (0, 1)
        ax, ay = (bx1 if left else bx0), (by1 if bottom else by0)      # the corner that stays
        w, h = bx1 - bx0, by1 - by0
        small = self.shape.gauge.row_h
        nw, nh = w + (-dx if left else dx), h + (-dy if bottom else dy)
        if image != shift:      # images keep their proportions unless Shift is held; shapes with Shift
            f = (nw * w + nh * h) / max(w * w + h * h, 1e-12)       # along the diagonal of the box
            f = max(f, small / max(w, h, small))
            nw, nh = w * f, h * f
        else:
            nw, nh = max(nw, small), max(nh, small)
        # A flat shape has no height (or width) to stretch.
        fx, fy = nw / w if w > small / 10 else 1.0, nh / h if h > small / 10 else 1.0
        if image:
            o.w, o.h = nw, nh
            o.x, o.y = (ax - nw if left else ax), (ay - nh if bottom else ay)
        else:
            o.points = [(ax + (a - ax) * fx, ay + (b - ay) * fy) for a, b in orig]

    def release(self, x, y, e):
        if not self.drag:
            return
        (mode, key, x0, y0, before), self.drag = self.drag, None
        if mode == "handle" and not self.moved:     # a click, not a pull: it means the shape there
            key = self.hit(x0, y0)
            if key and e and e.modifiers() & Qt.ShiftModifier:
                self._toggle(key)
            elif key:
                self.choose([key])
                self.activate(self.item(key)[0])
        elif mode == "box":
            if self.moved:
                self._boxed(before)
            elif key:                       # Shift and a click
                self._toggle(key)
        elif self.moved:
            self.doc.commit("Move" if mode == "move" else "Reshape")
        elif mode == "move":                # a click on one of several
            self.choose([key])

    def _toggle(self, key):
        now = [i for i in self.state.selection if self.item(i)]
        self.choose([i for i in now if i != key] if key in now else now + [key])
        self.activate(self.item(key)[0])

    def _boxed(self, before):
        items = self.items()
        if items:
            self.activate(items[-1][0])
        if self.state.selection == before:
            self.canvas.message.emit("The box selects shapes and images that lie completely inside it. "
                                     "Stitches and fair isle are changed with the Stitches and Erase tools.")

    def finish(self):
        self.hover = None
        if self.moved:
            self.release(0, 0, None)
        self.drag = None

    def key(self, e):
        if e.key() == Qt.Key_Escape and self.drag:
            (mode, *_, before), self.drag = self.drag, None
            if mode == "box":
                self.choose(before)
            else:
                self.doc.rollback()
            return True
        items = self.items()
        if not items:
            return False
        g = self.shape.gauge
        step = 10 if e.modifiers() & Qt.ShiftModifier else 1
        flip = -1 if self.canvas.flip else 1
        moves = {Qt.Key_Left: (-g.stitch_w * flip, 0), Qt.Key_Right: (g.stitch_w * flip, 0),
                 Qt.Key_Up: (0, g.row_h), Qt.Key_Down: (0, -g.row_h)}
        if e.key() in moves:
            dx, dy = (v * step for v in moves[e.key()])
            for l, o in items:
                if o is l:
                    o.x += dx
                    o.y += dy
                else:
                    o.points = translate_shape(o, dx, dy).points
            self.doc.commit("Nudge", key=f"nudge{self.state.selection}")
            return True
        if e.key() == Qt.Key_Escape:
            self.choose([])
            return True
        return False

    def delete(self):
        items = self.items()
        if not items:
            return
        self.drag = self.hover = None
        gone = {id(o) for _, o in items}
        self.panel.layers[:] = [l for l in self.panel.layers if id(l) not in gone]
        for l, o in items:
            if o is not l:
                l.shapes[:] = [s for s in l.shapes if id(s) not in gone]
        self.state.selection = []
        self.doc.commit("Delete")

    def duplicate(self):
        # In drawing order, so that the copies overlap in the same way.
        place = {l.id: n for n, l in enumerate(self.panel.layers)}
        self.state.selection = sorted((i for i in self.state.selection if self.item(i)),
                                      key=lambda i: (place[i[0]], i[1] or 0))
        items = self.items()
        if not items:
            return
        g, keys = self.shape.gauge, []
        for l, o in items:
            if o is l:
                new = dataclasses.replace(l, id=new_id(), colours=list(l.colours),
                                          x=l.x + 4 * g.stitch_w, y=l.y + 4 * g.row_h)
                self.panel.layers.insert(next(i for i, a in enumerate(self.panel.layers) if a is l) + 1, new)
                keys.append((new.id, None))
            else:
                l.shapes.append(translate_shape(o, 4 * g.stitch_w, 4 * g.row_h))
                keys.append((l.id, len(l.shapes) - 1))
        self.state.selection, self.state.layer_id = keys, keys[-1][0]
        self.doc.commit("Duplicate")

    def restack(self, up: bool):
        l, o = self.selected()
        if o is None or o is l:
            return
        k = next(i for i, s in enumerate(l.shapes) if s is o)
        n = k + (1 if up else -1)
        if 0 <= n < len(l.shapes):
            l.shapes[k], l.shapes[n] = l.shapes[n], l.shapes[k]
            self.state.selection = [(l.id, n)]
            self.doc.commit("Change order")

    def paint(self, p):
        def frame(x0, y0, x1, y1):
            p.drawRect(QRectF(self.canvas.to_widget(x0, y0), self.canvas.to_widget(x1, y1)).normalized())
        p.setBrush(Qt.NoBrush)
        under = self.item(self.hover) if self.hover not in self.state.selection else None
        if under:
            p.setPen(QPen(ACCENT, 1, Qt.DotLine))
            frame(*self.box(under[1]))
        p.setPen(QPen(ACCENT, 1, Qt.DashLine))
        items = self.items()
        for _, o in items:
            frame(*self.box(o))
        if self.drag and self.drag[0] == "box":
            if self.moved:
                p.setPen(QPen(ACCENT, 1))
                p.setBrush(QColor(ACCENT.red(), ACCENT.green(), ACCENT.blue(), 36))
                frame(*self.drag[2:4], *self.end)
        elif len(items) == 1:
            p.setPen(QPen(ACCENT, 1.5))
            p.setBrush(QColor("white"))
            for h in self.handles(items[0][1]):
                q = self.canvas.to_widget(*h)
                p.drawRect(QRectF(q - QPointF(4, 4), q + QPointF(4, 4)))


ALL_TOOLS = (Select, Pencil, Eraser, Line, Polyline, Freehand, Rect, Ellipse, Polygon, Fill, Picker)
