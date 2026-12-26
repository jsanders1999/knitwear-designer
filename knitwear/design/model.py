"""The design document: garment, yarns, colours and the layers drawn on every panel.

No Qt and no file access here. Positions of shapes and images are in centimetres and positions of
fair isle and hand-edited stitches are in stitch indices; see PanelShape for both systems.
"""
from __future__ import annotations

import copy
import dataclasses
import uuid
from dataclasses import dataclass, field

import numpy as np

from ..garment.engine import GarmentSpec, build_panels
from ..garment.gauge import Gauge, Swatch
from ..garment.shape import PanelShape
from ..templates import loader

NONE = -1               # "no stitch" / "transparent" in every colour array
PUNCHCARD_WIDTH = 24


def new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class Yarn:
    id: str
    name: str
    swatch: Swatch | None = None            # plain stocking stitch; also gives the gauge
    rib_swatch: Swatch | None = None        # optional, used for welts and neckbands
    fairisle_swatch: Swatch | None = None   # optional, two-colour swatch including its floats


@dataclass
class Colour:
    id: int                 # the number stored in colour arrays; never reused or renumbered
    name: str
    hex: str                # "#rrggbb"
    yarn_id: str = ""


@dataclass
class Shape:
    """One vector object, in cm.

    kind: "line" (2+ points, also polylines), "freehand" (many points), "polygon" (closed),
    "rect" and "ellipse" (points = two opposite corners of the bounding box).
    """
    kind: str
    points: list[tuple[float, float]]
    stroke: int = NONE          # colour id or NONE
    fill: int = NONE            # colour id or NONE; ignored for line and freehand
    thickness_cm: float = 0.0   # a stroke is always at least one stitch wide


@dataclass
class Layer:
    name: str = "Layer"
    visible: bool = True
    id: str = field(default_factory=new_id)


@dataclass
class VectorLayer(Layer):
    shapes: list[Shape] = field(default_factory=list)


@dataclass
class ImageLayer(Layer):
    image_key: str = ""         # key in Design.images
    x: float = 0.0              # left, cm
    y: float = 0.0              # bottom, cm
    w: float = 10.0             # cm
    h: float = 10.0             # cm
    colours: list[int] = field(default_factory=list)   # colour ids the image may use
    dither: bool = False
    flip: bool = False          # mirrored left-right
    keep_lines: bool = False    # lines thinner than a stitch still colour the stitch
    cut_background: bool = False    # the colour around the edge of the picture is left out


@dataclass
class FairIsleLayer(Layer):
    """A motif repeated across the whole width of the panel, locked to the needle bed.

    motif[j, i] is a colour id, row 0 at the bottom. The stitch with index s in row
    ``start_row + k`` always shows motif[k % rows, (s - offset) % cols].
    """
    motif: np.ndarray = field(default_factory=lambda: np.zeros((4, 4), np.int16))
    start_row: int = 0          # rows above the welt
    height: int = 24            # rows covered; 0 = up to the top of the panel
    offset: int = 0             # stitches the repeat is shifted to the right

    def panel_rows(self, shape: PanelShape) -> range:
        """Rows of the panel that the layer covers."""
        first = shape.welt_rows + self.start_row
        end = first + self.height if self.height else shape.rows
        return range(max(first, 0), max(min(end, shape.rows), first, 0))


@dataclass
class StitchLayer(Layer):
    """Individually coloured stitches. cells[j, i] belongs to stitch index
    (col0 + i, row0 + j); NONE is transparent."""
    cells: np.ndarray = field(default_factory=lambda: np.full((0, 0), NONE, np.int16))
    col0: int = 0
    row0: int = 0

    def ensure(self, i0: int, j0: int, i1: int, j1: int) -> None:
        """Grow so that indices i0..i1-1, j0..j1-1 are inside the array."""
        h, w = self.cells.shape
        if h == 0 or w == 0:
            self.col0, self.row0 = i0, j0
            self.cells = np.full((j1 - j0, i1 - i0), NONE, np.int16)
            return
        a, b = min(i0, self.col0), min(j0, self.row0)
        c, d = max(i1, self.col0 + w), max(j1, self.row0 + h)
        if (a, b, c, d) != (self.col0, self.row0, self.col0 + w, self.row0 + h):
            new = np.full((d - b, c - a), NONE, np.int16)
            new[self.row0 - b:self.row0 - b + h, self.col0 - a:self.col0 - a + w] = self.cells
            self.cells, self.col0, self.row0 = new, a, b

    def set(self, i: int, j: int, colour: int) -> None:
        self.ensure(i, j, i + 1, j + 1)
        self.cells[j - self.row0, i - self.col0] = colour


@dataclass
class PanelDesign:
    base_colour: int = 0
    welt_colour: int = NONE                 # NONE: the welt uses the base colour and the artwork
    layers: list[Layer] = field(default_factory=list)    # bottom to top


@dataclass
class Machine:
    name: str = "Toyota KS950"
    needles: int = 200
    repeat: int = PUNCHCARD_WIDTH           # fair isle motif widths must divide this
    max_float: int = 7                      # longest float (stitches) before a warning


@dataclass
class Design:
    name: str = "Untitled"
    garment: GarmentSpec = field(default_factory=GarmentSpec)
    yarns: list[Yarn] = field(default_factory=list)
    colours: list[Colour] = field(default_factory=list)
    gauge_yarn_id: str = ""                 # yarn whose swatch sets the gauge; "" = booklet gauge
    panels: dict[str, PanelDesign] = field(default_factory=dict)
    images: dict[str, bytes] = field(default_factory=dict)  # original image files, by key
    neckband_colour: int = 0
    waste_percent: float = 10.0
    machine: Machine = field(default_factory=Machine)
    notes: str = ""

    @staticmethod
    def new() -> "Design":
        yarn = Yarn(new_id(), "Main yarn")
        d = Design(yarns=[yarn])
        for i, (n, h) in enumerate((("Cream", "#efe6d2"), ("Navy", "#24375c"),
                                    ("Rust", "#b5532a"), ("Moss", "#6d7b45"))):
            d.colours.append(Colour(i, n, h, yarn.id))
        d.shapes()
        return d

    def template(self) -> loader.Template:
        return loader.get(self.garment.template_id)

    def gauge(self) -> Gauge:
        y = self.yarn(self.gauge_yarn_id)
        if y and y.swatch and y.swatch.is_valid():
            return y.swatch.gauge
        return self.template().gauge

    def shapes(self) -> dict[str, PanelShape]:
        """Outlines for all panels; makes sure every panel has a PanelDesign.
        Artwork of panels the current garment does not use is kept."""
        out = build_panels(self.garment, self.template(), self.gauge())
        for n in out:
            self.panels.setdefault(n, PanelDesign())
        return out

    def yarn(self, yarn_id: str) -> Yarn | None:
        return next((y for y in self.yarns if y.id == yarn_id), None)

    def colour(self, colour_id: int) -> Colour | None:
        return next((c for c in self.colours if c.id == colour_id), None)

    def add_colour(self, name: str, hex_: str, yarn_id: str = "") -> Colour:
        c = Colour(max((c.id for c in self.colours), default=-1) + 1, name, hex_,
                   yarn_id or (self.yarns[0].id if self.yarns else ""))
        self.colours.append(c)
        return c

    def used_colour_ids(self) -> set[int]:
        """Every colour id referenced anywhere, including hidden layers and unused panels."""
        used = {self.neckband_colour}
        for p in self.panels.values():
            used |= {p.base_colour, p.welt_colour}
            for l in p.layers:
                if isinstance(l, VectorLayer):
                    for s in l.shapes:
                        used |= {s.stroke, s.fill}
                elif isinstance(l, ImageLayer):
                    used |= set(l.colours)
                elif isinstance(l, FairIsleLayer):
                    used |= set(np.unique(l.motif).tolist())
                elif isinstance(l, StitchLayer):
                    used |= set(np.unique(l.cells).tolist())
        return used - {NONE}

    def snapshot(self, previous: "Design | None" = None) -> "Design":
        """Copy that is not affected by later edits. Parts that are equal to those of ``previous``
        (an earlier snapshot) are shared with it, which keeps a long undo history small; when
        nothing changed the result is ``previous`` itself. A snapshot must never be edited."""
        return _copy(self, previous)


def _copy(v, old=None):
    """Deep copy of ``v`` that reuses ``old``, or parts of it, where they are equal."""
    if type(old) is not type(v):
        old = None
    if isinstance(v, np.ndarray):
        return old if old is not None and np.array_equal(v, old) else v.copy()
    if isinstance(v, list):
        if not v or isinstance(v[0], (tuple, int, float, str)):     # contents are immutable
            return old if v == old else list(v)
        # Line both lists up from the front as far as they agree, then from the back, so that one
        # inserted or deleted item does not shift all others.
        was, new = old or [], []
        for x, y in zip(v, was):
            new.append(_copy(x, y))
            if new[-1] is not y and len(v) != len(was):
                break
        for i in range(len(new), len(v)):
            j = i - len(v) + len(was)
            new.append(_copy(v[i], was[j] if j >= 0 else None))
        same = old is not None and len(v) == len(old) and all(a is b for a, b in zip(new, old))
        return old if same else new
    if isinstance(v, dict):
        new = {k: _copy(x, old.get(k) if old else None) for k, x in v.items()}
        same = old is not None and list(new) == list(old) and all(new[k] is old[k] for k in new)
        return old if same else new
    if dataclasses.is_dataclass(v):
        new = copy.copy(v)
        changed = old is None
        for f in dataclasses.fields(v):
            was = getattr(old, f.name, None)
            x = _copy(getattr(v, f.name), was)
            setattr(new, f.name, x)
            changed |= x is not was
        return new if changed else old
    return old if old is not None and v == old else v       # numbers, text, bytes, tuples
