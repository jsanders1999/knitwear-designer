"""Turning layers into stitches.

All geometry is evaluated in centimetres at the centres of the cells, because stitches are not
square: a circle is round in the knitted fabric, not on the stitch grid. Everything is reduced to
runs of cells per row ("spans"), which keeps the cost proportional to what a shape covers.

Points that fall exactly on the line between two columns belong to the column nearest the centre
line, so that mirrored artwork gives mirrored stitches.
"""
from __future__ import annotations

import numpy as np

from ..garment.shape import PanelShape
from . import images
from .model import (NONE, Design, FairIsleLayer, ImageLayer, Layer, PanelDesign, Shape,
                    StitchLayer, VectorLayer)

EPS = 1e-9                  # in stitches; a centre exactly on an edge counts as inside
MAX_IMAGE_CELLS = 1200      # larger images (several panels wide) are quantised at this size
_FAR = 1e9                  # keeps absurd coordinates inside the integer range
_FAR_CM = 1e6


# --- cells -----------------------------------------------------------------------------------

def _col_of(u: np.ndarray, shape: PanelShape) -> np.ndarray:
    """Column containing u (stitch widths from the centre line)."""
    q = np.clip(u, -_FAR, _FAR) + shape.x0
    near = np.round(q)
    tie = np.abs(q - near) < EPS
    # On the centre line itself both columns are equally good, unless only one is on the panel.
    left = (u > EPS) | ((np.abs(u) <= EPS) & (shape.x0 >= shape.cols))
    return np.where(tie, near - left, np.floor(q)).astype(np.int64)


def _row_of(v: np.ndarray, shape: PanelShape) -> np.ndarray:
    """Row containing v (rows above the welt)."""
    return np.floor(np.clip(v, -_FAR, _FAR) + shape.welt_rows + EPS).astype(np.int64)


def _first(q):
    """First whole number at or above q (a cell centre on the edge is inside)."""
    return np.ceil(np.clip(q, -_FAR, _FAR) - EPS).astype(np.int64)


def _last(q):
    return np.floor(np.clip(q, -_FAR, _FAR) + EPS).astype(np.int64)


def _ranges(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All integers of the ranges lo..hi (inclusive): (index of the range, integer)."""
    n = np.maximum(hi - lo + 1, 0)
    which = np.repeat(np.arange(len(n)), n)
    return which, np.arange(len(which)) - np.repeat(np.cumsum(n) - n - lo, n)


def _paint_spans(out: np.ndarray, rows: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
    """Set out[rows, lo..hi], clipped to the grid."""
    h, w = out.shape
    ok = (rows >= 0) & (rows < h)
    base = rows[ok] * w
    _, cells = _ranges(base + np.maximum(lo[ok], 0), base + np.minimum(hi[ok], w - 1))
    out.reshape(-1)[cells] = True


def _paint_cells(out: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> None:
    ok = (rows >= 0) & (rows < out.shape[0]) & (cols >= 0) & (cols < out.shape[1])
    out[rows[ok], cols[ok]] = True


# --- geometry --------------------------------------------------------------------------------

def _points(s: Shape) -> np.ndarray:
    p = np.array(s.points, float).reshape(-1, 2)
    return np.clip(p[np.isfinite(p).all(axis=1)], -_FAR_CM, _FAR_CM)


def _box(p: np.ndarray) -> tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = p.min(axis=0).tolist(), p.max(axis=0).tolist()
    return x0, y0, x1, y1


def _path(s: Shape, p: np.ndarray, shape: PanelShape) -> tuple[np.ndarray, np.ndarray]:
    """The line that a stroke follows, as segments (start points, end points) in cm."""
    if s.kind == "rect":
        x0, y0, x1, y1 = _box(p)
        p = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    elif s.kind == "ellipse":
        x0, y0, x1, y1 = _box(p)
        # Enough segments to stay within a hundredth of a stitch of the curve.
        size = max((x1 - x0) / shape.gauge.stitch_w, (y1 - y0) / shape.gauge.row_h) / 2
        quarter = int(np.clip(np.ceil(np.sqrt(size * 500) / 4), 3, 200))
        t = np.linspace(0, np.pi / 2, quarter + 1)
        c, sn = np.cos(t), np.sin(t)
        c[-1] = 0.0
        # Built from one quarter, so that it is exactly symmetrical.
        c = np.concatenate((c[:-1], -c[:0:-1]))
        sn = np.concatenate((sn[:-1], sn[:0:-1]))
        p = np.column_stack(((x0 + x1) / 2 + (x1 - x0) / 2 * np.concatenate((c, -c)),
                             (y0 + y1) / 2 + (y1 - y0) / 2 * np.concatenate((sn, -sn))))
    if len(p) == 1:
        return p, p
    if s.kind in ("line", "freehand"):
        return p[:-1], p[1:]
    return p, np.roll(p, -1, axis=0)


def _thin(out: np.ndarray, a: np.ndarray, b: np.ndarray, shape: PanelShape) -> None:
    """One-stitch-wide 8-connected line along the segments.

    Along its longer direction (counted in cells) a segment gets exactly one cell per row or
    column, the one it is in at the middle of that row or column.
    """
    scale = np.array([shape.gauge.stitch_w, shape.gauge.row_h])
    a, b = a / scale, b / scale
    d = b - a
    steep = np.abs(d[:, 1]) >= np.abs(d[:, 0])
    for axis, sel, count in ((1, steep, shape.rows), (0, ~steep, shape.cols)):
        if not sel.any():
            continue
        p, q, e = a[sel], b[sel], d[sel]
        cell, offset = (_row_of, shape.welt_rows) if axis else (_col_of, shape.x0)
        lo = np.maximum(cell(np.minimum(p[:, axis], q[:, axis]), shape), 0)
        hi = np.minimum(cell(np.maximum(p[:, axis], q[:, axis]), shape), count - 1)
        k, major = _ranges(lo, hi)
        length = np.where(e[:, axis] == 0, 1.0, e[:, axis])
        t = np.clip((major + 0.5 - offset - p[k, axis]) / length[k], 0.0, 1.0)
        minor = p[k, 1 - axis] + t * e[k, 1 - axis]
        if axis:
            _paint_cells(out, major, _col_of(minor, shape))
        else:
            _paint_cells(out, _row_of(minor, shape), major)


def _thin_ellipse(out: np.ndarray, p: np.ndarray, shape: PanelShape) -> None:
    """One-stitch-wide outline: one cell per column where the curve is flat and one per row where
    it is steep, plus the four points in between, which keep it connected."""
    x0, y0, x1, y1 = _box(p)
    sw, rh = shape.gauge.stitch_w, shape.gauge.row_h
    cu, cv = (x0 + x1) / 2 / sw, (y0 + y1) / 2 / rh
    a, b = (x1 - x0) / 2 / sw, (y1 - y0) / 2 / rh
    n = np.hypot(a, b)
    tu, tv = a * a / n, b * b / n               # where the curve is at 45 degrees on the grid
    sign = np.array([-1.0, 1.0])
    u = np.repeat(cu + sign * tu, 2)
    v = np.tile(cv + sign * tv, 2)
    _paint_cells(out, _row_of(v, shape), _col_of(u, shape))
    cols = np.arange(shape.cols)
    du = cols + 0.5 - shape.x0 - cu
    cols, du = cols[np.abs(du) <= tu], du[np.abs(du) <= tu]
    rows = np.arange(shape.rows)
    dv = rows + 0.5 - shape.welt_rows - cv
    rows, dv = rows[np.abs(dv) <= tv], dv[np.abs(dv) <= tv]
    up = b * np.sqrt(np.maximum(1 - (du / a) ** 2, 0))
    side = a * np.sqrt(np.maximum(1 - (dv / b) ** 2, 0))
    for sg in (-1, 1):
        _paint_cells(out, _row_of(cv + sg * up, shape), cols)
        _paint_cells(out, rows, _col_of(cu + sg * side, shape))


def _thick(out: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float,
           shape: PanelShape) -> None:
    """All cells whose centre is within radius (cm) of the segments.

    The area around one segment is convex, so in every row it is a single span; its ends lie on
    one of the two end circles or on one of the two straight sides.
    """
    sw, rh = shape.gauge.stitch_w, shape.gauge.row_h
    lo = _first((np.minimum(a[:, 1], b[:, 1]) - radius) / rh + shape.welt_rows - 0.5)
    hi = _last((np.maximum(a[:, 1], b[:, 1]) + radius) / rh + shape.welt_rows - 0.5)
    k, rows = _ranges(np.maximum(lo, 0), np.minimum(hi, shape.rows - 1))
    if not len(k):
        return
    y = (rows + 0.5 - shape.welt_rows) * rh
    left, right = np.full(len(k), np.inf), np.full(len(k), -np.inf)
    slack = radius * radius + EPS * rh * rh
    for p in (a, b):
        under = slack - (y - p[k, 1]) ** 2
        r = np.sqrt(np.maximum(under, 0))
        left = np.where(under >= 0, np.minimum(left, p[k, 0] - r), left)
        right = np.where(under >= 0, np.maximum(right, p[k, 0] + r), right)
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    unit = d / np.where(length == 0, 1.0, length)[:, None]
    rise = np.where(d[:, 1] == 0, 1.0, d[:, 1])
    for sg in (-radius, radius):
        t = (y - (a[:, 1] + sg * unit[:, 0])[k]) / rise[k]
        x = (a[:, 0] - sg * unit[:, 1])[k] + t * d[k, 0]
        on = (d[k, 1] != 0) & (t >= 0) & (t <= 1)
        left = np.where(on, np.minimum(left, x), left)
        right = np.where(on, np.maximum(right, x), right)
    ok = left <= right
    _paint_spans(out, rows[ok], _first(left[ok] / sw + shape.x0 - 0.5),
                 _last(right[ok] / sw + shape.x0 - 0.5))


def _fill(out: np.ndarray, s: Shape, p: np.ndarray, shape: PanelShape) -> None:
    sw, rh = shape.gauge.stitch_w, shape.gauge.row_h
    x0, y0, x1, y1 = _box(p)
    r0 = max(int(_first(y0 / rh + shape.welt_rows - 0.5)), 0)
    r1 = min(int(_last(y1 / rh + shape.welt_rows - 0.5)), shape.rows - 1)
    if r0 > r1:
        return
    if s.kind == "rect":
        c0 = max(int(_first(x0 / sw + shape.x0 - 0.5)), 0)
        c1 = int(_last(x1 / sw + shape.x0 - 0.5))
        out[r0:r1 + 1, c0:max(c1 + 1, 0)] = True
    elif s.kind == "ellipse":
        if x1 <= x0 or y1 <= y0:
            return
        rows = np.arange(r0, r1 + 1)
        y = (rows + 0.5 - shape.welt_rows) * rh
        half = (x1 - x0) / 2 * np.sqrt(np.maximum(1 - ((2 * y - y0 - y1) / (y1 - y0)) ** 2, 0))
        mid = (x0 + x1) / 2
        _paint_spans(out, rows, _first((mid - half) / sw + shape.x0 - 0.5),
                     _last((mid + half) / sw + shape.x0 - 0.5))
    elif len(p) >= 3:
        # Even-odd rule: every row crosses a closed outline an even number of times. An edge
        # owns its lower end but not its upper end, so corners are counted once.
        q = np.roll(p, -1, axis=0)
        low = np.where((p[:, 1] <= q[:, 1])[:, None], p, q)
        high = np.where((p[:, 1] <= q[:, 1])[:, None], q, p)
        centre = shape.welt_rows - 0.5
        lo, hi = _first(low[:, 1] / rh + centre), _first(high[:, 1] / rh + centre) - 1
        k, rows = _ranges(np.maximum(lo, 0), np.minimum(hi, shape.rows - 1))
        rise = high[:, 1] - low[:, 1]
        t = ((rows - centre) * rh - low[k, 1]) / rise[k]
        x = low[k, 0] + np.clip(t, 0, 1) * (high[k, 0] - low[k, 0])
        order = np.lexsort((x, rows))
        rows, x = rows[order], x[order] / sw + shape.x0 - 0.5
        _paint_spans(out, rows[::2], _first(x[::2]), _last(x[1::2]))


def _fill_mask(s: Shape, p: np.ndarray, shape: PanelShape) -> np.ndarray:
    out = np.zeros(shape.mask.shape, bool)
    if len(p) and s.kind not in ("line", "freehand"):
        _fill(out, s, p, shape)
    return out


def _stroke_mask(s: Shape, p: np.ndarray, shape: PanelShape) -> np.ndarray:
    out = np.zeros(shape.mask.shape, bool)
    if not len(p):
        return out
    a, b = _path(s, p, shape)
    x0, y0, x1, y1 = _box(p)
    if s.kind == "ellipse" and x1 > x0 and y1 > y0:
        _thin_ellipse(out, p, shape)
    else:
        _thin(out, a, b, shape)
    if s.thickness_cm > 0:
        _thick(out, a, b, s.thickness_cm / 2, shape)
    return out


def rasterise_shape(s: Shape, shape: PanelShape) -> tuple[np.ndarray, np.ndarray]:
    """Boolean (fill_mask, stroke_mask) on the full grid, ignoring shape.mask.

    Both are pure geometry: they do not depend on whether the shape has a fill or stroke colour.
    Lines and freehand strokes have no inside, so their fill mask is empty.
    """
    p = _points(s)
    return _fill_mask(s, p, shape), _stroke_mask(s, p, shape)


# --- layers ----------------------------------------------------------------------------------

def _paste(out: np.ndarray, cells: np.ndarray, row0: int, col0: int) -> None:
    """Copy a block of cells into the grid, cutting off what does not fit."""
    h, w = cells.shape
    r0, c0 = max(row0, 0), max(col0, 0)
    r1, c1 = min(row0 + h, out.shape[0]), min(col0 + w, out.shape[1])
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = cells[r0 - row0:r1 - row0, c0 - col0:c1 - col0]


def _image_cells(out: np.ndarray, layer: ImageLayer, shape: PanelShape, design: Design) -> None:
    data = design.images.get(layer.image_key)
    colours = [c for c in map(design.colour, layer.colours) if c is not None]
    if not data or not colours or not (layer.w > 0 and layer.h > 0):
        return
    sw, rh = shape.gauge.stitch_w, shape.gauge.row_h
    # The size in stitches depends only on w and h, so a picture does not change while dragged.
    w = max(1, int(min(np.floor(layer.w / sw + 0.5), _FAR)))
    h = max(1, int(min(np.floor(layer.h / rh + 0.5), _FAR)))
    mid = (layer.x + layer.w / 2) / sw
    left = mid - w / 2 + shape.x0
    # Halves are rounded towards the centre line, as in _col_of.
    col0 = int(_first(left - 0.5) if mid > 0 else _last(left + 0.5))
    row0 = int(_last((layer.y + layer.h / 2) / rh - h / 2 + shape.welt_rows + 0.5))
    qw, qh = min(w, MAX_IMAGE_CELLS), min(h, MAX_IMAGE_CELLS)
    try:
        cells = images.quantise_cached(data, qw, qh, colours, layer.dither, layer.keep_lines,
                                       layer.cut_background)
    except ValueError:
        return                              # a damaged picture must not stop the rest
    if layer.flip:
        cells = cells[:, ::-1]
    cols = np.arange(max(col0, 0), min(col0 + w, shape.cols))
    rows = np.arange(max(row0, 0), min(row0 + h, shape.rows))
    if len(rows) and len(cols):
        out[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = \
            cells[np.ix_((rows - row0) * qh // h, (cols - col0) * qw // w)]


def layer_cells(layer: Layer, shape: PanelShape, design: Design) -> np.ndarray:
    """int16 colour ids on the full grid, NONE where the layer is transparent.
    Ignores shape.mask and the visibility of the layer."""
    out = np.full(shape.mask.shape, NONE, np.int16)
    if isinstance(layer, VectorLayer):
        for s in layer.shapes:
            p = _points(s)
            if s.fill != NONE:
                np.copyto(out, np.int16(s.fill), where=_fill_mask(s, p, shape))
            if s.stroke != NONE:
                np.copyto(out, np.int16(s.stroke), where=_stroke_mask(s, p, shape))
    elif isinstance(layer, ImageLayer):
        _image_cells(out, layer, shape, design)
    elif isinstance(layer, FairIsleLayer):
        h, w = layer.motif.shape
        first = shape.welt_rows + layer.start_row
        rows = np.array(layer.panel_rows(shape), int)
        if len(rows) and h and w:
            index = np.arange(shape.cols) - shape.origin_col
            out[rows[0]:rows[-1] + 1] = \
                layer.motif[np.ix_((rows - first) % h, (index - layer.offset) % w)]
    elif isinstance(layer, StitchLayer):
        _paste(out, layer.cells, layer.row0 + shape.welt_rows, layer.col0 + shape.origin_col)
    return out


def rasterise(panel: PanelDesign, shape: PanelShape, design: Design) -> np.ndarray:
    """The colour id of every stitch of a panel; NONE where there is no stitch."""
    out = np.full(shape.mask.shape, panel.base_colour, np.int16)
    for layer in panel.layers:
        if layer.visible:
            cells = layer_cells(layer, shape, design)
            np.copyto(out, cells, where=cells != NONE)
    if panel.welt_colour != NONE:
        out[:shape.welt_rows] = panel.welt_colour
    out[~shape.mask] = NONE
    return out


# --- picking ---------------------------------------------------------------------------------

def hit_test(layer: VectorLayer, shape: PanelShape, x: float, y: float, tol_cm: float) -> int | None:
    """Index of the topmost shape at a point (cm).

    A shape is hit on any stitch it colours, or within tol_cm of its outline. The inside of a
    shape without a fill colour does not count, so shapes behind it can be reached.
    """
    row, col = shape.cm_to_grid(x, y)
    row, col = int(np.floor(row)), int(np.floor(col))
    inside = 0 <= row < shape.rows and 0 <= col < shape.cols
    at = np.array([x, y], float)
    for n in range(len(layer.shapes) - 1, -1, -1):
        s = layer.shapes[n]
        p = _points(s)
        if not len(p):
            continue
        # Quick way out for the many shapes that are nowhere near; one stitch extra for rounding.
        far = s.thickness_cm / 2 + tol_cm + shape.gauge.stitch_w + shape.gauge.row_h
        if (at < p.min(axis=0) - far).any() or (at > p.max(axis=0) + far).any():
            continue
        a, b = _path(s, p, shape)
        d = b - a
        length2 = (d ** 2).sum(axis=1)
        t = np.clip(((at - a) * d).sum(axis=1) / np.where(length2 == 0, 1.0, length2), 0, 1)
        gap = np.hypot(*(a + t[:, None] * d - at).T).min()
        drawn = s.thickness_cm / 2 if s.stroke != NONE else 0.0
        if gap <= max(drawn, 0.0) + tol_cm:
            return n
        if inside and ((s.fill != NONE and _fill_mask(s, p, shape)[row, col])
                       or (s.stroke != NONE and _stroke_mask(s, p, shape)[row, col])):
            return n
    return None


def flood_region(colours: np.ndarray, row: int, col: int) -> np.ndarray:
    """Boolean 4-connected region with the colour of the given cell. Empty when the cell is
    outside the array or is not a stitch."""
    h, w = colours.shape
    out = np.zeros((h, w), bool)
    if not (0 <= row < h and 0 <= col < w) or colours[row, col] == NONE:
        return out
    # One guard column on the left and right, and one guard row below and above.
    n = w + 2
    same = np.zeros((h + 2, n), np.uint8)
    same[1:-1, 1:-1] = colours == colours[row, col]
    todo = bytearray(same.tobytes())            # 1 = still to be visited
    stack = [(row + 1) * n + col + 1]
    while stack:
        at = stack.pop()
        if not todo[at]:
            continue
        a, b = todo.rfind(0, 0, at) + 1, todo.find(0, at)
        todo[a:b] = bytes(b - a)
        r = a // n
        out[r - 1, a - r * n - 1:b - r * n - 1] = True
        for step in (-n, n):
            pos = todo.find(1, a + step, b + step)
            while pos >= 0:
                stack.append(pos)
                end = todo.find(0, pos, b + step)
                pos = todo.find(1, end, b + step) if end >= 0 else -1
    return out
