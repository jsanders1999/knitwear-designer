"""Which edges of the panels are sewn together, and which points on them meet.

Seen from the right side, the pieces follow each other around the body from left to right:
front, left sleeve, back, right sleeve, and the front again. So the right edge of the front joins
the left edge of the back, and no piece has to be mirrored.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .shape import PanelShape

BAND_PULL = 0.8         # rib is about this much narrower than the same stitches in stocking stitch
SMOOTH = 1.5            # stitches that the steps of a slanted edge may differ from the seam line
MIN_ROWS = 3            # rows a piece needs below and above its armhole to be sewn
EASE_ROWS = 4           # raglan edges that differ more than this are eased in, not cut off


@dataclass(frozen=True)
class Edge:
    """One side of a seam, from the hem or armhole upwards.

    ``points`` are (x, y) in cm on the panel. Points of two edges with the same ``at`` are sewn
    together. ``side`` is 1 for the right half of the panel and -1 for the left half.
    """
    panel: str
    points: np.ndarray
    at: np.ndarray
    side: int

    def outward(self) -> np.ndarray:
        """Unit vector pointing out of the panel, for every piece between two points."""
        d = np.diff(self.points, axis=0)
        n = self.side * np.stack([d[:, 1], -d[:, 0]], axis=1)
        return n / np.maximum(np.hypot(*n.T), 1e-9)[:, None]

    def outward_at(self, at) -> np.ndarray:
        """The outward direction at a point of the seam, turning gradually where the edge bends."""
        n = self.outward()
        mid = (self.at[1:] + self.at[:-1]) / 2
        return np.stack([np.interp(at, mid, n[:, k]) for k in (0, 1)], axis=-1)

    def point(self, at) -> np.ndarray:
        return np.stack([np.interp(at, self.at, self.points[:, k]) for k in (0, 1)], axis=-1)


@dataclass(frozen=True)
class Seam:
    kind: str           # side | armhole | shoulder | underarm | front
    a: Edge
    b: Edge
    gap: float = 0.0    # cm of button band between the two edges

    def seen_from(self, panel: str) -> list[tuple[Edge, Edge]]:
        """(own edge, attached edge); two entries for a sleeve that is sewn to itself."""
        return [(e, o) for e, o in ((self.a, self.b), (self.b, self.a)) if e.panel == panel]


def simplify(points: np.ndarray, tol: float) -> np.ndarray:
    """Indices of the points that keep a line within ``tol`` (Douglas-Peucker)."""
    a = np.asarray(points, float)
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
    return np.flatnonzero(keep)


def outer(s: PanelShape, side: int) -> np.ndarray:
    """Column boundary of the outermost stitch in every row."""
    if side > 0:
        return s.cols - s.mask[:, ::-1].argmax(axis=1)
    return s.mask.argmax(axis=1)


def inner(s: PanelShape, side: int) -> np.ndarray:
    """Column boundary on the neck side of the outermost run of stitches in every row."""
    runs = [s.row_runs(r) for r in range(s.rows)]
    return np.array([r[-1][0] if side > 0 else r[0][1] for r in runs])


def _cm(s: PanelShape, cols, rows) -> np.ndarray:
    return np.stack([(np.asarray(cols, float) - s.x0) * s.gauge.stitch_w,
                     (np.asarray(rows, float) - s.welt_rows) * s.gauge.row_h], axis=1)


def _run(s: PanelShape, side: int, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    """(points, rows) of a smooth line along the steps of the outline, from row first up to last."""
    r = np.arange(first, last) + 0.5
    p = _cm(s, outer(s, side)[first:last], r)
    k = simplify(p, SMOOTH * s.gauge.stitch_w)
    p, r = p[k], r[k].astype(float)
    if len(r) > 1:                  # half a row more at both ends
        a, b = 0.5 / (r[1] - r[0]), 0.5 / (r[-1] - r[-2])
        p[0], p[-1] = p[0] - a * (p[1] - p[0]), p[-1] + b * (p[-1] - p[-2])
        r[0], r[-1] = first, last
    return p, r


def _length(p: np.ndarray) -> np.ndarray:
    d = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))))
    return d / max(d[-1], 1e-9)


def straight_edge(s: PanelShape, side: int) -> Edge:
    """From the cast-on to the armhole, matched row by row."""
    return Edge(s.name, *_run(s, side, 0, s.markers["armhole"]), side)


def armhole_edge(s: PanelShape, side: int, raglan: bool, sleeve: bool) -> Edge:
    """From the stitches cast off at the underarm (which are left out) to the top."""
    arm = s.markers["armhole"]
    p, r = _run(s, side, arm, s.rows if raglan or sleeve else s.markers["shoulder"])
    if raglan:
        return Edge(s.name, p, r - arm, side)
    if sleeve:                                              # the top is sewn across the shoulder
        p = np.concatenate((p, _cm(s, [s.x0], [s.rows])))
    return Edge(s.name, p, _length(p), side)


def shoulder_profile(s: PanelShape, side: int, stitches: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(column boundaries, rows) along the top of one shoulder, from the armhole to the neck.

    ``stitches`` ends it that many stitches from the armhole. On the back it can also run on into the
    neck, because the back is cast off straight across."""
    first = min(s.markers["shoulder"], s.rows)
    a, b = s.row_runs(s.rows - 1)[-1 if side > 0 else 0]
    neck = {("back", 1): b, ("back", -1): a}.get((s.name, side), a if side > 0 else b)
    start = int(outer(s, side)[first - 1])
    whole = abs(start - neck)
    n = np.unique([0, whole] if stitches is None else [0, min(whole, stitches), stitches])
    rows = np.interp(n, [0, whole], [first, s.rows]) if whole else np.full(len(n), float(s.rows))
    return start - side * n.astype(float), rows


def shoulder_edges(front: PanelShape, back: PanelShape, side: int) -> tuple[Edge, Edge] | None:
    """Both sides of a shoulder seam, matched stitch by stitch from the armhole. When the neck of the
    front is wider or narrower than the booklet's, the front decides where the back neck begins."""
    cols, _ = shoulder_profile(front, side)
    n = int(abs(cols[0] - cols[-1]))
    if n < 1:
        return None
    out = []
    for s, k in ((front, side), (back, -side)):
        cols, rows = shoulder_profile(s, k, n)
        out.append(Edge(s.name, _cm(s, cols, rows), np.abs(cols - cols[0]), k))
    return out[0], out[1]


def sewable(s: PanelShape) -> bool:
    """False for a piece that ends at the armhole, which a small size with a deep, wide neck can do."""
    return s.rows - s.markers["armhole"] >= MIN_ROWS and s.markers["armhole"] >= MIN_ROWS


def centre_edge(s: PanelShape, side: int) -> Edge:
    """Front edge of a cardigan, up to the neck."""
    top = s.markers.get("neck", s.rows)
    return Edge(s.name, _cm(s, [s.x0, s.x0], [0, top]), np.array([0.0, float(top)]), side)


def _raglan(a: Edge, b: Edge) -> tuple[Edge, Edge]:
    """Edges of clearly different length are sewn on evenly; otherwise row meets row."""
    if abs(a.at[-1] - b.at[-1]) > EASE_ROWS:
        a = replace(a, at=a.at * b.at[-1] / a.at[-1])
    return a, b


def seams(shapes: dict[str, PanelShape], construction: str, band_cm: float = 0.0) -> list[Seam]:
    """Every seam of the garment. ``band_cm`` is the width of the closed button band."""
    raglan = construction == "raglan"
    half = "left_front" in shapes
    back = shapes["back"]
    # "left" is the wearer's left: the right half of the front and the left half of the back.
    out = []
    for hand, side in (("left", 1), ("right", -1)):
        front, sleeve = shapes[f"{hand}_front" if half else "front"], shapes[f"{hand}_sleeve"]
        out.append(Seam("side", straight_edge(front, side), straight_edge(back, -side)))
        for body, k in ((front, side), (back, -side)):
            if not (sewable(body) and sewable(sleeve)):
                continue
            a, b = armhole_edge(body, k, raglan, False), armhole_edge(sleeve, -k, raglan, True)
            out.append(Seam("armhole", *(_raglan(a, b) if raglan else (a, b))))
        out.append(Seam("underarm", straight_edge(sleeve, 1), straight_edge(sleeve, -1)))
        pair = shoulder_edges(front, back, side) if not raglan and sewable(front) else None
        if pair:
            out.append(Seam("shoulder", *pair))
    if half:
        out.append(Seam("front", centre_edge(shapes["left_front"], -1), centre_edge(shapes["right_front"], 1), band_cm))
    return out
