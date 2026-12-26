"""Turns the flat panels into one sewn mesh for the 3D preview. No drawing here.

Every panel becomes a grid of points: levels from the hem up, columns from left to right as seen
from the right side. Levels are chosen by the seams, so that points on two edges that are sewn
together match one to one and simply become the same particle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .seams import SMOOTH, _cm, armhole_edge, inner, sewable, shoulder_edges, shoulder_profile, simplify, straight_edge
from .shape import PanelShape

OUTER, CENTRE, SLEEVE, BAND = 9, 8, 18, 3       # columns of the outer parts, the middle, a sleeve, a button band
SPACING = 2.2                                   # cm between levels


@dataclass
class Grid:
    """One panel or band. All arrays are [level, column]."""
    name: str
    x: np.ndarray               # cm on the panel
    y: np.ndarray
    col: np.ndarray             # position in stitches and rows, for the picture
    row: np.ndarray
    solid: np.ndarray           # [levels-1, columns-1]: False inside the neck opening
    arm: int                    # level of the armhole corner
    ids: np.ndarray | None = None


@dataclass
class Sewn:
    grids: dict[str, Grid]
    count: int                  # number of particles
    faces: np.ndarray           # [n, 4] particles, counter-clockwise seen from outside
    neck: np.ndarray            # particles around the neck opening
    shoulders: np.ndarray       # particles on top of the shoulders, from the neck to the sleeve
    raglan: bool
    band_cm: float
    neckband_cm: float


def _spread(hard, spacing: float) -> np.ndarray:
    """The given values with evenly spaced ones between them."""
    hard = np.unique(np.round(hard, 6))
    parts = [np.linspace(a, b, max(1, int(np.ceil((b - a) / spacing))) + 1)[:-1] for a, b in zip(hard, hard[1:])]
    return np.concatenate(parts + [hard[-1:]])


def _neckline(s: PanelShape):
    """(x of the neck edge as a function of y, y where the opening starts); None without opening."""
    first = s.markers.get("neck")
    if first is None or first >= s.rows:
        return None
    side = 1 if s.name != "right_front" else -1
    r = np.arange(first, s.rows) + 0.5
    p = _cm(s, inner(s, side)[first:], r)
    p[:, 0] = np.abs(p[:, 0])
    p = p[simplify(p, SMOOTH * s.gauge.stitch_w)]
    return (lambda y: np.interp(y, p[:, 1], p[:, 0])), (first - s.welt_rows) * s.gauge.row_h


def _grid(s: PanelShape, x, y, solid, arm) -> Grid:
    g = s.gauge
    return Grid(s.name, x, y, x / g.stitch_w + s.x0, y / g.row_h + s.welt_rows, solid, arm)


class _Union:
    def __init__(self, n: int):
        self.up = np.arange(n)

    def find(self, i: int) -> int:
        while self.up[i] != i:
            self.up[i] = i = self.up[self.up[i]]
        return i

    def join(self, a, b):
        for i, j in zip(np.ravel(a).tolist(), np.ravel(b).tolist()):
            i, j = self.find(i), self.find(j)
            self.up[max(i, j)] = min(i, j)


class NotSewable(ValueError):
    """The outlines leave nothing to sew together."""


def sew(shapes: dict[str, PanelShape], construction: str, band_cm: float, neckband_cm: float,
        folded_hem: bool = False) -> Sewn:
    """``folded_hem``: half of the welt is turned to the inside and does not show."""
    raglan = construction == "raglan"
    half = "left_front" in shapes
    front, back, sleeve = shapes["left_front" if half else "front"], shapes["back"], shapes["left_sleeve"]
    rh = front.gauge.row_h
    for s in (front, back, sleeve):
        if not sewable(s):
            raise NotSewable(f"The {s.title.lower()} ends at the armhole. Make the neck less deep or less wide.")
    pair = None if raglan else shoulder_edges(front, back, 1)
    if not raglan and pair is None:
        raise NotSewable("The front has no shoulder stitches left. Make the neck less wide.")
    welt = 0.5 if folded_hem else 1.0                   # part of the welt that shows
    edges = {n: armhole_edge(s, 1, raglan, n == "sleeve") for n, s in (("front", front), ("back", back), ("sleeve", sleeve))}
    neckline = _neckline(front)
    y_arm, y_top = ((front.markers["armhole"] - front.welt_rows) * rh, (front.rows - front.welt_rows) * rh)
    y_sh = y_top if raglan else (front.markers["shoulder"] - front.welt_rows) * rh
    y_neck = neckline[1] if neckline else y_top
    # Just above its start a round neckline is nearly level, so it needs closer levels there.
    flat = neckline and neckline[0](y_neck) > 2.0
    fine = [y_neck + k for k in ((0, 0.6, 1.6) if flat else (0,))] if neckline else []
    low = -front.welt_rows * rh * welt

    # --- levels on the front, as heights; other pieces follow through the seams
    body = _spread([low, 0, y_arm] + [y for y in fine if 0 < y < y_arm], SPACING)
    e = edges["front"]
    rising = e.points[:, 1] + np.arange(len(e.at)) * 1e-9
    at = lambda y: np.interp(y, rising, e.at) / e.at[-1]
    length = np.hypot(*np.diff(e.points, axis=0).T).sum()
    yoke = _spread([0, 1] + [at(y) for y in fine if y_arm + rh < y < y_sh - rh], SPACING / length)
    # The stitches cast off at the underarm lie on one row. A level that starts slightly higher keeps
    # the mesh there from folding flat.
    yoke[0] = 0.6 * yoke[1]
    # Above the armhole a set-in shoulder rises towards the neck. If the front has no height left there,
    # its levels fall together, but the back still has them.
    slope = np.zeros(0)
    if not raglan:
        slope = np.unique([0.5, 1.0] + [(y - y_sh) / (y_top - y_sh) for y in fine if y_sh < y < y_top])
    arm = len(body) - 1

    def torso(s: PanelShape, edge, is_front: bool, sides: tuple[int, ...]) -> Grid:
        k = (s.markers["armhole"] - s.welt_rows) * s.gauge.row_h / y_arm
        heights = np.where(body > 0, body * k, body)
        hem = straight_edge(s, sides[-1])
        wide = np.interp(heights / s.gauge.row_h + s.welt_rows, hem.at, np.abs(hem.points[:, 0]))
        cap = edge.point(yoke * edge.at[-1])
        ys = np.concatenate((heights, cap[:, 1], np.full(len(slope), cap[-1, 1])))
        out = np.concatenate((wide, cap[:, 0], np.full(len(slope), cap[-1, 0])))
        part = np.concatenate((np.zeros(len(heights) + len(cap)), slope))

        def rise(x):
            """How far the shoulder rises above the armhole at a distance from the centre line."""
            if raglan:
                return np.zeros(np.shape(x))
            edge_x, edge_y = _cm(s, *shoulder_profile(s, sides[-1])).T
            return np.interp(np.abs(x), np.abs(edge_x[::-1]), edge_y[::-1]) - cap[-1, 1]
        # Height where the outer part meets the middle.
        at_neck = ys + part * rise(abs(pair[0 if is_front else 1].points[-1, 0]) if pair else 0.0)
        if is_front and neckline:
            first = int(np.searchsorted(at_neck, y_neck - 1e-4))
            ratio = neckline[0](y_neck) / out[first]
            t = np.clip((y_neck - at_neck) / 15.0, 0, 1)
            mid = np.where(np.arange(len(ys)) >= first, neckline[0](at_neck), out * (ratio + (0.4 - ratio) * t))
        else:
            first = len(ys)
            neck_x = 0.4 * out[-1] if raglan else abs(pair[1].points[-1, 0])
            ratio = neck_x / out[-1]
            mid = out * (ratio + (0.4 - ratio) * np.clip((at_neck[-1] - at_neck) / 15.0, 0, 1))
        if len(sides) == 1:                                 # half a front, from its own edge outwards
            mid = np.where(np.arange(len(ys)) >= first, mid, 0.0)
        mid = np.minimum(mid, out)
        u = np.linspace(0, 1, OUTER + 1)
        right = mid[:, None] + (out - mid)[:, None] * u
        ry = ys[:, None] + part[:, None] * rise(right[-1])
        if len(sides) == 1:
            solid = np.ones((len(ys) - 1, OUTER), bool)
            return _grid(s, right if sides[0] > 0 else -right[:, ::-1], ry if sides[0] > 0 else ry[:, ::-1], solid, arm)
        c = np.linspace(-1, 1, CENTRE + 1)[1:-1]
        x = np.concatenate((-right[:, ::-1], mid[:, None] * c, right), axis=1)
        y = np.concatenate((ry[:, ::-1], ys[:, None] + part[:, None] * rise(mid[-1] * c), ry), axis=1)
        solid = np.ones((len(ys) - 1, x.shape[1] - 1), bool)
        solid[first:, OUTER:OUTER + CENTRE] = False
        return _grid(s, x, y, solid, arm)

    def arm_grid(s: PanelShape) -> Grid:
        edge = straight_edge(s, 1)
        y1 = (s.markers["armhole"] - s.welt_rows) * s.gauge.row_h
        ys = _spread([-s.welt_rows * s.gauge.row_h * welt, 0, y1], SPACING)
        out = np.interp(ys / s.gauge.row_h + s.welt_rows, edge.at, edge.points[:, 0])
        cap = edges["sleeve"].point(yoke * edges["sleeve"].at[-1])
        k = len(ys) - 1
        ys, out = np.concatenate((ys, cap[:, 1])), np.concatenate((out, cap[:, 0]))
        x = out[:, None] * np.linspace(-1, 1, SLEEVE + 1)
        return _grid(s, x, np.repeat(ys[:, None], SLEEVE + 1, 1), np.ones((len(ys) - 1, SLEEVE), bool), k)

    grids = {"back": torso(back, edges["back"], False, (-1, 1))}
    if half:
        grids["left_front"] = torso(front, edges["front"], True, (1,))
        grids["right_front"] = torso(shapes["right_front"], edges["front"], True, (-1,))
        lf = grids["left_front"]
        n = int(np.searchsorted(lf.y[:, 0], y_neck - 1e-4)) + 1
        x = np.repeat(np.linspace(0, band_cm, BAND + 1)[None], n, 0)
        y = np.repeat(lf.y[:n, :1], BAND + 1, 1)
        # Knitted lengthwise: its stitches run up the front.
        grids["band"] = Grid("band", x, y, y / front.gauge.stitch_w, x / rh, np.ones((n - 1, BAND), bool), 0)
    else:
        grids["front"] = torso(front, edges["front"], True, (-1, 1))
    for hand in ("left", "right"):
        grids[f"{hand}_sleeve"] = arm_grid(shapes[f"{hand}_sleeve"])

    # --- sew: points that belong together become one particle
    total = 0
    for g in grids.values():
        g.ids = total + np.arange(g.x.size).reshape(g.x.shape)
        total += g.x.size
    u = _Union(total)
    b = grids["back"].ids
    fronts = {1: grids["left_front" if half else "front"].ids, -1: grids["right_front" if half else "front"].ids}
    last = arm + 1 + len(yoke)                              # one past the top of the armhole
    for side, hand in ((1, "left"), (-1, "right")):
        f, sl = fronts[side], grids[f"{hand}_sleeve"]
        k = sl.arm
        fe, be = f[:, -1 if side > 0 else 0], b[:, 0 if side > 0 else -1]
        to_front, to_back = sl.ids[:, 0 if side > 0 else -1], sl.ids[:, -1 if side > 0 else 0]
        u.join(fe[:arm + 1], be[:arm + 1])
        u.join(fe[arm:last], to_front[k:])
        u.join(be[arm:last], to_back[k:])
        u.join(to_front[:k + 1], to_back[:k + 1])
        if len(slope):
            u.join(np.repeat(fe[last - 1], len(slope)), fe[last:])
            u.join(np.repeat(be[last - 1], len(slope)), be[last:])
            a = f[-1, -OUTER - 1:] if side > 0 else f[-1, OUTER::-1]
            u.join(a, b[-1, OUTER::-1] if side > 0 else b[-1, -OUTER - 1:])
    if half:
        d = grids["band"].ids
        u.join(d[:, 0], fronts[-1][:len(d), -1])
        u.join(d[:, -1], fronts[1][:len(d), 0])
    for g in grids.values():                                # where a level narrows to a single point
        for a, c in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
            same = np.hypot(g.x[a] - g.x[c], g.y[a] - g.y[c]) < 1e-6
            u.join(g.ids[a][same], g.ids[c][same])
    roots = np.array([u.find(i) for i in range(total)])
    # The hole of the neck leaves points that belong to no face.
    faces = np.concatenate([_quads(g.ids, g.solid) for g in grids.values()])
    used, small = np.unique(roots[faces], return_inverse=True)
    number = np.full(total, -1)
    number[used] = np.arange(len(used))
    for g in grids.values():
        g.ids = number[roots[g.ids]]
    faces = small.reshape(-1, 4)
    top = grids["back"].ids[-1, grids["back"].ids.shape[1] // 2]
    neck = _loop(faces, int(top))

    if raglan:
        ridge = [grids[f"{h}_sleeve"].ids[-6:, SLEEVE // 2] for h in ("left", "right")]
    else:
        ridge = [grids["back"].ids[-1, :OUTER + 1], grids["back"].ids[-1, -OUTER - 1:]]
    shoulders = np.unique(np.concatenate(ridge))

    if neckband_cm > 0:
        n = max(2, int(np.ceil(neckband_cm / 1.2)))
        ids = np.concatenate((neck[None], len(used) + np.arange(n * len(neck)).reshape(n, -1)))
        ids = np.concatenate((ids, ids[:, :1]), axis=1)[:, ::-1]        # closed, garment below it
        size = _edge_lengths(grids, ids[0])
        x = np.repeat(np.concatenate(([0], np.cumsum(size)))[None], n + 1, 0)
        y = np.repeat(np.linspace(0, neckband_cm, n + 1)[:, None], x.shape[1], 1)
        grids["neckband"] = Grid("neckband", x, y, x / front.gauge.stitch_w, y / rh, np.ones((n, x.shape[1] - 1), bool), 0, ids)
        faces = np.concatenate((faces, _quads(ids, grids["neckband"].solid)))
        count = len(used) + n * len(neck)
    else:
        count = len(used)
    return Sewn(grids, count, faces, neck, shoulders, raglan, band_cm if half else 0.0, neckband_cm)


def _quads(ids: np.ndarray, solid: np.ndarray) -> np.ndarray:
    q = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], axis=-1)
    return q[solid]


def _loop(faces: np.ndarray, start: int) -> np.ndarray:
    """The boundary of the mesh through one particle, in order."""
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    ok = a != b
    a, b = a[ok], b[ok]
    n = int(faces.max()) + 1
    free = ~np.isin(a.astype(np.int64) * n + b, b.astype(np.int64) * n + a)
    after = dict(zip(a[free].tolist(), b[free].tolist()))
    out, i = [start], after[start]
    while i != start and len(out) <= len(after):
        out.append(i)
        i = after[i]
    return np.array(out)


def _edge_lengths(grids: dict[str, Grid], loop: np.ndarray) -> np.ndarray:
    """Knitted length between consecutive particles of a loop."""
    known = {}
    for g in grids.values():
        for a, c in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
            d = np.hypot(g.x[a] - g.x[c], g.y[a] - g.y[c])
            for i, j, v in zip(g.ids[a].ravel().tolist(), g.ids[c].ravel().tolist(), d.ravel().tolist()):
                known[i, j] = known[j, i] = v
    return np.array([known.get((i, j), 0.5) for i, j in zip(loop.tolist(), loop[1:].tolist())])
