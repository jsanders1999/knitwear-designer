"""The pieces that are attached to a panel, laid against its edges as if they were sewn on.

Every point near an edge is traced across the seam: the same distance along the edge, and the same
distance into the attached piece. At a straight seam this is the whole piece, turned so that the
edges meet. At a curved armhole it is right at the seam and gets distorted farther away.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..garment.seams import Seam
from ..garment.shape import PanelShape
from .model import NONE

FINE = 3            # ghost cells per stitch, because attached pieces are often turned
REACH = 4           # stitches over which the steps of a slanted edge are filled
OVERLAP = 1.2       # cm that the smooth seam line may run inside the stepped edge
UNDERARM = 4.0      # cm that an armhole seam is continued below its start
BAND = -2           # in GhostMap.panel: the button band


def nearest_stitch(mask: np.ndarray, reach: int = REACH) -> np.ndarray:
    """For every cell, with ``reach`` cells added around the panel, the flat index of the stitch
    there or of one at most ``reach`` steps away; -1 if there is none."""
    h, w = mask.shape
    out = np.full((h + 2 * reach, w + 2 * reach), -1, np.int64)
    out[reach:-reach, reach:-reach] = np.where(mask, np.arange(h * w).reshape(h, w), -1)
    for _ in range(reach):
        old = out.copy()
        for to, frm in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:]),
                        (np.s_[1:], np.s_[:-1]), (np.s_[:-1], np.s_[1:])):
            np.copyto(out[to], old[frm], where=out[to] < 0)
    return out


@dataclass
class GhostMap:
    """What lies around one panel. Cell (0, 0) starts ``cols0`` stitches left of the panel, at the hem."""
    shape: PanelShape
    cols0: int
    names: list[str]
    panel: np.ndarray       # index in names, BAND, or -1
    stitch: np.ndarray      # flat index of the stitch in that panel
    labels: list[tuple[str, float, float]] = field(default_factory=list)    # panel, x and y in cm

    def colours(self, rasters: dict[str, np.ndarray], band_colour: int) -> np.ndarray:
        out = np.full(self.panel.shape, NONE, np.int16)
        for k, n in enumerate(self.names):
            here = self.panel == k
            out[here] = rasters[n].ravel()[self.stitch[here]]
        out[self.panel == BAND] = band_colour
        return out

    def extent(self) -> tuple[float, float, float, float]:
        """x0, x1, y0, y1 in cm."""
        g, (h, w) = self.shape.gauge, self.panel.shape
        x = (-self.cols0 - self.shape.x0) * g.stitch_w
        y = -self.shape.welt_rows * g.row_h
        return x, x + w / FINE * g.stitch_w, y, y + h / FINE * g.row_h

    def at(self, x: float, y: float) -> tuple[str, int] | None:
        """(panel, flat stitch index) of the attached stitch at a point."""
        row, col = self.shape.cm_to_grid(x, y)
        r, c = int(np.floor(row * FINE)), int(np.floor((col + self.cols0) * FINE))
        if 0 <= r < self.panel.shape[0] and 0 <= c < self.panel.shape[1] and self.panel[r, c] >= 0:
            return self.names[self.panel[r, c]], int(self.stitch[r, c])
        return None


def ghost_map(name: str, shapes: dict[str, PanelShape], sewn: list[Seam], depth_cm: float) -> GhostMap:
    s = shapes[name]
    sw, rh = s.gauge.stitch_w, s.gauge.row_h
    side, above = int(np.ceil(depth_cm / sw)) + 1, int(np.ceil(depth_cm / rh)) + 1
    h, w = (s.rows + above) * FINE, (s.cols + 2 * side) * FINE
    free = np.ones((h, w), bool)
    free[:s.rows * FINE, side * FINE:(side + s.cols) * FINE] = ~np.repeat(np.repeat(s.mask, FINE, 0), FINE, 1)
    x = ((np.arange(w) + 0.5) / FINE - side - s.x0) * sw
    y = ((np.arange(h) + 0.5) / FINE - s.welt_rows) * rh

    best = np.full((h, w), np.inf, np.float32)
    owner = np.full((h, w), -1, np.int8)            # number of the (own edge, attached edge) pair
    along, away = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    pairs = [(own, other, seam.gap) for seam in sewn for own, other in seam.seen_from(name)]
    kinds = [seam.kind for seam in sewn for _ in seam.seen_from(name)]
    for n, (own, other, _) in enumerate(pairs):
        for k, normal in enumerate(own.outward()):
            p, q = own.points[k], own.points[k + 1]
            length = float(np.hypot(*(q - p)))
            if length < 1e-6:
                continue
            t = (q - p) / length
            # Only the cells that this piece of the edge can reach.
            corner = np.stack([p, q, p + normal * depth_cm, q + normal * depth_cm])
            c0, c1 = np.searchsorted(x, [corner[:, 0].min() - OVERLAP, corner[:, 0].max() + OVERLAP])
            r0, r1 = np.searchsorted(y, [corner[:, 1].min() - OVERLAP, corner[:, 1].max() + OVERLAP])
            if c0 >= c1 or r0 >= r1:
                continue
            dx, dy = x[c0:c1][None] - p[0], y[r0:r1][:, None] - p[1]
            u, d = dx * t[0] + dy * t[1], dx * normal[0] + dy * normal[1]
            # Around a bend in the edge the nearest point is the bend itself.
            lo = -np.inf if k else -1e-6 - UNDERARM * (own.at[0] == 0 and kinds[n] == "armhole")
            hi = np.inf if k < len(own.points) - 2 else length + 1e-6
            v = np.clip(u, min(lo, 0) if k == 0 else 0, length)
            dist = np.hypot(u - v, d)
            box = np.s_[r0:r1, c0:c1]
            if lo < -1e-3:          # below the armhole the side seam comes first
                u = np.where(y[r0:r1][:, None] < p[1], -np.inf, u)
            ok = free[box] & (u >= lo) & (u <= hi) & (d >= -OVERLAP) & (dist <= depth_cm) & (dist < best[box])
            best[box] = np.where(ok, dist, best[box])
            owner[box] = np.where(ok, n, owner[box])
            away[box] = np.where(ok, np.where(d < 0, d, dist), away[box])
            at = own.at[k] + (own.at[k + 1] - own.at[k]) * v / length
            along[box] = np.where(ok, at, along[box])

    names = sorted({o.panel for _, o, _ in pairs})
    panel, stitch = np.full((h, w), -1, np.int8), np.zeros((h, w), np.int64)
    near = {m: nearest_stitch(shapes[m].mask) for m in names}
    labels = []
    for n, (own, other, gap) in enumerate(pairs):
        rr, cc = np.nonzero(owner == n)
        if not len(rr):
            continue
        at, d = along[rr, cc].astype(float), away[rr, cc].astype(float) - gap
        o = shapes[other.panel]
        # Edges may differ by a few rows; what sticks out is not sewn to anything.
        inside = at <= other.at[-1] + 1e-3
        pos = other.point(at) - other.outward_at(at) * d[:, None]
        # Above the underarm the attached piece simply runs on below its armhole.
        rate = (other.points[1] - other.points[0]) / (other.at[1] - other.at[0])
        pos += np.minimum(at - other.at[0], 0)[:, None] * rate
        row, col = o.cm_to_grid(pos[:, 0], pos[:, 1])
        row, col = np.floor(row).astype(int) + REACH, np.floor(col).astype(int) + REACH
        size = near[other.panel].shape
        inside &= (row >= 0) & (row < size[0]) & (col >= 0) & (col < size[1])
        found = np.full(len(rr), -1, np.int64)
        found[inside] = near[other.panel][row[inside], col[inside]]
        # Filling is for the steps of the edge, not for the outside of the attached piece.
        r2, c2 = row - REACH, col - REACH
        real = (r2 >= 0) & (r2 < o.rows) & (c2 >= 0) & (c2 < o.cols)
        real[real] = o.mask[r2[real], c2[real]]
        found[~real & (d > OVERLAP)] = -1
        band = (d < 0) & (gap > 0)
        ok = (found >= 0) | band
        panel[rr[ok], cc[ok]] = np.where(band[ok], BAND, names.index(other.panel))
        stitch[rr[ok], cc[ok]] = np.where(band[ok], 0, found[ok])
        mid = ok & (d > 0.3 * depth_cm) & (d < 0.7 * depth_cm)
        if mid.any():
            m = np.stack([x[cc[mid]], y[rr[mid]]], axis=1)
            labels.append((other.panel, *m[np.hypot(*(m - m.mean(axis=0)).T).argmin()].tolist()))
    return GhostMap(s, side, names, panel, stitch, labels)
