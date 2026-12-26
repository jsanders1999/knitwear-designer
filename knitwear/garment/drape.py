"""Lets the sewn mesh settle over a simple body, for the 3D preview.

Position based dynamics: every particle falls a little, then the knitting pulls neighbours back to
their knitted distance and the body pushes out what is inside it. This gives an impression of the
finished garment, not a fitting: the body is derived from the size of the garment itself.

World coordinates in cm: x to the wearer's left, y up from the top of the welt, z to the front.
"""
from __future__ import annotations

import numpy as np

from .seams import BAND_PULL
from .sewing import SPACING, Sewn, _edge_lengths

EASE = 0.93                 # body circumference as part of the garment's
FLAT = 0.64                 # depth of the chest as part of its width
ARM_DOWN = np.radians(38)   # angle of the arms below the horizontal; lower arms crease the underarm
NEAR = 0.25                 # cm between the skin and the middle of the fabric
STEPS = 110                 # steps until it has settled
FALL = 0.012                # cm per step
BENT = 14                   # levels over which the sleeve bends into its cap at the start
STIFF = 60                  # steps during which the fabric is stiffer than knitting
INNER = 9                   # corrections in every step


class Body:
    """Smoothly joined round cones; the chest one is wider than deep."""

    def __init__(self, sewn: Sewn):
        g = sewn.grids
        back, sleeve = g["back"], g["left_sleeve"]
        half = back.x[back.arm].max()                       # a quarter of the chest
        self.a = 4 * half * EASE / (4 * (1 - FLAT) + 2 * np.pi * FLAT)      # half the chest width
        self.b = FLAT * self.a                                              # half its depth
        self.arm_y = back.y[back.arm, 0]
        depth = back.y[-1].max() - self.arm_y
        ring = 2 * sleeve.x[:, -1] / (2 * np.pi)            # radius of the sleeve at every level
        self.upper = 0.88 * ring[sleeve.arm]
        self.wrist = 0.82 * ring[0]
        self.sleeve = sleeve.y[sleeve.arm, 0] - sleeve.y[0, 0]
        self.dir = np.array([np.cos(ARM_DOWN), -np.sin(ARM_DOWN), 0.0])
        tip = self.arm_y + 0.62 * depth
        r = min(self.upper, 0.24 * depth)
        self.shoulder = np.array([max(self.a * 1.04 - r, 0.3 * self.a), tip - r, 0.0])
        self.neck_r = min(0.80 * _length(sewn, sewn.neck) / (2 * np.pi), 0.30 * self.a)
        base = np.array([0.55 * self.neck_r, self.arm_y + 0.80 * depth - r, 0.06 * self.b])
        # The sleeve starts about one radius down the arm; the arm reaches a little out of the cuff.
        elbow = self.shoulder + self.dir * 1.2 * self.upper
        end = elbow + self.dir * (self.sleeve + 14)
        r_end = self.wrist + (self.wrist - self.upper) * 14 / max(self.sleeve, 10)
        # (from, to, radius at both ends)
        self.cones = []
        for m in (1, -1):
            f = np.array([m, 1, 1])
            self.cones += [(base * f, self.shoulder * f, 0.9 * r, r), (self.shoulder * f, elbow * f, r, self.upper),
                           (elbow * f, end * f, self.upper, max(r_end, 0.5 * self.wrist))]
        self.cones.append((np.array([0, self.arm_y + 0.6 * depth, 0.1 * self.b]),
                           np.array([0, self.arm_y + 1.7 * depth, 0.3 * self.b]), self.neck_r, self.neck_r * 0.92))
        self.chest = (-1e4, self.arm_y + 0.66 * depth - self.b)
        self.blend = 0.13 * self.b

    def push(self, p: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance to the skin, direction away from it). ``allowed`` says per particle which of the
        parts it can touch: [torso, shoulder, upper arm and arm on the left, the same on the right, neck]."""
        n, parts = allowed.shape
        dist, away = np.empty((n, parts)), np.empty((n, parts, 3))
        core = np.stack([np.clip(p[:, 0], self.b - self.a, self.a - self.b),
                         np.clip(p[:, 1], *self.chest), np.zeros(n)], axis=1)
        dist[:, 0], away[:, 0] = _out(p - core, self.b)
        for k, (a, b, ra, rb) in enumerate(self.cones):
            d = b - a
            t = np.clip((p - a) @ d / (d @ d), 0, 1)
            dist[:, k + 1], away[:, k + 1] = _out(p - a - t[:, None] * d, ra + (rb - ra) * t)
        dist = np.where(allowed, dist, 1e3)
        low = dist.min(axis=1)
        w = np.exp(-(dist - low[:, None]) / self.blend)
        s = w.sum(axis=1)
        out = low - self.blend * np.log(s)
        direction = np.einsum("nk,nkc->nc", w, away)
        return out, direction / np.maximum(np.linalg.norm(direction, axis=1), 1e-9)[:, None]


def _out(d: np.ndarray, radius) -> tuple[np.ndarray, np.ndarray]:
    r = np.linalg.norm(d, axis=1)
    return r - radius, d / np.maximum(r, 1e-9)[:, None]


def _length(sewn: Sewn, loop: np.ndarray) -> float:
    return float(_edge_lengths(sewn.grids, np.append(loop, loop[0])).sum())


class Drape:
    """The garment while it settles. ``step()`` until ``done``; ``pos`` holds the particles."""

    def __init__(self, sewn: Sewn, rib_welt: bool = True):
        self.sewn, self.body = sewn, Body(sewn)
        self.pos = self._place()
        self.speed = np.zeros_like(self.pos)
        self.steps = 0
        self._constraints(rib_welt)
        self._touching()

    @property
    def done(self) -> bool:
        return self.steps >= STEPS

    # ---- start: already roughly in shape --------------------------------------------------
    def _place(self) -> np.ndarray:
        s, b = self.sewn, self.body
        total, weight = np.zeros((s.count, 3)), np.zeros(s.count)

        def add(ids, p):
            ok = ids >= 0                                   # not inside the neck opening
            for k in range(3):
                total[:, k] += np.bincount(ids[ok], p[..., k][ok], s.count)
            weight[:] += np.bincount(ids[ok], minlength=s.count)

        back = s.grids["back"]
        flat = 4 * b.a * (1 - FLAT) / 4                     # half of the straight part of the chest
        quarter = flat + np.pi * b.b / 2

        def around(x, wide, y, sign):
            """Position on the chest for a distance from the middle of the front or back."""
            u = np.abs(x) / wide * quarter
            turn = np.clip((u - flat) / b.b, 0, np.pi / 2)
            out = np.where(u < flat, u, flat + b.b * np.sin(turn))
            z = b.b * np.cos(turn)
            return np.stack([np.sign(x) * out * 1.05, y, sign * z * 1.05], axis=-1)

        top = back.y[-1].max()
        for name, sign in (("back", -1), ("front", 1), ("left_front", 1), ("right_front", 1), ("band", 1)):
            g = s.grids.get(name)
            if g is None:
                continue
            x = g.x
            if name == "band":
                x = g.x - s.band_cm / 2
            elif name.endswith("_front"):
                x = g.x + np.sign(g.x.sum()) * s.band_cm / 2
            wide = back.x[back.arm].max()
            p = around(x, wide, g.y, sign)
            up = np.clip((g.y - b.arm_y) / (top - b.arm_y), 0, 1)
            # Towards the shoulder the front and back come together, except around the neck.
            ring = np.sqrt(np.maximum((1.1 * b.neck_r) ** 2 - x ** 2, 1.0))
            p[..., 2] = np.where(up > 0, sign * (b.b * 1.05 * (1 - up ** 2) + ring * up) * (p[..., 2] * sign / (b.b * 1.05)) ** (1 - up), p[..., 2])
            p[..., 0] = np.where(up > 0, np.sign(x) * ((1 - up) * np.abs(p[..., 0]) + up * np.abs(x)), p[..., 0])
            add(g.ids, p * np.array([1 if name != "back" else -1, 1, 1]))
        body = total / np.maximum(weight, 1)[:, None]
        known = weight > 0

        for name, side in (("left_sleeve", 1), ("right_sleeve", -1)):
            g = s.grids[name]
            n = g.x.shape[1] - 1
            f = np.array([side, 1, 1])
            d = b.dir * f
            low = np.array([-np.sin(ARM_DOWN) * side, -np.cos(ARM_DOWN), 0.0])     # across the arm, to the body
            corner = body[g.ids[g.arm, 0]]
            around_arm = np.linspace(0, 2 * np.pi, n + 1)
            front_first = 1.0 if side > 0 else -1.0         # the left edge of the left sleeve is in front
            u = np.linspace(0, 1, n + 1)[:, None]

            def tube(j):
                r = (g.x[j, -1] - g.x[j, 0]) / (2 * np.pi)
                c = corner - low * r + d * (g.y[g.arm, 0] - g.y[j, 0])
                return c + r * (np.cos(around_arm)[:, None] * low
                                + front_first * np.sin(around_arm)[:, None] * np.array([0, 0, 1.0]))

            def cap(j):
                """An arc of the knitted width over the shoulder, between both edges."""
                a, z = body[g.ids[j, 0]], body[g.ids[j, -1]]
                chord, wide = np.linalg.norm(z - a), g.x[j, -1] - g.x[j, 0]
                bulge = 0.3 * np.sqrt(max(wide ** 2 - chord ** 2, 0.0))
                rise = (j - g.arm) / max(len(g.x) - 1 - g.arm, 1)
                out = np.array([np.cos(rise * 1.2) * side, np.sin(rise * 1.2), 0.0])
                return (1 - u) * a + u * z + np.sin(np.pi * u) * bulge * out

            # The top of the tube bends over into the first arc of the cap.
            bend = tube(g.arm) - cap(g.arm)
            for j in range(g.arm):
                add(g.ids[j], tube(j) - bend * max(0.0, 1 - (g.arm - j) / BENT) ** 1.5)
            for j in range(g.arm, len(g.x)):
                add(g.ids[j, 1:-1], cap(j)[1:-1])
        pos = total / np.maximum(weight, 1)[:, None]
        pos[known] = body[known]
        if "neckband" in s.grids:
            g = s.grids["neckband"]
            edge = pos[g.ids[0]]
            mid = edge[:-1].mean(axis=0)
            inward = mid - edge
            inward[:, 1] = 0
            inward /= np.maximum(np.linalg.norm(inward, axis=1), 1e-9)[:, None]
            for j in range(1, len(g.ids)):
                h = g.y[j, 0]
                pos[g.ids[j]] = edge + inward * 0.35 * h + np.array([0, 0.85 * h, 0])
        return pos

    # ---- the knitting -----------------------------------------------------------------------
    def _constraints(self, rib_welt: bool):
        """Pairs of particles with their knitted distance, stiffness, and stiffness when closer."""
        rows = []

        def pairs(g, a, b, factor, stiff, close):
            ok = np.ones(g.ids[a].shape, bool)
            i, j = g.ids[a], g.ids[b]
            d = np.hypot((g.x[a] - g.x[b]) * factor[a], g.y[a] - g.y[b])
            ok &= i != j
            # Where levels lie close together the fabric would fold too easily.
            stay = np.where(d[ok] < SPACING, max(close, 0.5), close) if stiff == 0 else np.full(ok.sum(), close)
            rows.append(np.stack([i[ok], j[ok], d[ok], np.full(ok.sum(), stiff), stay], axis=1))

        for g in self.sewn.grids.values():
            f = np.ones(g.x.shape)
            near = np.pad(g.solid, 1)
            touched = near[1:, 1:] | near[:-1, 1:] | near[1:, :-1] | near[:-1, :-1]
            hold = 0.8
            if g.name == "neckband":
                f *= np.linspace(1.06, 0.93, len(g.y))[:, None]
                hold = 0.15                                 # it may bunch up in the point of a V
            elif g.name != "band" and rib_welt:
                f = np.where(g.y < -1e-6, BAND_PULL + 0.06, 1.0)
            for a, b, stiff, close in (
                    (np.s_[:, 1:], np.s_[:, :-1], 1.0, hold), (np.s_[1:], np.s_[:-1], 1.0, 0.8),
                    (np.s_[1:, 1:], np.s_[:-1, :-1], 0.35, 0.25 * hold), (np.s_[1:, :-1], np.s_[:-1, 1:], 0.35, 0.25 * hold),
                    (np.s_[:, 2:], np.s_[:, :-2], 0.0, 0.10), (np.s_[2:], np.s_[:-2], 0.0, 0.16)):
                before = len(rows)
                pairs(g, a, b, f, stiff, close)
                keep = touched[a] & touched[b]              # not across the neck opening
                i, j = g.ids[a], g.ids[b]
                rows[before] = rows[before][keep[i != j]]
            # Points farther apart are never farther than the knitting between them. This passes a
            # pull on much faster than from stitch to stitch.
            for k in (4, 10):
                if g.name == "neckband":
                    for ids, x, w in zip(g.ids[:, :-1], g.x, f[:, 0]):
                        n = len(ids)
                        if n > 3 * k:
                            far = np.concatenate((x[:-1], x[:-1] + x[-1]))[np.arange(n) + k] - x[:-1]
                            rows.append(np.stack([ids, np.roll(ids, -k), far * w, np.full(n, 0.6), np.zeros(n)], axis=1))
                elif len(g.ids) > k:
                    way = np.concatenate((np.zeros((1, g.x.shape[1])), np.cumsum(np.hypot(np.diff(g.x, axis=0), np.diff(g.y, axis=0)), axis=0)))
                    i, j = g.ids[k:], g.ids[:-k]
                    ok = (i >= 0) & (j >= 0) & (i != j)
                    rows.append(np.stack([i[ok], j[ok], (way[k:] - way[:-k])[ok], np.full(ok.sum(), 0.5), np.zeros(ok.sum())], axis=1))
        c = np.concatenate(rows)
        # Seam edges occur in both panels: once is enough.
        key = np.minimum(c[:, 0], c[:, 1]) * self.sewn.count + np.maximum(c[:, 0], c[:, 1])
        _, first = np.unique(key, return_index=True)
        c = c[np.sort(first)]
        c = c[(c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 2] > 1e-6)]
        self.i, self.j = c[:, 0].astype(np.int64), c[:, 1].astype(np.int64)
        self.rest, self.stiff, self.close = c[:, 2], c[:, 3], c[:, 4]
        self.both = np.concatenate((self.i, self.j))
        self.bend = (self.stiff == 0) & (self.close > 0)
        n = np.bincount(self.both, np.tile(np.maximum(self.stiff, self.close), 2), self.sewn.count)
        self.share = 1.5 / np.maximum(n, 1.0)

    def _touching(self):
        """Which part of the body every particle can touch; keeps the torso out of the sleeves."""
        allowed = np.ones((self.sewn.count, len(self.body.cones) + 1), bool)
        for name, g in self.sewn.grids.items():
            if name.endswith("sleeve"):
                own = 1 if name.startswith("left") else 4
                low = np.unique(g.ids[:g.arm])
                allowed[low] = False
                allowed[low, own:own + 3] = True
            elif name in ("front", "back", "left_front", "right_front", "band"):
                low = np.unique(g.ids[:max(g.arm - 1, 0)] if name != "band" else g.ids)
                low = low[low >= 0]
                allowed[low, 1:] = False
        self.allowed = allowed

    def step(self, n: int = 1):
        for _ in range(n):
            if self.done:
                return
            old = self.pos
            settle = max(0.0, self.steps / STEPS - 0.6) / 0.4       # comes to rest at the end
            p = old + self.speed * (0.93 - 0.4 * settle)
            p[:, 1] -= FALL
            touched = np.zeros(len(p), bool)
            # Stiff cloth at first, so that it does not crumple before it has found its place.
            close = np.where(self.bend, max(1 - self.steps / STIFF, 0) * 0.8, 0)
            close = np.maximum(close, self.close)
            for k in range(INNER):
                d = p[self.i] - p[self.j]
                length = np.maximum(np.sqrt(np.einsum("nc,nc->n", d, d)), 1e-9)
                off = length - self.rest
                pull = 0.5 * off * np.where(off > 0, self.stiff, close) / length
                d *= pull[:, None]
                for c in range(3):
                    p[:, c] += self.share * np.bincount(self.both, np.concatenate((-d[:, c], d[:, c])), len(p))
                p[self.sewn.shoulders, 2] *= 0.8            # the wearer keeps the shoulder line on top
                if k % 3 == 2:
                    dist, away = self.body.push(p, self.allowed)
                    inside = dist < NEAR
                    p[inside] += (NEAR - dist[inside])[:, None] * away[inside]
                    touched |= inside
            self.speed = p - old
            self.speed[touched] *= 0.7                      # friction on the skin
            self.pos = p
            self.steps += 1

    def normals(self) -> np.ndarray:
        """Direction out of the fabric at every particle."""
        f = self.sewn.faces
        a = np.cross(self.pos[f[:, 2]] - self.pos[f[:, 0]], self.pos[f[:, 3]] - self.pos[f[:, 1]])
        out = np.stack([np.bincount(f.ravel(), np.repeat(a[:, k], 4), self.sewn.count) for k in range(3)], axis=1)
        return out / np.maximum(np.linalg.norm(out, axis=1), 1e-9)[:, None]
