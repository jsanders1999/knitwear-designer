"""Shape engine: booklet instructions + size + gauge -> stitch outlines for every panel."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..templates.loader import Template, pick
from .gauge import Gauge
from .neckline import ROUNDED_CURVE, booklet_opening, curve_opening
from .shape import PanelShape

KEEP_STITCHES = "keep_stitches"
KEEP_SIZE = "keep_size"
NECKLINES = {"rounded": "Rounded (own design)", "round": "Round (booklet)", "v": "V neck (booklet)"}
TITLES = {"back": "Back", "front": "Front", "left_front": "Left front", "right_front": "Right front",
          "left_sleeve": "Left sleeve", "right_sleeve": "Right sleeve"}


@dataclass
class GarmentSpec:
    """Everything that decides the shape of the garment, except the gauge."""
    template_id: str = "singer_4ply_raglan"
    garment: str = "jumper"           # jumper | cardigan
    size: str = "I"
    neckline: str = "rounded"         # rounded | round | v
    polo: bool = False                # deeper neckband, same front as a round neck
    sleeve: str = "long"              # long | short
    welt: str = "rib"                 # rib | hem
    scaling: str = KEEP_STITCHES      # keep_stitches | keep_size
    body_adjust_cm: float = 0.0       # lengthen (+) or shorten (-) at "adjust length"
    sleeve_adjust_cm: float = 0.0
    neck_depth_adjust_cm: float = 0.0  # + is deeper
    neck_width_adjust_cm: float = 0.0  # + is wider
    neck_curve: list[list[float]] | None = field(default=None)  # edited "rounded" curve


@dataclass
class _Edge:
    """Stitches removed from one side edge, per row, relative to the widest cast-on frame."""
    width: np.ndarray     # stitches in each row (both sides together, or a half front)
    welt: int
    armhole: int          # first armhole row
    shoulder: int         # first shoulder cast-off row (== top when there is none)


def _outline(piece: dict, i: int, welt_kind: str, extra_rows: int) -> _Edge:
    """Stitches in each row, before any neck opening."""
    sides = 1 if piece.get("half") else 2
    welt = pick(piece["welt"][welt_kind], i)
    st = pick(piece["cast_on"], i)
    rows = [st] * welt
    body: list[int] = []
    inc = piece.get("increase")
    if inc:
        body += [st] * pick(inc["first"], i)
        for _ in range(pick(inc["times"], i)):
            st += sides
            body += [st] * pick(inc["every"], i)
    n_body = pick(piece["body_rows"], i)
    body = body[:n_body] + [st] * (n_body - len(body))
    if extra_rows >= 0:
        body += [body[-1]] * extra_rows
    else:
        # Shorten in the straight part just below the armhole, then keep the increases by
        # resampling the rows that are left.
        keep = max(2, len(body) + extra_rows)
        idx = np.minimum(((np.arange(keep) + 0.5) * len(body) / keep).astype(int), len(body) - 1)
        body = [body[k] for k in idx]
        body[-1] = st
        # Never more than one increase per side in a row; a very short sleeve casts on wider.
        for k in range(len(body) - 2, -1, -1):
            body[k] = max(body[k], body[k + 1] - sides)
        rows = [max(rows[0], body[0])] * welt
    rows += body
    armhole = len(rows)
    shoulder = None
    arm: list[int] = []
    for op in piece["armhole"]:
        kind = op["op"]
        if kind == "cast_off":
            st -= sides * pick(op["stitches"], i)
        elif kind == "decrease":
            for _ in range(pick(op["times"], i)):
                arm += [st] * op["every"]
                st -= sides
        elif kind == "straight_to":
            arm += [st] * (pick(op["row"], i) - len(arm))
        elif kind == "shoulder":
            if shoulder is None:
                shoulder = armhole + len(arm)
            for _ in range(pick(op["times"], i)):
                st -= sides * pick(op["stitches"], i)
                arm += [st] * 2
    if "total_rows" in piece:
        total = pick(piece["total_rows"], i)
        if len(arm) >= total:      # no rows left over: let the last decrease happen a row early
            arm = arm[:total - 1]
        arm += [st] * (total - len(arm))
    elif not any(op["op"] == "shoulder" for op in piece["armhole"]):
        arm += [st] * 2
    rows += arm
    return _Edge(np.array(rows), welt, armhole, shoulder if shoulder is not None else len(rows))


def _even(x: float) -> int:
    return int(2 * round(x / 2))


def _like(value: np.ndarray, parity: np.ndarray) -> np.ndarray:
    """Round to the nearest integer with the same parity as ``parity`` (keeps panels symmetric)."""
    p = parity % 2
    return (2 * np.floor((value - p) / 2 + 0.5) + p).astype(int)


def _row_map(bounds: list[int], ry: float) -> tuple[np.ndarray, list[int]]:
    """Source row for every scaled row, scaling each section separately so panels still match."""
    src, new_bounds = [], [0]
    for k, (a, b) in enumerate(zip(bounds, bounds[1:])):
        n = b - a
        m = max(2, _even(n * ry)) if n else 0
        at = np.arange(m) + 0.5
        if k == 3:      # shoulder: cast off on every 2nd row only, when the carriage is there
            at = np.arange(m) // 2 * 2 + 1.0
        src.append(a + np.minimum((at * n / max(m, 1)).astype(int), n - 1) if m else np.zeros(0, int))
        new_bounds.append(new_bounds[-1] + m)
    return np.concatenate(src).astype(int), new_bounds


def build_panels(spec: GarmentSpec, template: Template, gauge: Gauge) -> dict[str, PanelShape]:
    """Panels keyed by name. ``gauge`` is the knitter's own gauge (or the booklet's)."""
    i = template.size_index(spec.size)
    keep_size = spec.scaling == KEEP_SIZE
    rx = gauge.stitches / template.gauge.stitches if keep_size else 1.0
    ry = gauge.rows / template.gauge.rows if keep_size else 1.0
    book = template.gauge if keep_size else gauge   # rows per cm before scaling
    g = spec.garment

    def rows_for(cm: float) -> int:
        return _even(cm / book.row_h)

    def finish(name: str, e: _Edge, gap: np.ndarray | None, half: str | None) -> PanelShape:
        bounds = [0, e.welt, e.armhole, e.shoulder, len(e.width)]
        gap = np.zeros(len(e.width), int) if gap is None else gap
        width = e.width
        # The neck must be scaled together with the outline so both keep their row positions.
        if keep_size:
            src, bounds = _row_map(bounds, ry)
            parity = np.ones_like(src) if half is None else np.zeros_like(src)
            sw, sg = width[src], gap[src]
            if half is None:
                width = np.maximum(_like(sw * rx, sw), 0)
                gap = np.where(sg > 0, np.maximum(_like(sg * rx, sw), parity), 0)
            else:
                width = np.maximum(np.round(sw * rx).astype(int), 0)
                gap = np.where(sg > 0, np.maximum(np.round(sg * rx).astype(int), 1), 0)
        frame = int(width.max())
        h = len(width)
        mask = np.zeros((h, frame), bool)
        min_side = 2 if template.construction == "raglan" else 1
        top = h
        neck_row = None
        for r in range(h):
            w, k = int(width[r]), int(gap[r])
            if k and neck_row is None:
                neck_row = r
            if half is None:
                a = (frame - w) // 2
                b = a + w
                if k:
                    side = (w - k) // 2
                    if side < min_side:
                        top = r
                        break
                    mask[r, a:a + side] = True
                    mask[r, b - side:b] = True
                elif w > 0:
                    mask[r, a:b] = True
            else:
                # Built as a left front: centre edge on the left, armhole on the right.
                if w - k < min_side:
                    top = r
                    break
                mask[r, k:w] = True
        mask = mask[:top]
        x0 = frame / 2.0 if half is None else 0.0
        if half == "right":
            mask = mask[:, ::-1].copy()
            x0 = float(frame)
        markers = {"welt": bounds[1], "armhole": bounds[2], "shoulder": min(bounds[3], top), "top": top}
        if neck_row is not None:
            markers["neck"] = neck_row
        return PanelShape(name, TITLES[name], mask, x0, bounds[1], gauge, markers)

    body_extra = rows_for(spec.body_adjust_cm)
    out: dict[str, PanelShape] = {}
    back = _outline(template.pieces[f"{g}_back"], i, spec.welt, body_extra)
    out["back"] = finish("back", back, None, None)

    half = g == "cardigan"
    e = _outline(template.pieces["cardigan_front"], i, spec.welt, body_extra) if half else back
    gap = _neck_gap(spec, template, i, e, half, book)
    if half:
        out["right_front"] = finish("right_front", e, gap, "right")
        out["left_front"] = finish("left_front", e, gap, "left")
    else:
        out["front"] = finish("front", e, gap, None)

    sl = _outline(template.pieces[f"{g}_{spec.sleeve}_sleeve"], i, spec.welt,
                  rows_for(spec.sleeve_adjust_cm))
    out["left_sleeve"] = finish("left_sleeve", sl, None, None)
    out["right_sleeve"] = finish("right_sleeve", sl, None, None)
    if spec.neck_width_adjust_cm or spec.neck_depth_adjust_cm or spec.neck_curve:
        _check_seams(out, template.construction)
    return out


def _check_seams(panels: dict[str, PanelShape], construction: str) -> None:
    """Warn when a changed neck makes the front unequal to the pieces it is sewn to."""
    back = panels["back"]
    for name in ("front", "left_front", "right_front"):
        p = panels.get(name)
        if p is None:
            continue
        if construction == "raglan":
            short = back.rows - p.rows
            a, b = p.row_runs(p.rows - 1)[0]
            if short > 4:
                p.warnings.append(f"The wider neck makes the raglan edge {short} rows shorter than on the back "
                                  f"and sleeves ({short * p.gauge.row_h:.1f} cm). Ease it in, or cast off the "
                                  f"top of the sleeve in slanted steps.")
            elif b - a > 4:
                p.warnings.append(f"The narrower neck leaves {b - a} stitches at the top of each side, next to the "
                                  f"sleeve. They become part of the neck edge.")
        else:
            last = back.markers["shoulder"] - 1
            a, b = p.row_runs(min(last, p.rows - 1))[0]
            shoulder = (int(back.mask[last].sum()) - int(back.mask[-1].sum())) // 2
            if abs(b - a - shoulder) > 1:
                p.warnings.append(f"With this neck the front shoulder has {b - a} stitches and the back shoulder "
                                  f"{shoulder}. Cast off as many stitches at the back shoulder as at the front; "
                                  f"the rest belongs to the back neck.")


def _neck_gap(spec: GarmentSpec, t: Template, i: int, e: _Edge, half: bool, book: Gauge) -> np.ndarray:
    """Stitches open at the neck for every row of the front."""
    style = "v" if spec.neckline == "v" else "round"
    k = t.necks[f"{spec.garment}_{style}"]
    sides = 1 if half else 2
    arm_rows = len(e.width) - e.armhole
    start, centre = pick(k["start_row"], i), pick(k["centre"], i)
    every, times = k["every"], pick(k["times"], i)
    final = centre + sides * times
    lower = _even(spec.neck_depth_adjust_cm / book.row_h)
    wider = int(round(spec.neck_width_adjust_cm / book.stitch_w / 2)) * sides
    # A neck keeps at least a few open stitches and rows, however small it is made.
    wider = max(wider, -(centre - 1) // sides * sides if style == "round" and spec.neckline != "rounded"
                else -(final - 3) // sides * sides)
    start = min(start, arm_rows - 4 + min(lower, 0))
    gap = np.zeros(len(e.width), int)
    if spec.neckline == "rounded":
        # The drawn curve opens two rows before the booklet's neck and ends with the front.
        first = e.armhole + start - 2 - lower
        top = _front_top(e, final, sides, t.construction)
        first = min(max(first, e.welt), top - 1)
        raw = curve_opening(spec.neck_curve or ROUNDED_CURVE, top - first, final + wider)
        if half:
            vals = np.maximum(np.round(raw), 1).astype(int)
        else:
            vals = np.maximum(_like(raw, e.width[first:top]), 1 if e.width[first] % 2 else 2)
        gap[first:top] = vals
        gap[top:] = vals[-1]
    else:
        start = min(max(start - lower, e.welt - e.armhole), arm_rows - 4)
        rows = booklet_opening(0, centre + (wider if style == "round" else 0), every,
                               times + (wider // sides if style == "v" else 0), sides,
                               arm_rows - start)
        gap[e.armhole + start:] = rows
        if style == "v" and lower:      # spread the V over its new depth
            d = arm_rows - start
            span = every * times + lower
            steps = times + wider // sides
            if span > 0 and steps > 0:
                k_ = np.minimum((np.arange(d) * steps / span).astype(int), steps)
                gap[e.armhole + start:] = centre + sides * k_
    return gap


def _front_top(e: _Edge, final: int, sides: int, construction: str) -> int:
    """First row in which the front has run out of stitches."""
    if construction != "raglan":
        # Set-in fronts end where the last shoulder stitches are cast off.
        ok = e.width - final >= sides
    else:
        ok = e.width - final >= 2 * sides
    bad = np.flatnonzero(~ok[e.armhole:])
    return e.armhole + int(bad[0]) if len(bad) else len(e.width)
