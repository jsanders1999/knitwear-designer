"""Stitches per colour and the yarn they need, from weighed test swatches."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..design.model import NONE, Design, FairIsleLayer, Yarn
from ..garment.engine import KEEP_SIZE, build_panels
from ..garment.seams import BAND_PULL
from ..garment.shape import PanelShape
from ..templates.loader import pick


@dataclass
class Usage:
    colour_id: int
    stitches: int               # everything, including the two counts below
    grams: float | None         # with waste; None if the yarn has no suitable weighed swatch
    rib_stitches: int           # welts and neckbands
    fairisle_stitches: int      # rows inside a visible fair isle layer, above the welt


def estimate(design: Design, shapes: dict[str, PanelShape],
             rasters: dict[str, np.ndarray]) -> list[Usage]:
    """Usage of every colour that occurs, in palette order."""
    # colour id -> stitches in [plain, welt, neckband, fair isle]
    counts: dict[int, list[int]] = {}

    def add(colours: np.ndarray, kind: int) -> None:
        ids, n = np.unique(colours[colours != NONE], return_counts=True)
        for c, k in zip(ids.tolist(), n.tolist()):
            counts.setdefault(c, [0, 0, 0, 0])[kind] += k

    for name, colours in rasters.items():
        shape = shapes[name]
        fair = _fairisle_rows(design, name, shape)
        plain = ~fair
        plain[:shape.welt_rows] = False
        add(colours[:shape.welt_rows], 1)
        add(colours[fair], 3)
        add(colours[plain], 0)
    band = neckband_stitches(design)
    if band:
        counts.setdefault(design.neckband_colour, [0, 0, 0, 0])[2] += band

    order = {c.id: i for i, c in enumerate(design.colours)}
    out = []
    for cid in sorted(counts, key=lambda c: (order.get(c, len(order)), c)):
        plain_n, welt, band_n, fair_n = counts[cid]
        colour = design.colour(cid)
        yarn = design.yarn(colour.yarn_id) if colour else None
        # A hem welt is knitted in stocking stitch; only a rib welt weighs like the rib swatch.
        welt_is_rib = design.garment.welt == "rib"
        rib = band_n + (welt if welt_is_rib else 0)
        out.append(Usage(cid, sum(counts[cid]),
                         _grams(yarn, sum(counts[cid]) - rib - fair_n, rib, fair_n,
                                design.waste_percent),
                         welt + band_n, fair_n))
    return out


def _fairisle_rows(design: Design, name: str, shape: PanelShape) -> np.ndarray:
    """True for rows above the welt that lie inside a visible fair isle layer."""
    rows = np.zeros(shape.rows, bool)
    panel = design.panels.get(name)
    for l in panel.layers if panel else ():
        if isinstance(l, FairIsleLayer) and l.visible:
            covered = l.panel_rows(shape)
            rows[covered.start:covered.stop] = True
    rows[:shape.welt_rows] = False
    return rows


def _grams(yarn: Yarn | None, plain: int, rib: int, fair: int, waste: float) -> float | None:
    if yarn is None:
        return None
    base = yarn.swatch.stitches_per_gram if yarn.swatch else None
    grams = 0.0
    for n, swatch in ((plain, yarn.swatch), (rib, yarn.rib_swatch), (fair, yarn.fairisle_swatch)):
        if n:
            rate = (swatch.stitches_per_gram if swatch else None) or base
            if rate is None:
                return None
            grams += n / rate
    return grams * (1 + waste / 100)


def neckbands(design: Design) -> list[tuple[int, int]]:
    """(stitches, rows) of every neckband and front band; empty if the booklet does not give them.

    Front bands are knitted lengthwise, so their rows run along the edge. The booklet's numbers are
    adapted to a changed gauge, body length and neck opening.
    """
    g = design.garment
    t = design.template()
    style = "v" if g.neckline == "v" else "round"
    key = f"{g.garment}_{style}"
    if g.polo and g.garment == "jumper" and style == "round" and "jumper_polo" in t.neckbands:
        key = "jumper_polo"
    rx = ry = 1.0
    if g.scaling == KEEP_SIZE:
        own = design.gauge()
        rx, ry = own.stitches / t.gauge.stitches, own.rows / t.gauge.rows
    i = t.size_index(g.size)
    front, neck = _band_factors(design)
    out = []
    for n, b in enumerate(t.neckbands.get(key, ())):
        st, rows = pick(b["stitches"], i), pick(b["rows"], i)
        if not st or not rows:
            continue
        st, rows = st * rx, rows * ry
        if key == "cardigan_v" or key == "cardigan_round" and n < 2:
            rows *= front
        else:
            st *= neck
        out.append((round(st), round(rows)))
    return out


def band_sizes(design: Design) -> tuple[float, float]:
    """Visible width in cm of the closed button band (0 for a jumper) and of the neckband."""
    bands, g = neckbands(design), design.gauge()
    v = design.garment.neckline == "v"
    if design.garment.garment == "cardigan":
        front = bands[0][0] * g.stitch_w * BAND_PULL if bands else 4.0
        return front, front if v or len(bands) < 3 else bands[2][1] * g.row_h
    neck = bands[0][1] * g.row_h if bands else 3.0
    return 0.0, neck if v else neck / 2        # a round neckband and a polo collar are folded over


def neckband_stitches(design: Design) -> int:
    """Stitches in all neckbands and front bands."""
    return sum(st * rows for st, rows in neckbands(design))


def _band_factors(design: Design) -> tuple[float, float]:
    """How much longer the front edges and the neck are than without the knitter's adjustments."""
    g = design.garment
    plain = replace(g, body_adjust_cm=0.0, neck_depth_adjust_cm=0.0, neck_width_adjust_cm=0.0)
    if plain == g:
        return 1.0, 1.0
    now, book = (_edges(build_panels(x, design.template(), design.gauge())) for x in (g, plain))
    if g.garment == "cardigan" and g.neckline == "v":       # one band along both
        return sum(now) / sum(book), 1.0
    return now[0] / book[0] if book[0] else 1.0, now[1] / book[1]


def _edges(shapes: dict[str, PanelShape]) -> tuple[float, float]:
    """Length in cm of both straight front edges and of the neck edge, front and back."""
    half = "left_front" in shapes
    s = shapes["left_front" if half else "front"]
    first = s.markers.get("neck", s.rows)
    # Right-hand neck edge, seen on the chart: first stitch of the last run of every row.
    edge = np.array([s.row_runs(r)[-1][0] for r in range(first, s.rows)], float)
    g = s.gauge
    side = float(np.hypot(np.diff(edge) * g.stitch_w, g.row_h).sum())
    if len(edge):
        side += (edge[0] - s.x0) * g.stitch_w
    back = float(shapes["back"].mask[-1].sum()) * g.stitch_w
    return (2 * first * g.row_h if half else 0.0), 2 * side + back
