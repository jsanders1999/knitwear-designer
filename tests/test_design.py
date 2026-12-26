import io
import time
from collections import deque

import numpy as np
import pytest
from PIL import Image

from knitwear.design import images
from knitwear.design.fairisle import (allowed_widths, background, fill_motif, layer_problems, punchcard,
                                      resize_motif, seam_problems)
from knitwear.design.images import image_size, load_image, quantise, suggest_colours
from knitwear.design.model import (NONE, Colour, Design, FairIsleLayer, ImageLayer, Machine,
                                   PanelDesign, Shape, StitchLayer, VectorLayer)
from knitwear.design.raster import (flood_region, hit_test, layer_cells, rasterise,
                                    rasterise_shape)
from knitwear.design.transform import mirror_layers, scale_artwork, translate_shape
from knitwear.garment.engine import GarmentSpec
from knitwear.garment.gauge import Gauge
from knitwear.garment.shape import PanelShape

GAUGE = Gauge(31, 44)
KINDS = ("line", "freehand", "polygon", "rect", "ellipse")


def panel(rows=60, cols=41, welt=5, gauge=GAUGE, x0=None, **markers):
    return PanelShape("p", "P", np.ones((rows, cols), bool), cols / 2 if x0 is None else x0, welt,
                      gauge, {"welt": welt, "armhole": rows, "top": rows, **markers})


def cm(shape, i, j):
    """Centre of the stitch with index (i, j)."""
    x, y = shape.cell_to_cm(j + shape.welt_rows, i + shape.origin_col)
    return float(x), float(y)


def pieces(mask, diagonal=True):
    """Number of connected groups of cells."""
    todo = set(zip(*(k.tolist() for k in np.nonzero(mask))))
    steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)
             if (a or b) and (diagonal or not (a and b))]
    n = 0
    while todo:
        n += 1
        queue = deque([todo.pop()])
        while queue:
            r, c = queue.popleft()
            for a, b in steps:
                if (r + a, c + b) in todo:
                    todo.remove((r + a, c + b))
                    queue.append((r + a, c + b))
    return n


def random_shape(rng, p, kind=None, inside=False, snap=False):
    kind = kind or KINDS[rng.integers(len(KINDS))]
    n = {"rect": 2, "ellipse": 2, "polygon": rng.integers(3, 9), "line": rng.integers(2, 5),
         "freehand": rng.integers(2, 40)}[kind]
    reach = 0.5 if inside else 0.8
    x = rng.uniform(-reach, reach, n) * p.width_cm
    y = rng.uniform(0 if inside else -0.3, 1 if inside else 1.3, n) * (p.rows - p.welt_rows) \
        * p.gauge.row_h
    if snap:        # exactly on cell centres and cell edges, where ties occur
        x = np.round(x / p.gauge.stitch_w * 2) / 2 * p.gauge.stitch_w
        y = np.round(y / p.gauge.row_h * 2) / 2 * p.gauge.row_h
    return Shape(kind, list(zip(x.tolist(), y.tolist())), stroke=1, fill=2,
                 thickness_cm=float(rng.choice([0, 0, rng.uniform(0, 3)])))


def outline(s):
    """Reference path of a shape as a list of points."""
    pts = np.array(s.points)
    if s.kind in ("line", "freehand"):
        return pts
    if s.kind == "polygon":
        return np.vstack((pts, pts[:1]))
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    if s.kind == "rect":
        return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
    t = np.linspace(0, 2 * np.pi, 401)
    return np.column_stack(((x0 + x1) / 2 + (x1 - x0) / 2 * np.cos(t),
                            (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(t)))


def distances(s, p):
    """Distance (cm) of every cell centre to the path of a shape."""
    x, y = p.cell_centres()
    c = np.stack(np.meshgrid(x, y), axis=-1)
    path = outline(s)
    best = np.full(c.shape[:2], np.inf)
    for a, b in zip(path[:-1], path[1:]):
        d = b - a
        t = np.clip(((c - a) @ d) / max(d @ d, 1e-30), 0, 1)
        best = np.minimum(best, np.hypot(*np.moveaxis(c - a - t[..., None] * d, -1, 0)))
    return best


# --- shapes ----------------------------------------------------------------------------------

@pytest.mark.parametrize("gauge", [Gauge(31, 44), Gauge(20, 40), Gauge(30, 20)])
def test_circle_is_round_in_cm_not_in_stitches(gauge):
    p = panel(121, 121, 0, gauge)
    r, cy = 1.5, 1.5 + 10 * gauge.row_h
    fill, _ = rasterise_shape(Shape("ellipse", [(-r, cy - r), (r, cy + r)]), p)
    height = np.flatnonzero(fill.any(axis=1)).size * gauge.row_h
    width = np.flatnonzero(fill.any(axis=0)).size * gauge.stitch_w
    assert height == pytest.approx(3, abs=gauge.row_h * 1.01)
    assert width == pytest.approx(3, abs=gauge.stitch_w * 1.01)
    assert fill.sum() * gauge.row_h * gauge.stitch_w == pytest.approx(np.pi * r * r, rel=0.1)
    x, y = p.cell_centres()
    assert np.array_equal(fill, np.hypot(x[None], y[:, None] - cy) <= r)


def test_thick_stroke_matches_exact_distance():
    rng = np.random.default_rng(1)
    p = panel()
    for _ in range(150):
        s = random_shape(rng, p)
        s.thickness_cm = float(rng.uniform(0.02, 3))
        _, stroke = rasterise_shape(s, p)
        d, r = distances(s, p), s.thickness_cm / 2
        slack = 0.01        # cm; the outline of an ellipse is approximated
        assert stroke[d < r - slack].all(), s
        # Beyond the thickness only the one-stitch line may be painted.
        cell = np.hypot(p.gauge.stitch_w, p.gauge.row_h) / 2
        assert not stroke[d > max(r, cell) + slack].any(), s


def test_fill_matches_even_odd_rule():
    rng = np.random.default_rng(2)
    p = panel()
    x, y = p.cell_centres()
    for _ in range(250):
        s = random_shape(rng, p, "polygon")
        want = np.zeros(p.mask.shape, bool)
        q = outline(s)
        for (ax, ay), (bx, by) in zip(q[:-1], q[1:]):
            for r, yy in enumerate(y):
                if (ay > yy) != (by > yy):
                    want[r] ^= x < ax + (yy - ay) * (bx - ax) / (by - ay)
        fill, _ = rasterise_shape(s, p)
        assert np.array_equal(fill, want), s


def test_star_polygon_has_a_hole():
    p = panel(80, 81, 0)
    t = np.pi / 2 + np.arange(5) * 4 * np.pi / 5
    s = Shape("polygon", list(zip((8 * np.cos(t)).tolist(), (9 + 8 * np.sin(t)).tolist())))
    fill, _ = rasterise_shape(s, p)
    row, col = (int(v) for v in np.floor(p.cm_to_grid(0, 9)))
    assert not fill[row, col]
    row, _ = (int(v) for v in np.floor(p.cm_to_grid(0, 15)))
    assert fill[row, col]


def test_thin_strokes_are_connected_at_every_angle():
    p = panel(101, 101, 0)
    cy = 50.5 * p.gauge.row_h
    for deg in np.linspace(0, 360, 241):
        a = np.radians(deg)
        s = Shape("line", [(0.03, cy), (6 * np.cos(a), cy + 6 * np.sin(a))])
        _, m = rasterise_shape(s, p)
        rows, cols = np.nonzero(m)
        assert pieces(m) == 1
        # One stitch per row or column along the longer direction: no more and no less.
        assert m.sum() == max(np.ptp(rows), np.ptp(cols)) + 1


@pytest.mark.parametrize("snap", [False, True])
def test_every_stroke_is_connected(snap):
    rng = np.random.default_rng(3)
    for cols, x0 in ((41, None), (40, None), (40, 0.0), (40, 40.0)):
        p = panel(80, cols, 5, x0=x0)
        for _ in range(250):
            s = random_shape(rng, p, inside=True, snap=snap)
            if x0 is not None:              # half panels lie on one side of the centre line
                s.points = [(x + (0.5 if x0 == 0 else -0.5) * p.width_cm, y) for x, y in s.points]
            # Stay a stitch away from the border, where a path may be cut into pieces.
            mid = (0.5 * cols - p.x0) * p.gauge.stitch_w
            s.points = [(mid + (x - mid) * 0.9, 0.2 + y * 0.95) for x, y in s.points] \
                if not snap else s.points
            _, m = rasterise_shape(s, p)
            assert m.any() and pieces(m) == 1, s


def test_tiny_and_flat_ellipses_are_connected():
    rng = np.random.default_rng(4)
    p = panel()
    for _ in range(500):
        w, h = rng.uniform(0, 1.5, 2) * rng.choice([0, 0.05, 1], 2)
        x, y = rng.uniform(-3, 3), rng.uniform(2, 8)
        _, m = rasterise_shape(Shape("ellipse", [(x, y), (x + w, y + h)]), p)
        assert m.any() and pieces(m) == 1


def test_thin_circle_encloses_its_inside():
    p = panel(80, 81, 0)
    for r in (0.8, 2.0, 5.0):
        s = Shape("ellipse", [(-r, 8 - r), (r, 8 + r)])
        _, m = rasterise_shape(s, p)
        d = distances(s, p)
        assert d[m].max() <= np.hypot(p.gauge.stitch_w, p.gauge.row_h) / 2 + 1e-6
        assert pieces(~m, diagonal=False) == 2       # inside and outside


def test_rect_on_the_grid_is_exact():
    p = panel()
    w, h = p.gauge.stitch_w, p.gauge.row_h
    s = Shape("rect", [(4.5 * w, 10 * h), (-3.5 * w, 4 * h)], thickness_cm=0)
    fill, _ = rasterise_shape(s, p)
    rows, cols = np.nonzero(fill)
    assert fill.sum() == 8 * 6
    assert (rows.min() - 5, rows.max() - 5) == (4, 9)
    assert (cols.min() - 20, cols.max() - 20) == (-3, 4)
    s = Shape("rect", [cm(p, -5, 3), cm(p, 6, 12)])
    _, m = rasterise_shape(s, p)
    assert m.sum() == 2 * (12 + 10) - 4              # a ring of single stitches
    s.thickness_cm = 2.2 * w                          # centred on the edge: one more each side
    _, m = rasterise_shape(s, p)
    assert m[5 + 7, 20 - 7:20 - 2].tolist() == [False, True, True, True, False]


@pytest.mark.parametrize("kind", KINDS)
def test_degenerate_shapes_do_not_crash(kind):
    p = panel()
    x, y = cm(p, 3, 7)
    for thickness in (0.0, 0.1, 2.0):
        for pts in ([], [(x, y)], [(x, y)] * 2, [(x, y)] * 5, [(x, y), (x, y + 2)],
                    [(x, y), (x + 2, y)], [(1e300, y), (x, -1e300)], [(np.nan, y), (x, np.inf)],
                    [(500, 500), (600, 600), (500, 600)]):
            fill, stroke = rasterise_shape(Shape(kind, pts, 1, 1, thickness), p)
            assert fill.shape == stroke.shape == p.mask.shape
            if pts and all(q == (x, y) for q in pts):
                assert stroke[5 + 7, 20 + 3]
                assert thickness or stroke.sum() == 1


@pytest.mark.parametrize("cols", [41, 40])
def test_mirrored_shapes_give_mirrored_stitches(cols):
    rng = np.random.default_rng(5)
    p = panel(60, cols)
    for n in range(600):
        # An even panel has no centre stitch, so points on its centre line have no exact mirror.
        s = random_shape(rng, p, snap=cols % 2 == 1 and n % 2 == 0)
        m = mirror_layers([VectorLayer(shapes=[s])])[0].shapes[0]
        for a, b in zip(rasterise_shape(s, p), rasterise_shape(m, p)):
            assert np.array_equal(a, b[:, ::-1]), s


def test_lines_on_the_edge_of_half_panels_are_visible():
    left, right = panel(x0=0.0), panel(x0=41.0)
    s = Shape("line", [(0, 1), (0, 5)])
    a, b = rasterise_shape(s, left)[1], rasterise_shape(s, right)[1]
    assert a[:, 0].any() and np.array_equal(a, b[:, ::-1])


def test_speed():
    p = panel(300, 181, 20)
    rng = np.random.default_rng(6)
    d = Design.new()
    shapes = [random_shape(rng, p) for _ in range(50)]
    for s in shapes:
        s.thickness_cm = min(s.thickness_cm, 1.0)
    pd = PanelDesign(layers=[VectorLayer(shapes=shapes)])
    times = []
    for _ in range(7):
        t = time.perf_counter()
        rasterise(pd, p, d)
        times.append(time.perf_counter() - t)
    assert min(times) < 0.06        # aim is 0.02; leaves room for a busy computer


# --- layers and panels -----------------------------------------------------------------------

def test_rasterise_order_welt_and_mask():
    d = Design.new()
    p = panel(20, 11, 4)
    p.mask[10:, :3] = False
    sq = Shape("rect", [(-100, -100), (100, 100)], NONE, 1)
    hidden = VectorLayer(visible=False, shapes=[Shape("rect", [(-9, -9), (9, 99)], NONE, 3)])
    top = StitchLayer()
    top.set(0, 0, 2)
    top.set(-5, 15, 2)          # not a stitch
    top.set(50, 50, 2)          # off the panel
    pd = PanelDesign(0, NONE, [VectorLayer(shapes=[sq]), top, hidden])
    out = rasterise(pd, p, d)
    assert out.dtype == np.int16 and out.shape == p.mask.shape
    assert np.array_equal(out == NONE, ~p.mask)
    assert out[4, 5] == 2 and (out == 2).sum() == 1 and out[0, 0] == 1
    pd.welt_colour = 3
    out = rasterise(pd, p, d)
    assert (out[:4] == 3).all() and not (out[4:] == 3).any()
    assert (layer_cells(hidden, p, d) == 3).any()
    assert layer_cells(top, p, d)[4 + 15, 0] == 2     # ignores the mask


def test_unpainted_parts_are_transparent():
    d, p = Design.new(), panel()
    s = Shape("rect", [(-2, 2), (2, 6)], stroke=1, fill=NONE)
    cells = layer_cells(VectorLayer(shapes=[s]), p, d)
    _, stroke = rasterise_shape(s, p)
    assert np.array_equal(cells == 1, stroke) and np.array_equal(cells == NONE, ~stroke)


def test_works_on_real_panels():
    rng = np.random.default_rng(7)
    for garment in ("jumper", "cardigan"):
        d = Design(garment=GarmentSpec(garment=garment), colours=Design.new().colours)
        d.images["k"] = png(rng.integers(0, 256, (20, 30, 3), np.uint8))
        for name, p in d.shapes().items():
            d.panels[name].layers = [
                FairIsleLayer(motif=rng.integers(0, 2, (6, 8)).astype(np.int16), start_row=30),
                ImageLayer(image_key="k", x=-3, y=5, colours=[0, 1, 2]),
                VectorLayer(shapes=[random_shape(rng, p) for _ in range(5)])]
            out = rasterise(d.panels[name], p, d)
            assert np.array_equal(out == NONE, ~p.mask)
            assert set(np.unique(out).tolist()) <= {NONE, 0, 1, 2, 3}


def test_fair_isle_layer_follows_its_definition():
    rng = np.random.default_rng(8)
    d = Design.new()
    for _ in range(40):
        p = panel(50, int(rng.integers(20, 40)), 6)
        l = FairIsleLayer(motif=rng.integers(0, 4, rng.integers(1, 9, 2)).astype(np.int16),
                          start_row=int(rng.integers(-3, 40)), height=int(rng.integers(0, 30)),
                          offset=int(rng.integers(-30, 30)))
        cells = layer_cells(l, p, d)
        h, w = l.motif.shape
        for r in range(p.rows):
            k = r - p.welt_rows - l.start_row
            for c in range(p.cols):
                s = c - p.origin_col
                covered = 0 <= k < l.height or k >= 0 and not l.height     # 0: up to the top
                want = l.motif[k % h, (s - l.offset) % w] if covered else NONE
                assert cells[r, c] == want


def test_hit_test():
    p = panel()
    x, y = cm(p, 0, 20)
    filled = Shape("rect", [(x - 3, y - 3), (x + 3, y + 3)], NONE, 1)
    ring = Shape("ellipse", [(x - 2, y - 2), (x + 2, y + 2)], 2, NONE)
    line = Shape("line", [(x - 6, y), (x - 4, y)], 1, thickness_cm=1.0)
    l = VectorLayer(shapes=[filled, ring, line, Shape("line", [])])
    assert hit_test(l, p, x, y, 0.1) == 0               # through the open ring
    assert hit_test(l, p, x + 2.05, y, 0.1) == 1
    assert hit_test(l, p, x - 5, y + 0.55, 0.1) == 2
    assert hit_test(l, p, x - 5, y + 0.75, 0.1) is None
    assert hit_test(l, p, x + 3.05, y, 0.1) == 0
    assert hit_test(l, p, 1000, 1000, 0.1) is None
    assert hit_test(VectorLayer(), p, 0, 0, 1) is None


def test_flood_region_matches_plain_search():
    rng = np.random.default_rng(9)
    for _ in range(60):
        a = rng.choice([NONE, 0, 1], size=rng.integers(1, 25, 2), p=[0.1, 0.6, 0.3]).astype(np.int16)
        r, c = (int(rng.integers(n)) for n in a.shape)
        want = np.zeros(a.shape, bool)
        if a[r, c] != NONE:
            want[r, c] = True
            while True:
                g = want.copy()
                g[1:] |= want[:-1]
                g[:-1] |= want[1:]
                g[:, 1:] |= want[:, :-1]
                g[:, :-1] |= want[:, 1:]
                g &= a == a[r, c]
                if np.array_equal(g, want):
                    break
                want = g
        assert np.array_equal(flood_region(a, r, c), want)
    assert not flood_region(a, -1, 0).any() and not flood_region(a, 0, 999).any()


# --- transform -------------------------------------------------------------------------------

def test_translate_shape_is_a_copy():
    s = Shape("line", [(0.0, 1.0), (2.0, 3.0)], 1, NONE, 0.5)
    t = translate_shape(s, 1, -1)
    assert t.points == [(1, 0), (3, 2)] and s.points[0] == (0, 1)
    assert (t.kind, t.stroke, t.fill, t.thickness_cm) == ("line", 1, NONE, 0.5)


def test_mirror_is_exact_for_every_layer_type():
    rng = np.random.default_rng(10)
    d = Design.new()
    d.images["k"] = png(rng.integers(0, 256, (17, 23, 4), np.uint8))
    for n in range(150):
        p = panel(50, int(rng.integers(8, 30)) * 2 + 1)
        stitches = StitchLayer(cells=rng.integers(-1, 4, rng.integers(0, 12, 2)).astype(np.int16),
                               col0=int(rng.integers(-15, 15)), row0=int(rng.integers(-5, 40)))
        x, y, w, h = rng.uniform(-8, 4), rng.uniform(-1, 8), rng.uniform(0.1, 9), rng.uniform(0.1, 9)
        if n % 2:               # on half stitches, where rounding could go either way
            x, w = (np.round(v / p.gauge.stitch_w * 2) / 2 * p.gauge.stitch_w for v in (x, w))
        layers = [
            FairIsleLayer(motif=rng.integers(0, 4, (5, int(rng.choice([2, 3, 4, 6, 8, 12, 24]))))
                          .astype(np.int16), offset=int(rng.integers(-30, 30)), start_row=3),
            stitches,
            ImageLayer(image_key="k", x=x, y=y, w=w, h=h, colours=[0, 1, 2, 3], dither=n % 3 == 0,
                       flip=n % 5 == 0),
            VectorLayer(shapes=[random_shape(rng, p, "polygon")])]
        for l, m in zip(layers, mirror_layers(layers)):
            a, b = layer_cells(l, p, d), layer_cells(m, p, d)
            if isinstance(l, ImageLayer) and abs(x + w / 2) < 1e-9:
                continue        # centred with an even width: there is no exact mirror image
            assert np.array_equal(a, b[:, ::-1]), l
        # Twice mirrored is the original.
        twice = mirror_layers(mirror_layers(layers))
        assert all(np.array_equal(layer_cells(l, p, d), layer_cells(m, p, d))
                   for l, m in zip(layers, twice))


def test_mirror_between_cardigan_fronts():
    left, right = panel(x0=0.0), panel(x0=41.0)
    d = Design.new()
    s = StitchLayer(cells=np.array([[1, 2, 3]], np.int16), col0=0)
    f = FairIsleLayer(motif=np.arange(4, dtype=np.int16)[None], offset=1)
    ms, mf = mirror_layers([s, f], between_stitches=True)
    for a, b in ((s, ms), (f, mf)):
        assert np.array_equal(layer_cells(a, left, d), layer_cells(b, right, d)[:, ::-1])


@pytest.mark.parametrize("x0", [0.0, 41.0, 20.5])
def test_mirror_in_panel_stays_on_the_panel(x0):
    from knitwear.design.transform import mirror_in_panel
    p = panel(x0=x0)
    d = Design.new()
    i = -p.origin_col
    xl = -p.x0 * p.gauge.stitch_w
    layers = [StitchLayer(cells=np.array([[1, 2, 3]], np.int16), col0=i + 2),
              FairIsleLayer(motif=np.arange(4, dtype=np.int16)[None], offset=1),
              VectorLayer(shapes=[Shape("rect", [(xl + 1, 1), (xl + 3, 4)], fill=2)])]
    for a, b in zip(layers, mirror_in_panel(layers, p)):
        assert np.array_equal(layer_cells(a, p, d), layer_cells(b, p, d)[:, ::-1])


def test_mirror_copies_are_independent():
    l = VectorLayer(name="art", shapes=[Shape("line", [(1, 2)], 1)])
    f = FairIsleLayer()
    ml, mf = mirror_layers([l, f])
    assert ml.id != l.id and ml.name == "art" and l.shapes[0].points == [(1, 2)]
    mf.motif[:] = 9
    assert not f.motif.any()


def test_scale_artwork():
    f = FairIsleLayer(offset=3)
    s = Shape("line", [(1, 2)], 1, thickness_cm=1.0)
    i = ImageLayer(x=1, y=2, w=3, h=4)
    scale_artwork(PanelDesign(layers=[VectorLayer(shapes=[s]), i, f]), 4, 9)
    assert s.points == [(4, 18)] and s.thickness_cm == pytest.approx(6)
    assert (i.x, i.y, i.w, i.h) == (4, 18, 12, 36) and f.offset == 3
    with pytest.raises(ValueError):
        scale_artwork(PanelDesign(), 0, 1)


# --- images ----------------------------------------------------------------------------------

COLOURS = [Colour(3, "red", "#ff0000"), Colour(7, "blue", "#0000ff"), Colour(9, "white", "#ffffff"),
           Colour(12, "black", "#000000")]
RED_BLUE = np.array([[[255, 0, 0]] * 8, [[0, 0, 255]] * 8] * 1, np.uint8).repeat(4, axis=0)


def png(a, fmt="PNG", **kw):
    f = io.BytesIO()
    (a if isinstance(a, Image.Image) else Image.fromarray(a)).save(f, fmt, **kw)
    return f.getvalue()


def test_quantise_orientation_and_ids():
    q = quantise(png(RED_BLUE), 4, 4, COLOURS, False)
    assert q.dtype == np.int16 and q.shape == (4, 4)
    assert (q[2:] == 3).all() and (q[:2] == 7).all()     # red was on top
    q[:] = 0                                             # the result is the caller's own copy
    assert (quantise(png(RED_BLUE), 4, 4, COLOURS, False) != 0).all()
    assert (quantise(png(RED_BLUE), 4, 4, [], False) == NONE).all()
    with pytest.raises(ValueError):
        quantise(png(RED_BLUE), 0, 4, COLOURS, False)


def test_quantise_averages_area():
    a = np.full((90, 90, 3), 255, np.uint8)
    a[1::3, 1::3] = 0            # a point sample would hit only black
    assert (quantise(png(a), 30, 30, COLOURS, False) == 9).all()


def test_quantise_uses_visible_difference():
    # Dark green is nearer to olive than to black for the eye.
    pal = [Colour(0, "black", "#000000"), Colour(1, "green", "#208020")]
    assert (quantise(png(np.full((4, 4, 3), (10, 75, 10), np.uint8)), 2, 2, pal, False) == 1).all()


def test_transparent_cells_become_none():
    a = np.zeros((8, 8, 4), np.uint8)
    a[:, :4] = (255, 0, 0, 255)
    a[:, 4:] = (0, 0, 255, 60)
    q = quantise(png(a), 4, 4, COLOURS, False)
    assert (q[:, :2] == 3).all() and (q[:, 2:] == NONE).all()
    # Invisible colour must not bleed into the average.
    a[:, :4] = (255, 255, 255, 255)
    a[::4, :4] = (0, 0, 0, 0)
    assert (quantise(png(a), 2, 2, COLOURS, False)[:, 0] == 9).all()


@pytest.mark.parametrize("dither", [False, True])
def test_modes(dither):
    grey = Image.fromarray(RED_BLUE).convert("L").point(lambda v: 255 if v > 40 else 0)
    cases = [grey, grey.convert("1"), grey.convert("LA"), grey.convert("RGB").convert("P"),
             Image.fromarray(np.asarray(grey).astype(np.uint16) * 257)]
    for im in cases:
        q = quantise(png(im), 4, 4, COLOURS, dither)
        assert (q[2:] == 9).all() and (q[:2] == 12).all(), im.mode
    f = Image.fromarray(np.asarray(grey).astype(np.float32))
    assert (quantise(png(f, "TIFF"), 4, 4, COLOURS, dither)[2:] == 9).all()
    cmyk = Image.fromarray(np.asarray(grey.convert("RGB"))).convert("CMYK")
    assert (quantise(png(cmyk, "JPEG"), 4, 4, COLOURS, dither)[2:] == 9).all()
    p = Image.fromarray(RED_BLUE).quantize(4)
    index = p.getpixel((0, 0))
    q = quantise(png(p, transparency=index), 4, 4, COLOURS, dither)
    assert (q[2:] == NONE).all() and (q[:2] == 7).all()


def test_dither_mixes_and_leaves_plain_areas_plain():
    bw = COLOURS[2:]
    q = quantise(png(np.full((40, 40, 3), 119, np.uint8)), 40, 40, bw, True)   # L = 50
    assert 0.4 < (q == 9).mean() < 0.6
    assert (quantise(png(np.full((40, 40, 3), 119, np.uint8)), 40, 40, bw, False) == q[0, 0]).all() \
        or len(np.unique(q)) == 2
    for c in COLOURS:
        rgb = tuple(int(c.hex[k:k + 2], 16) for k in (1, 3, 5))
        assert (quantise(png(np.full((9, 9, 3), rgb, np.uint8)), 9, 9, COLOURS, True) == c.id).all()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "TIFF"])
@pytest.mark.parametrize("tag", range(1, 9))
def test_exif_orientation(fmt, tag):
    upright = np.zeros((40, 80, 3), np.uint8)
    upright[:20, :40] = 255                              # white top left corner
    undo = {2: 0, 3: 3, 4: 1, 5: 5, 6: 2, 7: 6, 8: 4}    # Image.Transpose that stores it so
    im = Image.fromarray(upright)
    if tag > 1:
        im = im.transpose(Image.Transpose(undo[tag]))
    exif = Image.Exif()
    exif[0x0112] = tag
    data = png(im, fmt, exif=exif)
    assert image_size(data) == (80, 40)
    q = quantise(data, 8, 4, COLOURS[2:], False)
    assert (q[2:, :4] == 9).all() and (q == 9).sum() == 8


def test_bad_files(tmp_path, monkeypatch):
    bad = {"empty.png": b"", "text.png": b"hello", "cut.png": png(
        np.random.default_rng(0).integers(0, 256, (50, 50, 3), np.uint8))[:3000],
        "script.eps": b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\n"}
    for name, data in bad.items():
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ValueError, match=name):
            load_image(tmp_path / name)
    with pytest.raises(ValueError, match="missing.png"):
        load_image(tmp_path / "missing.png")
    with pytest.raises(ValueError):
        load_image(tmp_path)
    good = png(RED_BLUE)
    (tmp_path / "ok.png").write_bytes(good)
    assert load_image(str(tmp_path / "ok.png")) == good
    monkeypatch.setattr(images, "MAX_FILE_BYTES", 10)
    with pytest.raises(ValueError, match="too large"):
        load_image(tmp_path / "ok.png")


@pytest.mark.parametrize("side", [9000, 12000, 60000])
def test_huge_pictures_are_refused_before_decoding(tmp_path, side):
    import struct
    import zlib

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0" * 1000)) + chunk(b"IEND", b""))
    (tmp_path / "bomb.png").write_bytes(data)
    t = time.perf_counter()
    with pytest.raises(ValueError, match="too large"):
        load_image(tmp_path / "bomb.png")
    assert time.perf_counter() - t < 0.5


def test_caches_are_bounded_and_used():
    assert images._decoded.cache_info().maxsize and images._quantised.cache_info().maxsize
    data = png(np.zeros((30, 30, 3), np.uint8))
    quantise(data, 5, 5, COLOURS, False)
    before = images._decoded.cache_info().misses
    for w in range(1, 20):
        quantise(data, w, 5, COLOURS, False)
    assert images._decoded.cache_info().misses == before


def test_large_pictures_are_kept_small():
    im = images._decoded(png(np.zeros((2000, 3000, 3), np.uint8)))
    assert max(im.size) == images.WORK_SIZE and im.size[0] / im.size[1] == pytest.approx(1.5, 0.01)


def test_suggest_colours():
    a = np.zeros((40, 40, 4), np.uint8)
    a[..., 3] = 255
    a[:30, :, 0] = 255
    a[30:38, :, 2] = 200
    a[38:, :] = (0, 255, 0, 0)          # invisible
    assert suggest_colours(png(a), 5) == ["#ff0000", "#0000c8"]
    assert suggest_colours(png(a), 1) != [] and suggest_colours(png(a), 0) == []
    assert suggest_colours(png(np.zeros((4, 4, 4), np.uint8)), 3) == []
    rng = np.random.default_rng(11)
    noisy = np.zeros((60, 60, 3), int) + (200, 40, 40)
    noisy[:20] = (30, 60, 160)
    noisy += rng.integers(-8, 9, noisy.shape)
    got = suggest_colours(png(noisy.astype(np.uint8)), 2)
    rgb = [[int(h[k:k + 2], 16) for k in (1, 3, 5)] for h in got]
    assert np.abs(np.array(rgb) - [(200, 40, 40), (30, 60, 160)]).max() < 4


def test_image_layer_places_the_picture():
    d, p = Design.new(), panel()
    d.colours = COLOURS
    d.images["k"] = png(RED_BLUE)
    w, h = p.gauge.stitch_w, p.gauge.row_h
    l = ImageLayer(image_key="k", x=-2.5 * w, y=4 * h, w=5 * w, h=6 * h, colours=[3, 7])
    cells = layer_cells(l, p, d)
    rows, cols = np.nonzero(cells != NONE)
    assert (rows.min() - 5, rows.max() - 5, cols.min() - 20, cols.max() - 20) == (4, 9, -2, 2)
    assert (cells[9:12, 18:23] == 7).all() and (cells[12:15, 18:23] == 3).all()
    # Dragging never changes the picture, only its place.
    for dx in np.linspace(0, 1, 13):
        l.x = -2.5 * w + dx
        assert (layer_cells(l, p, d) != NONE).sum() == 30


def test_image_layer_survives_bad_input():
    d, p = Design.new(), panel()
    d.images.update(k=png(RED_BLUE), bad=b"nonsense")
    for l in (ImageLayer(image_key="none", colours=[0]), ImageLayer(image_key="bad", colours=[0]),
              ImageLayer(image_key="k"), ImageLayer(image_key="k", colours=[99]),
              ImageLayer(image_key="k", colours=[0], w=0), ImageLayer(image_key="k", colours=[0], x=1e6)):
        assert (layer_cells(l, p, d) == NONE).all()
    big = ImageLayer(image_key="k", colours=[0, 1], x=-5000, y=-5000, w=10000, h=10000)
    assert (layer_cells(big, p, d) != NONE).all()


# --- fair isle -------------------------------------------------------------------------------

def motif(*rows):
    """Rows as written, top row first."""
    return np.array([[int(c) for c in r] for r in rows[::-1]], np.int16)


def fair_isle(m, p, over=(), **kw):
    d = Design.new()
    l = FairIsleLayer(motif=m, **{"height": 1000, **kw})
    return l, rasterise(PanelDesign(layers=[l, *over]), p, d)


def test_allowed_widths_and_resize():
    assert allowed_widths() == [2, 3, 4, 6, 8, 12, 24] and allowed_widths(12) == [2, 3, 4, 6, 12]
    m = motif("23", "01")
    assert resize_motif(m, 4, 3).tolist() == [[0, 1, 0, 1], [2, 3, 2, 3], [0, 1, 0, 1]]
    assert resize_motif(m, 1, 1).tolist() == [[0]]
    out = resize_motif(m, 2, 2)
    out[:] = 5
    assert m.max() == 3


def test_good_pattern_has_no_problems():
    p = panel()
    l, c = fair_isle(motif("0011", "0000", "1111"), p)
    assert layer_problems(l, p, c, Machine()) == []


def test_float_across_the_repeat_join():
    p = panel(20, 49, 0)
    # 7 stitches inside the motif, but 8 + 1 = 9 over the join.
    l, c = fair_isle(motif("100000000000", "110000000001"), p)
    out = layer_problems(l, p, c, Machine())
    assert len(out) == 2
    assert out[0].startswith("Rows 2, 4, 6, 8 and 6 more: floats of up to 11 stitches")
    assert out[1].startswith("Rows 1, 3, 5, 7 and 6 more: floats of up to 9 stitches")
    assert layer_problems(l, p, c, Machine(max_float=11)) == []


def row_problems(l, p, c):
    """Without the message that the made-up stitches differ from the motif."""
    return [t for t in layer_problems(l, p, c, Machine()) if "other artwork" not in t]


def test_edges_and_neck_openings_have_no_floats():
    p = panel(4, 31, 0)
    l = FairIsleLayer(motif=motif("01"), height=4)
    c = np.zeros((4, 31), np.int16)
    c[0, 15] = 1                                # leading and trailing runs only
    c[1, [2, 28]] = 1
    c[1, 10:20] = NONE                          # two sides, knitted separately
    assert row_problems(l, p, c) == []
    c[2, [2, 28]] = 1
    out = row_problems(l, p, c)
    assert out == ["Row 3: floats of up to 25 stitches; the longest allowed is 7."]


def test_other_layers_count():
    p = panel(30, 41, 0)
    art = VectorLayer(shapes=[Shape("rect", [cm(p, -6, 10), cm(p, 6, 14)], NONE, 1)])
    l, c = fair_isle(motif("01", "01"), p, [art])
    assert row_problems(l, p, c) == \
        ["Rows 11-15: floats of up to 15 stitches; the longest allowed is 7."]
    art.shapes[0].fill = 2
    l, c = fair_isle(motif("01", "01"), p, [art], height=13)
    assert row_problems(l, p, c) == \
        ["Rows 11-13: 3 colours in one row; the machine knits at most 2."]


def test_width_and_message_limit():
    p = panel(200, 61, 0)
    l, _ = fair_isle(motif("01010"), p, height=200)
    c = np.zeros(p.mask.shape, np.int16)
    for r in range(40):
        c[r, [5, 14 + r]] = 1
    out = layer_problems(l, p, c, Machine())
    assert len(out) == 8 and "5 stitches wide" in out[0] and "24-stitch punchcard" in out[0]
    # Grouping keeps every row accounted for.
    assert out[-1].startswith("Rows 1-35: floats of up to")


def test_float_count_against_plain_loop():
    rng = np.random.default_rng(12)
    p = panel(1, 41, 0)
    l = FairIsleLayer(motif=motif("01"), height=1)
    for _ in range(300):
        c = (rng.random((1, 41)) < rng.choice([0.05, 0.2, 0.9])).astype(np.int16)
        longest = 0
        for colour in "01":
            text = "".join(map(str, c[0])).strip("0" if colour == "1" else "1")
            if "0" in text and "1" in text:
                longest = max(longest, *(len(t) for t in text.split(colour)))
        out = row_problems(l, p, c)
        assert bool(out) == (longest > 7)
        if out:
            assert f"up to {longest} stitches" in out[0]


def seam(front_cols, back_cols, cols=8, offset=0, half=False, start=2):
    m = np.zeros((4, cols), np.int16)
    m[:, 0] = 1
    m[3] = 0                                            # a plain row can never mismatch
    names = ("left_front", "right_front") if half else ("front",)
    shapes = {"back": panel(40, back_cols, 4, armhole=30)}
    for n in names:
        shapes[n] = panel(40, front_cols, 4, armhole=30,
                          x0={"left_front": 0.0, "right_front": float(front_cols)}.get(n))
    panels = {n: PanelDesign(layers=[FairIsleLayer(motif=m, start_row=start, height=0,
                                                   offset=0 if n == "back" else offset)]) for n in shapes}
    return seam_problems(panels, shapes), panels, shapes


def test_seam_of_a_jumper():
    assert seam(49, 49)[0] == []                        # whole repeats and one stitch
    assert seam(48, 48)[0] == []
    out = seam(53, 53)[0]
    assert len(out) == 1 and "left and right" in out[0] and out[0].startswith("Rows 7-9, 11-13")
    assert len(seam(49, 49, offset=3)[0]) == 1          # front shifted, back not
    assert seam(53, 53, start=28)[0] == []              # above the armhole
    _, panels, shapes = seam(53, 53)
    panels["back"].layers = []                          # a plain back is a choice, not a mistake
    assert seam_problems(panels, shapes) == []


def test_seam_of_a_cardigan_compares_the_real_edges():
    seen = set()
    for front in range(20, 32):
        for back in range(45, 60, 2):
            got, panels, shapes = seam(front, back, half=True)
            a = layer_cells(panels["left_front"].layers[0], shapes["left_front"], Design.new())[6]
            b = layer_cells(panels["back"].layers[0], shapes["back"], Design.new())[6]
            at = np.flatnonzero(np.concatenate((a[-8:], b[:8])) == 1)
            # Either the repeat of 8 runs on, or it does so once both edge stitches have become one.
            merged = np.flatnonzero(np.concatenate((a[-8:], b[1:9])) == 1)
            exact = np.diff(at).tolist() == [8] or a[-1] == b[0] and np.diff(merged).tolist() in ([8], [])
            assert any("left" in t for t in got) == (not exact), (front, back, at)
            seen.add(exact)
    assert seen == {True, False}


def test_artwork_over_fair_isle_is_reported():
    p = panel(40, 49, 4)
    l, c = fair_isle(motif("0101", "1010"), p, start_row=2, height=8)
    assert layer_problems(l, p, c, Machine()) == []
    c = c.copy()
    c[8, 5:8] = 1 - c[8, 5:8]
    out = layer_problems(l, p, c, Machine())
    assert out == ["Row 9: other artwork changes 3 stitches of the pattern. The punchcard does not knit those."]


def test_fair_isle_up_to_the_top():
    for rows in (40, 60):
        p = panel(rows, 49, 4)
        l = FairIsleLayer(motif=motif("0101", "1010"), start_row=0, height=0)
        c = layer_cells(l, p, Design.new())
        assert (c[4:] != NONE).all() and (c[:4] == NONE).all() and l.panel_rows(p) == range(4, rows)


def test_fill_motif_runs_on_across_the_repeat():
    m = motif("0110", "1001", "1001", "0110")
    m2 = m.copy()
    fill_motif(m2, 0, 0, 5)                             # the corners touch each other in the next repeat
    assert (m2 == 5).sum() == 4 and (m2[1:3, 1:3] == 0).all()
    fill_motif(m, 1, 1, 5)
    assert (m == 5).sum() == 4 and m[0, 0] == 0
    assert background(motif("0001", "0222"), 0, 0) == 0 and background(motif("3331", "2221"), 0, 7) == 2


def test_thin_lines_and_background_of_an_image():
    a = np.full((240, 240, 3), 255, np.uint8)
    a[60:180, 60:63] = a[60:180, 177:180] = a[60:63, 60:180] = a[177:180, 60:180] = 0
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    cols = [Colour(0, "w", "#ffffff"), Colour(1, "b", "#000000")]
    plain = quantise(b.getvalue(), 24, 24, cols, False)
    lines = quantise(b.getvalue(), 24, 24, cols, False, keep_lines=True)
    assert (plain == 1).sum() == 0 and (lines == 1).sum() == 4 * 11
    cut = quantise(b.getvalue(), 24, 24, cols, False, True, True)
    assert cut[0, 0] == NONE and cut[12, 12] == 0 and (cut == 1).sum() == 44


def test_snapshots_share_what_did_not_change():
    d = Design.new()
    front = d.panels["front"]
    front.layers = [VectorLayer(shapes=[Shape("line", [(k, 0), (k, 5)], 1) for k in range(5)]),
                    StitchLayer(cells=np.ones((3, 3), np.int16))]
    a = d.snapshot()
    assert d.snapshot(a) is a
    front.layers[0].shapes[2].points[0] = (9, 9)
    b = d.snapshot(a)
    sa, sb = a.panels["front"].layers[0].shapes, b.panels["front"].layers[0].shapes
    assert [x is y for x, y in zip(sa, sb)] == [True, True, False, True, True]
    assert sa[2].points[0] == (2, 0) and sb[2].points[0] == (9, 9)
    assert a.panels["front"].layers[1] is b.panels["front"].layers[1]
    front.layers[1].cells[0, 0] = 7                     # the live design never shares arrays
    del front.layers[0].shapes[1]
    c = d.snapshot(b)
    assert b.panels["front"].layers[1].cells[0, 0] == 1 and c.panels["front"].layers[1].cells[0, 0] == 7
    assert [s.points for s in c.panels["front"].layers[0].shapes] == [s.points for s in front.layers[0].shapes]
    live = c.snapshot()
    live.panels["front"].layers[0].shapes[0].points[0] = (5, 5)
    assert c.panels["front"].layers[0].shapes[0].points[0] == (0, 0)


def test_punchcard_matches_the_needles():
    """One card fits the back, the sleeves and both fronts of a cardigan."""
    rng = np.random.default_rng(13)
    for k in range(100):
        p = panel(60, 61, 0, x0=(None, 0.0, 61.0)[k % 3])
        h, w = int(rng.integers(1, 50)), int(rng.choice(allowed_widths()))
        m = np.stack([rng.choice(rng.choice(4, 2, replace=False), w) for _ in range(h)])
        l, c = fair_isle(m.astype(np.int16), p, offset=int(rng.integers(-30, 30)))
        card, yarns = punchcard(l, Machine())
        assert card.dtype == bool and card.shape == (len(yarns), 24)
        assert len(yarns) >= 36 and len(yarns) % h == 0 and len(yarns) - h < 36
        for r in range(p.rows):
            y = yarns[r % len(yarns)]
            for col in range(p.cols):
                needle = p.needle(col)      # column 1 works L1, L25 and R24
                n = int(needle[1:])
                hole = card[r % len(yarns), (n - 1 if needle[0] == "L" else -n) % 24]
                assert c[r, col] == (y["contrast"] if hole else y["main"])


def test_punchcard_yarns():
    # Colour 0 is the background, also in the row where it is the smaller part.
    m = motif("0000", "1111", "0111", "2000", "1000", "0001", "0000")
    card, yarns = punchcard(FairIsleLayer(motif=m), Machine(), 1)
    assert card.shape == (7, 24)
    assert [(y["main"], y["contrast"]) for y in yarns] == \
        [(0, 0), (0, 1), (0, 1), (0, 2), (0, 1), (1, 1), (0, 0)]
    assert not card[5].any()
    for bad in (motif("01010"), motif("0123"), np.full((2, 4), NONE, np.int16)):
        with pytest.raises(ValueError):
            punchcard(FairIsleLayer(motif=bad), Machine())
