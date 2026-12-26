"""Seams and ghosts: which stitches of two pieces meet."""
import numpy as np
import pytest

from knitwear.design.ghosts import BAND, FINE, ghost_map
from knitwear.design.model import NONE, Design
from knitwear.garment.seams import BAND_PULL, seams
from knitwear.templates.loader import load_all
from knitwear.yarn.estimate import band_sizes

CASES = [(t, g, s) for t, tpl in load_all().items() for g in tpl.garments() for s in (tpl.sizes[0], tpl.sizes[-1])]


def make(template="singer_4ply_raglan", garment="jumper", size=None, neckline="rounded"):
    d = Design.new()
    d.garment.template_id, d.garment.garment, d.garment.neckline = template, garment, neckline
    d.garment.size = size or d.template().sizes[len(d.template().sizes) // 2]
    return d, d.shapes()


def sewn(d, shapes):
    return seams(shapes, d.template().construction, band_sizes(d)[0])


@pytest.mark.parametrize("template,garment,size", CASES)
@pytest.mark.parametrize("neckline", ["rounded", "v"])
def test_seams_of_every_garment(template, garment, size, neckline):
    d, shapes = make(template, garment, size, neckline)
    all_ = sewn(d, shapes)
    kinds = [s.kind for s in all_]
    set_in = d.template().construction != "raglan"
    assert kinds.count("side") == 2 and kinds.count("armhole") == 4 and kinds.count("underarm") == 2
    assert kinds.count("shoulder") == (2 if set_in else 0) and kinds.count("front") == (garment == "cardigan")
    for s in all_:
        for e in (s.a, s.b):
            sh = shapes[e.panel]
            assert (np.diff(e.at) > 0).all() and np.isfinite(e.points).all()
            assert e.points[:, 1].max() <= (sh.rows - sh.welt_rows) * sh.gauge.row_h + 1e-6
            # The way out of the panel leaves the stitches behind.
            mid = (e.points[1:] + e.points[:-1]) / 2
            row, col = sh.cm_to_grid(*(mid - 1.5 * e.outward()).T)
            row, col = np.floor(row).astype(int), np.floor(col).astype(int)
            ok = (row >= 0) & (row < sh.rows) & (col >= 0) & (col < sh.cols)
            assert ok.any() and sh.mask[row[ok], col[ok]].mean() > 0.7
        if s.kind in ("side", "underarm"):
            la, lb = (np.hypot(*np.diff(e.points, axis=0).T).sum() for e in (s.a, s.b))
            assert abs(la - lb) < 2.0


@pytest.mark.parametrize("template,garment,size", CASES)
def test_ghosts_touch_the_panel(template, garment, size):
    d, shapes = make(template, garment, size)
    all_ = sewn(d, shapes)
    for name, s in shapes.items():
        m = ghost_map(name, shapes, all_, 8)
        own = np.zeros(m.panel.shape, bool)
        x = m.cols0 * FINE
        own[:s.rows * FINE, x:x + s.cols * FINE] = np.repeat(np.repeat(s.mask, FINE, 0), FINE, 1)
        assert not (own & (m.panel != -1)).any()            # never on top of the panel itself
        # Next to the outermost stitches up to the armhole there is always an attached stitch.
        for r in range(s.markers["armhole"]):
            c = np.flatnonzero(own[r * FINE + 1])
            for k, seam in ((c[0] - 1, s.x0 > 0), (c[-1] + 1, s.x0 < s.cols)):
                if seam:
                    assert m.panel[r * FINE + 1, k] != -1
        for n, k in zip(m.names, range(9)):
            st = m.stitch[m.panel == k]
            assert len(st) and shapes[n].mask.ravel()[st].all()


def test_side_seam_continues_the_row():
    d, shapes = make()
    m = ghost_map("front", shapes, sewn(d, shapes), 10)
    f, b = shapes["front"], shapes["back"]
    for row in (0, 30, 100, f.markers["armhole"] - 1):
        y = f.cell_to_cm(row, 0)[1]
        name, st = m.at(f.cell_to_cm(row, f.cols - 1)[0] + f.gauge.stitch_w, y)
        assert (name, divmod(st, b.cols)) == ("back", (row, 0))
        name, st = m.at(f.cell_to_cm(row, 0)[0] - 5 * f.gauge.stitch_w, y)
        assert (name, divmod(st, b.cols)) == ("back", (row, b.cols - 5))
    assert m.at(0, 20) is None


def test_colours_and_sleeve_attached_to_itself():
    d, shapes = make()
    all_ = sewn(d, shapes)
    rasters = {n: np.where(s.mask, 0, NONE).astype(np.int16) for n, s in shapes.items()}
    s = shapes["left_sleeve"]
    a, b = s.row_runs(100)[0]
    rasters["left_sleeve"][100, b - 2:b] = 2
    m = ghost_map("left_sleeve", shapes, all_, 6)
    x, y = s.cell_to_cm(100, a)
    name, st = m.at(x - 0.6 * s.gauge.stitch_w, y)
    row, col = divmod(st, s.cols)
    assert name == "left_sleeve" and row == 100 and b - 2 <= col < b       # the seam line is smoothed
    out = m.colours(rasters, 1)
    assert (out == 2).any() and out.shape == m.panel.shape and (out[m.panel == -1] == NONE).all()


def test_button_band_lies_between_the_fronts():
    d, shapes = make(garment="cardigan")
    width = band_sizes(d)[0]
    assert 2 < width < 8 and 0 < BAND_PULL < 1
    m = ghost_map("left_front", shapes, sewn(d, shapes), 12)
    s = shapes["left_front"]
    row = m.panel[50 * FINE + 1, :m.cols0 * FINE]
    assert abs((row == BAND).sum() / FINE * s.gauge.stitch_w - width) < s.gauge.stitch_w
    assert m.names[row[row >= 0][0]] == "right_front"
    assert (m.colours({n: np.where(p.mask, 0, NONE) for n, p in shapes.items()}, 3) == 3).any()


@pytest.mark.parametrize("wider", [-3, 0, 4, 10])
@pytest.mark.parametrize("garment", ["jumper", "cardigan"])
def test_shoulders_meet_stitch_by_stitch(garment, wider):
    """Also when the front neck has another width than the booklet's back neck."""
    for template in ("singer_4ply_set_in", "singer_5ply_set_in"):
        for size in ("A", "C", "I"):
            d, _ = make(template, garment, size)
            d.garment.neck_width_adjust_cm = wider
            shapes = d.shapes()
            f, b = shapes["front" if garment == "jumper" else "left_front"], shapes["back"]
            m = ghost_map(f.name, shapes, sewn(d, shapes), 10)
            last = f.markers["shoulder"] - 1
            first, end = f.row_runs(last)[-1]
            start = b.row_runs(b.markers["shoulder"] - 1)[0][0]
            for i in range(end - first):
                col = end - 1 - i
                top = np.flatnonzero(f.mask[:, col])[-1]
                x, y = f.cell_to_cm(top + 1, col)
                name, st = m.at(x, y)
                assert name == "back" and abs(st % b.cols - start - i) <= 2


def test_side_seam_wins_below_the_armhole():
    for template, size in (("singer_5ply_set_in", "G"), ("singer_8ply_raglan", "F"), ("singer_4ply_set_in", "I")):
        d, shapes = make(template, size=size)
        m, f, b = ghost_map("front", shapes, sewn(d, shapes), 10), shapes["front"], shapes["back"]
        for row in range(f.markers["armhole"] - 20, f.markers["armhole"]):
            for k in range(1, 10):
                x, y = f.cell_to_cm(row, f.cols - 1)
                name, st = m.at(x + k * f.gauge.stitch_w, y)
                assert name == "back" and divmod(st, b.cols) == (row, k - 1)


def test_front_that_ends_at_the_armhole():
    for template in ("singer_4ply_raglan", "singer_4ply_set_in"):
        for deep in range(0, 21):
            d, _ = make(template, size="A", neckline="round")
            d.garment.neck_width_adjust_cm, d.garment.neck_depth_adjust_cm = 15, deep
            shapes = d.shapes()
            for n in shapes:
                ghost_map(n, shapes, sewn(d, shapes), 10)
