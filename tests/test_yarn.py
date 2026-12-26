import numpy as np
import pytest

from knitwear.design.model import (NONE, Colour, Design, FairIsleLayer, PanelDesign, VectorLayer,
                                   Yarn)
from knitwear.garment.engine import KEEP_SIZE, GarmentSpec
from knitwear.garment.gauge import Gauge, Swatch
from knitwear.garment.shape import PanelShape
from knitwear.yarn.estimate import Usage, estimate, neckband_stitches

# 30 x 40 = 1200 stitches in 2 g: 600 stitches per gram, the knitter's own yak wool
PLAIN = Swatch(10, 10, 30, 40, 2.0)
RIB = Swatch(10, 10, 30, 40, 3.0)           # 400 per gram
FAIR = Swatch(10, 10, 30, 40, 4.8)          # 250 per gram


def make(yarns, colours, waste=0.0):
    """A 10 x 10 panel with a welt of 2 rows; the polo-free garment has no known neckband."""
    d = Design(yarns=yarns, colours=colours, waste_percent=waste, neckband_colour=0)
    shape = PanelShape("p", "P", np.ones((10, 10), bool), 5.0, 2, Gauge(30, 40))
    d.panels["p"] = PanelDesign()
    return d, {"p": shape}


@pytest.fixture(autouse=True)
def no_band(request, monkeypatch):
    if "band" not in request.node.name:
        monkeypatch.setattr("knitwear.yarn.estimate.neckband_stitches", lambda d: 0)


def test_600_stitches_per_gram():
    d, sh = make([Yarn("y", "Yak", PLAIN)], [Colour(0, "A", "#ffffff", "y")])
    c = np.zeros((10, 10), np.int16)
    c[5, :5] = NONE
    assert estimate(d, sh, {"p": c}) == [Usage(0, 95, pytest.approx(95 / 600), 20, 0)]


def test_waste_is_added():
    d, sh = make([Yarn("y", "Yak", PLAIN)], [Colour(0, "A", "#ffffff", "y")], waste=10.0)
    u, = estimate(d, sh, {"p": np.zeros((10, 10), np.int16)})
    assert u.grams == pytest.approx(100 / 600 * 1.1)


def test_rib_and_fairisle_rates_per_colour():
    d, sh = make([Yarn("y", "Yak", PLAIN, RIB, FAIR), Yarn("z", "Other", Swatch(10, 10, 30, 40, 1.2))],
                 [Colour(0, "A", "#ffffff", "y"), Colour(3, "B", "#000000", "z")])
    # rows above the welt 1..3 are panel rows 3, 4, 5; the hidden layer does not count
    d.panels["p"].layers = [VectorLayer(), FairIsleLayer(start_row=1, height=3),
                            FairIsleLayer(start_row=0, height=99, visible=False)]
    c = np.zeros((10, 10), np.int16)
    c[4, :4] = 3
    c[0, :5] = 3
    a, b = estimate(d, sh, {"p": c})
    # A: welt 15, fair isle 26, plain 5 rows of 10; B has only a plain swatch (1000 per gram)
    assert (a.colour_id, a.stitches, a.rib_stitches, a.fairisle_stitches) == (0, 91, 15, 26)
    assert a.grams == pytest.approx(15 / 400 + 26 / 250 + 50 / 600)
    assert (b.colour_id, b.stitches, b.rib_stitches, b.fairisle_stitches) == (3, 9, 5, 4)
    assert b.grams == pytest.approx(9 / 1000)


def test_fairisle_layer_past_the_edges_and_over_the_welt():
    d, sh = make([Yarn("y", "Yak", PLAIN, RIB, FAIR)], [Colour(0, "A", "#ffffff", "y")])
    d.panels["p"].layers = [FairIsleLayer(start_row=-5, height=6), FairIsleLayer(start_row=0, height=2),
                            FairIsleLayer(start_row=7, height=500), FairIsleLayer(start_row=-9, height=3)]
    u, = estimate(d, sh, {"p": np.zeros((10, 10), np.int16)})
    assert (u.rib_stitches, u.fairisle_stitches) == (20, 30)        # rows 2, 3 and 9
    assert u.grams == pytest.approx(20 / 400 + 30 / 250 + 50 / 600)


def test_hem_is_weighed_as_plain_knitting():
    d, sh = make([Yarn("y", "Yak", PLAIN, RIB)], [Colour(0, "A", "#ffffff", "y")])
    d.garment.welt = "hem"
    u, = estimate(d, sh, {"p": np.zeros((10, 10), np.int16)})
    assert u.rib_stitches == 20 and u.grams == pytest.approx(100 / 600)


def test_no_grams_without_a_weighed_swatch():
    c = np.zeros((10, 10), np.int16)
    for yarn in (Yarn("y", "Y"), Yarn("y", "Y", Swatch(10, 10, 30, 40, 0)),
                 Yarn("y", "Y", Swatch(0, 10, 30, 40, 2)), Yarn("y", "Y", None, RIB), Yarn("other", "Y", PLAIN)):
        d, sh = make([yarn], [Colour(0, "A", "#ffffff", "y")])
        u, = estimate(d, sh, {"p": c})
        assert u.stitches == 100 and u.grams is None


def test_colours_in_palette_order_and_unknown_ids_kept():
    d, sh = make([Yarn("y", "Yak", PLAIN)], [Colour(5, "A", "#ffffff", "y"), Colour(2, "B", "#000000", "y"),
                                              Colour(1, "unused", "#ff0000", "y")])
    c = np.full((10, 10), 2, np.int16)
    c[0] = 5
    c[1] = 9
    got = estimate(d, sh, {"p": c})
    assert [(u.colour_id, u.stitches) for u in got] == [(5, 10), (2, 80), (9, 10)]
    assert got[-1].grams is None


def test_neckband_choice():
    def n(**kw):
        return neckband_stitches(Design(garment=GarmentSpec(**kw)))
    # 4 ply raglan, size I (page numbers in the booklet template)
    assert n(neckline="rounded") == n(neckline="round") == 177 * 32
    assert n(polo=True) == 177 * 75
    assert n(neckline="v") == n(neckline="v", polo=True) == 187 * 14 + 117 * 14
    assert n(size="A", neckline="v") == 171 * 14          # a dash in the booklet: one band only
    assert n(garment="cardigan", neckline="v") == 17 * 673
    assert n(garment="cardigan") == 2 * 17 * 274 + 177 * 14


def test_neckband_scales_with_the_gauge():
    d = Design(garment=GarmentSpec(scaling=KEEP_SIZE), yarns=[Yarn("y", "Y", Swatch(10, 10, 28, 40))],
               gauge_yarn_id="y")
    # 177 * 28 / 31 = 159.87; 32 * 40 / 44 = 29.09
    assert neckband_stitches(d) == 160 * 29
    d.garment.scaling = "keep_stitches"
    assert neckband_stitches(d) == 177 * 32


def test_neckband_is_added_to_its_colour():
    d, sh = make([Yarn("y", "Yak", PLAIN, RIB)], [Colour(0, "A", "#ffffff", "y"), Colour(1, "B", "#000000", "y")])
    d.neckband_colour = 1
    a, b = estimate(d, sh, {"p": np.zeros((10, 10), np.int16)})
    assert a.stitches == 100 and (b.stitches, b.rib_stitches) == (5664, 5664)
    assert b.grams == pytest.approx(5664 / 400)


def test_neckband_with_the_whole_garment():
    d = Design.new()
    d.yarns[0].swatch = Swatch(10, 10, 31, 44, 31 * 44 / 600)
    d.gauge_yarn_id = d.yarns[0].id
    shapes = d.shapes()
    rasters = {n: np.where(s.mask, 0, NONE).astype(np.int16) for n, s in shapes.items()}
    u, = estimate(d, shapes, rasters)
    total = sum(s.stitch_count for s in shapes.values()) + 177 * 32
    assert u.stitches == total and u.grams == pytest.approx(total / 600 * 1.1)
