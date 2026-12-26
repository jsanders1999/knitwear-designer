import json
from pathlib import Path

import numpy as np
import pytest

from knitwear.garment.engine import GarmentSpec, build_panels, KEEP_SIZE
from knitwear.garment.gauge import Gauge, Swatch
from knitwear.templates import loader

DATA = json.loads((Path(__file__).parent / "data" / "spreadsheet_size_i.json").read_text())
T = loader.load_all()


@pytest.mark.parametrize("tid", sorted(T))
def test_template_matches_booklet_arithmetic(tid):
    assert loader.check(T[tid]) == []


def panels(gauge=None, **kw):
    s = GarmentSpec(**kw)
    t = T[s.template_id]
    return build_panels(s, t, gauge or t.gauge)


@pytest.mark.parametrize("panel", ["back", "front"])
def test_matches_users_spreadsheet_stitch_for_stitch(panel):
    p = panels()[panel]
    want = DATA[panel]          # rows from the cast-on, each a list of [start, end) runs
    assert p.rows == len(want)
    for r, runs in enumerate(want):
        assert [list(x) for x in p.row_runs(r)] == runs, f"row {r + 1}"


def test_sleeve_follows_booklet_not_spreadsheet():
    p = panels()["left_sleeve"]
    assert (p.rows, p.stitch_count, int(p.mask[-1].sum())) == (320, 27872, 13)


def all_specs():
    for tid, t in T.items():
        for g in t.garments():
            for size in t.sizes:
                yield tid, g, size


@pytest.mark.parametrize("tid,garment,size", list(all_specs()))
def test_every_variant_is_well_formed(tid, garment, size):
    t = T[tid]
    for scaling, gauge in (("keep_stitches", t.gauge), (KEEP_SIZE, Gauge(27.3, 39.1)), (KEEP_SIZE, Gauge(36, 52))):
        for neck in ("rounded", "round", "v"):
            for sleeve in t.sleeves(garment):
                ps = build_panels(GarmentSpec(tid, garment, size, neck, sleeve=sleeve, scaling=scaling), t, gauge)
                assert set(ps) == ({"back", "front"} if garment == "jumper" else {"back", "left_front", "right_front"}) | {"left_sleeve", "right_sleeve"}
                for n, p in ps.items():
                    assert p.mask.any(axis=1).all(), n
                    if p.x0 == p.cols / 2:
                        assert (p.mask == p.mask[:, ::-1]).all(), n
                    runs = [len(p.row_runs(r)) for r in range(p.rows)]
                    assert max(runs) <= 2 and runs == sorted(runs), n
                if t.construction == "raglan":   # raglan seams must have equal length
                    b, s = ps["back"], ps["left_sleeve"]
                    assert abs((b.rows - b.markers["armhole"]) - (s.rows - s.markers["armhole"])) <= 2


def test_keep_size_preserves_cm():
    base = panels()
    own = Gauge(28, 40)
    scaled = panels(gauge=own, scaling=KEEP_SIZE)
    for n in base:
        assert scaled[n].width_cm == pytest.approx(base[n].width_cm, abs=2 * own.stitch_w)
        assert scaled[n].height_cm == pytest.approx(base[n].height_cm, abs=5 * own.row_h)


def test_keep_stitches_changes_cm_only():
    a, b = panels()["back"], panels(gauge=Gauge(28, 40))["back"]
    assert (a.mask == b.mask).all() and b.width_cm > a.width_cm


def test_length_and_neck_adjustments():
    base = panels()
    longer = panels(body_adjust_cm=5, sleeve_adjust_cm=-3)
    assert longer["back"].rows == base["back"].rows + 22
    assert longer["left_sleeve"].rows == base["left_sleeve"].rows - 14
    assert longer["left_sleeve"].cols == base["left_sleeve"].cols
    for neck in ("rounded", "round", "v"):
        b = panels(neckline=neck)["front"]
        d = panels(neckline=neck, neck_depth_adjust_cm=3)["front"]
        assert d.markers["neck"] < b.markers["neck"], neck
        assert d.stitch_count < b.stitch_count
        w = panels(neckline=neck, neck_width_adjust_cm=2)["front"]
        assert w.stitch_count < b.stitch_count


def test_swatch():
    s = Swatch(10, 10, 31, 44, 31 * 44 / 600)
    assert s.gauge == Gauge(31, 44) and s.stitches_per_gram == pytest.approx(600)


def test_cm_round_trip():
    p = panels()["front"]
    x, y = p.cell_to_cm(100, 84)
    assert x == pytest.approx(0) and p.origin_col == 84
    r, c = p.cm_to_grid(x, y)
    assert (int(np.floor(r)), int(np.floor(c))) == (100, 84)


def test_scaled_shoulders_cast_off_every_second_row():
    for tid in ("singer_4ply_set_in", "singer_5ply_set_in"):
        for size in T[tid].sizes:
            for g in (Gauge(26.3, 30), Gauge(36, 52)):
                p = panels(template_id=tid, size=size, scaling=KEEP_SIZE, gauge=g)["back"]
                w = p.mask.sum(axis=1)[p.markers["shoulder"]:]
                assert (w[0::2] == w[1::2]).all()


@pytest.mark.parametrize("tid", sorted(T))
def test_extreme_adjustments_never_break_a_garment(tid):
    from knitwear.garment.instructions import write_instructions
    t = T[tid]
    for garment in t.garments():
        for size in (t.sizes[0], t.sizes[-1]):
            for style in ("rounded", "round", "v"):
                for kw in (dict(neck_width_adjust_cm=-10), dict(neck_depth_adjust_cm=-10), dict(neck_width_adjust_cm=15),
                           dict(neck_width_adjust_cm=-10, neck_depth_adjust_cm=20), dict(body_adjust_cm=-30),
                           dict(sleeve_adjust_cm=-30, sleeve=t.sleeves(garment)[-1])):
                    ps = panels(template_id=tid, garment=garment, size=size, neckline=style, **kw)
                    for p in ps.values():
                        assert p.mask.any(axis=1).all() and write_instructions(p)
                    s = ps["left_sleeve"]
                    below = s.mask[:s.markers["armhole"]].sum(axis=1)
                    assert (np.diff(below) <= 2).all()          # one increase per side at a time


def test_a_wider_neck_warns_about_the_seams():
    for tid, word in (("singer_4ply_raglan", "raglan edge"), ("singer_4ply_set_in", "shoulder")):
        assert not any(p.warnings for p in panels(template_id=tid).values())
        assert word in panels(template_id=tid, neck_width_adjust_cm=6)["front"].warnings[0]
