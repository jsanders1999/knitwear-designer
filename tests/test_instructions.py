"""The instructions are replayed from their text alone and must give back the outline exactly."""
import re

import numpy as np
import pytest

from knitwear.garment.engine import KEEP_SIZE, GarmentSpec, build_panels
from knitwear.garment.gauge import Gauge
from knitwear.garment.instructions import write_instructions
from knitwear.garment.shape import PanelShape
from knitwear.templates import loader

G = Gauge(31, 44)
T = loader.load_all()
SHAPING = re.compile(r"Rows? (\d+)(?:-(\d+))?: (cast off|cast on|decrease|increase) (.*)\. "
                     r"Row (\d+) has (\d+) stitch(?:es)?( per side)?\.")
WHERE = r"(each end|at (?:armhole|neck|side|left|right) edge)"


def parse(line):
    """(where, [(row, removed)], checkpoint row, checkpoint stitches) or None."""
    m = SHAPING.fullmatch(line)
    if not m:
        return None
    first, last, verb, rest, crow, count, _ = m.groups()
    first, last = int(first), int(last or first)
    sign = 1 if verb in ("cast off", "decrease") else -1
    events = []
    if m1 := re.fullmatch(rf"(\d+) stitch(?:es)? {WHERE}(?: \(at the beginning of rows (\d+) and (\d+)\))?", rest):
        events, where = [(first, sign * int(m1[1]))], m1[2]
        assert first == last and (m1[3] is None or (int(m1[3]), int(m1[4])) == (first, first + 1))
    elif m1 := re.fullmatch(rf"(\d+) stitch(?:es)? {WHERE} every (?:(\d+)(?:st|nd|rd|th) )?row, (\d+) times", rest):
        where, step = m1[2], int(m1[3] or 1)
        events = [(first + k * step, sign * int(m1[1])) for k in range(int(m1[4]))]
        assert events[-1][0] == last
    else:
        m1 = re.fullmatch(rf"{WHERE} (.*)", rest)
        assert m1, line
        where = m1[1]
        for part in m1[2].split("; "):
            p = re.fullmatch(r"(\d+) stitch(?:es)? (?:(\d+) times, )?on rows? ([\d, ]+)", part)
            assert p, line
            rows = [int(x) for x in p[3].split(", ")]
            assert len(rows) == int(p[2] or 1)
            events += [(r, sign * int(p[1])) for r in rows]
        assert min(events)[0] == first and max(events)[0] == last
    return where, events, int(crow), int(count)


def replay(lines, half):
    """Runs of every row, relative to the left end of the cast-on row."""
    find = lambda pat: next((m for l in lines if (m := re.search(pat, l))), None)
    n_cast = int(find(r"Cast on (\d+) stitch")[1])
    n_rows = int(find(r"Row (\d+) is the last row")[1])
    neck = find(r"Row (\d+): divide for the neck\. Cast off the centre (\d+) stitch.*; "
                r"row \d+ has (\d+) stitches on each side")
    # change per row and boundary: [outer left, neck left, neck right, outer right], + is to the right
    move = np.zeros((n_rows + 2, 4), int)
    checks, straight = [], []
    split = int(neck[1]) if neck else n_rows + 1
    for l in lines:
        got = parse(l)
        if got is None:
            if m := re.fullmatch(r"Rows (\d+)-(\d+): knit straight \((\d+) rows\)\.", l):
                assert int(m[2]) - int(m[1]) + 1 == int(m[3])
                straight.append((int(m[1]), int(m[2])))
            else:
                assert re.match(r"A row number|Seen from|Cast on|Rows? [\d-]+: knit the welt|"
                                r"Row \d+: divide|Both sides alike|Row \d+ is the last", l), l
            continue
        where, events, crow, count = got
        checks.append((crow, count))
        for r, k in events:
            if where == "each end":
                move[r] += (k, 0, 0, -k)
            elif half:
                left = (where == "at neck edge") == (half == "left")
                move[r, 0 if left else 3] += k if left else -k
            elif where in ("at left edge", "at right edge"):
                move[r, 0 if "left" in where else 3] += k if "left" in where else -k
            elif where == "at armhole edge":
                assert r >= split
                move[r] += (k, 0, 0, -k)
            else:
                assert r > split
                move[r] += (0, -k, k, 0)
    a, b = 0, n_cast
    out = []
    for r in range(1, n_rows + 1):
        a, b = a + move[r, 0], b + move[r, 3]
        if r == split:
            gap = int(neck[2])
            assert (b - a - gap) % 2 == 0
            c = a + (b - a - gap) // 2
            d = c + gap
            assert c - a == int(neck[3])
        if r > split:
            c, d = c + move[r, 1], d + move[r, 2]
        out.append([(a, b)] if r < split else [(a, c), (d, b)])
    per = lambda r: out[r - 1][0][1] - out[r - 1][0][0]
    for r, count in checks:
        assert per(r) == count
    for x, y in straight:
        assert all(out[k - 1] == out[x - 1] for k in range(x, y + 1))
    left = int(re.search(r"cast off the remaining (\d+) stitch", lines[-1])[1])
    assert left == per(n_rows)
    return out


def assert_complete(p: PanelShape):
    half = "left" if p.x0 == 0 else "right" if p.x0 == p.cols else None
    lines = write_instructions(p)
    got = replay(lines, half)
    want = [p.row_runs(r) for r in range(p.rows)]
    off = want[0][0][0]
    assert [[(a + off, b + off) for a, b in row] for row in got] == want, "\n".join(lines)
    return lines


GAUGES = [("keep_stitches", None), (KEEP_SIZE, Gauge(27.3, 39.1)), (KEEP_SIZE, Gauge(36, 52)),
          (KEEP_SIZE, Gauge(22.5, 41))]


@pytest.mark.parametrize("tid,garment", [(t, g) for t in sorted(T) for g in T[t].garments()])
def test_replaying_the_text_gives_back_every_stitch(tid, garment):
    t = T[tid]
    seen = set()        # backs and sleeves do not depend on the neckline
    for size in t.sizes:
        for scaling, gauge in GAUGES:
            for neck in ("rounded", "round", "v"):
                for sleeve in t.sleeves(garment) if neck == "round" else ["long"]:
                    spec = GarmentSpec(tid, garment, size, neck, sleeve=sleeve, scaling=scaling,
                                       welt="hem" if size == "C" else "rib")
                    for p in build_panels(spec, t, gauge or t.gauge).values():
                        key = (p.mask.shape, p.x0, p.mask.tobytes())
                        if key not in seen:
                            seen.add(key)
                            assert_complete(p)


def test_adjusted_garments():
    for garment in ("jumper", "cardigan"):
        for neck in ("rounded", "round", "v"):
            for body, depth, wide in ((-9, 4, 3), (7.5, 20, -2), (0, -2, 5)):
                spec = GarmentSpec(garment=garment, neckline=neck, body_adjust_cm=body,
                                   sleeve_adjust_cm=body, neck_depth_adjust_cm=depth,
                                   neck_width_adjust_cm=wide)
                for p in build_panels(spec, T[spec.template_id], G).values():
                    assert_complete(p)


def test_booklet_wording_for_the_back():
    p = build_panels(GarmentSpec(), T["singer_4ply_raglan"], G)["back"]
    assert write_instructions(p)[1:] == [
        "Cast on 169 stitches.",
        "Rows 1-22: knit the welt.",
        "Rows 23-176: knit straight (154 rows).",
        "Row 177: cast off 7 stitches each end (at the beginning of rows 177 and 178). "
        "Row 177 has 155 stitches.",
        "Rows 181-185: decrease 1 stitch each end every 4th row, 2 times. Row 185 has 151 stitches.",
        "Rows 187-291: decrease 1 stitch each end every 2nd row, 53 times. Row 291 has 45 stitches.",
        "Row 292 is the last row: cast off the remaining 45 stitches."]


def test_cardigan_fronts_name_the_edges_from_the_right_side():
    ps = build_panels(GarmentSpec(garment="cardigan"), T["singer_4ply_raglan"], G)
    left, right = (write_instructions(ps[n]) for n in ("left_front", "right_front"))
    assert "neck edge is on the left and the armhole edge on the right" in left[1]
    assert "neck edge is on the right and the armhole edge on the left" in right[1]
    assert left[2:] == right[2:]
    assert not any("each end" in l for l in left)


def panel(rows, x0=None, welt=0):
    width = max(b for row in rows for _, b in row)
    mask = np.zeros((len(rows), width), bool)
    for r, row in enumerate(rows):
        for a, b in row:
            mask[r, a:b] = True
    return PanelShape("p", "Panel", mask, width / 2 if x0 is None else x0, welt, G)


def test_uneven_panel_and_wide_steps():
    p = panel([[(4, 14)], [(4, 14)], [(0, 15)], [(1, 15)], [(3, 11)], [(3, 11)]])
    lines = assert_complete(p)
    assert any("cast on 4 stitches at left edge" in l for l in lines)
    assert any("cast off 4 stitches at right edge" in l for l in lines)


def test_side_edge_below_the_armhole():
    p = panel([[(0, 10)], [(0, 11)], [(0, 12)], [(0, 8)], [(1, 8)]], x0=0)
    p.markers["armhole"] = 3
    lines = write_instructions(p)
    assert any("increase 1 stitch at side edge every row, 2 times" in l for l in lines)
    assert any("cast off 4 stitches at armhole edge" in l for l in lines)
    assert any("decrease 1 stitch at neck edge" in l for l in lines)


def test_two_unlike_neck_sides_are_written_separately():
    p = panel([[(0, 20)], [(0, 8), (11, 20)], [(0, 7), (12, 19)], [(0, 7), (12, 19)]])
    text = "\n".join(write_instructions(p))
    assert "8 stitches on the left and 9 on the right side" in text
    assert "Left side, seen from the right side" in text and "Right side, seen" in text


def test_degenerate_outlines():
    assert write_instructions(PanelShape("p", "P", np.zeros((3, 4), bool), 2, 0, G)) == \
        ["This panel has no stitches."]
    assert_complete(panel([[(0, 5)]]))
    with pytest.raises(ValueError, match="one piece"):
        write_instructions(panel([[(0, 2), (3, 5), (6, 8)]]))
