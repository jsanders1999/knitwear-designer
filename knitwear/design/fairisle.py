"""Fair isle on a punchcard machine: motif sizes, checks and punchcards.

The card has as many columns as the machine's repeat (24) and they are fixed to the needle bed.
Column 1 works needle L1, column 2 needle L2 and so on, up to column 24, which works L24 and R1.
Stitch index i hangs on a needle of card column (i - 1) % 24 + 1 in every panel (see
PanelShape.needle_zero), so one card fits all pieces of a garment.
"""
from __future__ import annotations

import numpy as np

from ..garment.shape import PanelShape
from .model import NONE, PUNCHCARD_WIDTH, FairIsleLayer, Machine, PanelDesign

MAX_MESSAGES = 8
MAX_RANGES = 4              # row ranges written out in one message


def allowed_widths(repeat: int = PUNCHCARD_WIDTH) -> list[int]:
    """Motif widths that fit a whole number of times on the card."""
    return [n for n in range(2, repeat + 1) if repeat % n == 0]


def resize_motif(motif, cols: int, rows: int) -> np.ndarray:
    """The motif at a new size: repeated where it grows, cut off at the top and right where it
    shrinks. The bottom left stitch stays in place."""
    motif = np.asarray(motif, np.int16)
    h, w = motif.shape
    return motif[np.ix_(np.arange(max(rows, 1)) % h, np.arange(max(cols, 1)) % w)]


def background(motif: np.ndarray, row: int, base: int) -> int:
    """The colour that counts as background in a motif row: the panel's own colour if the row (or
    else the motif) has it, otherwise the colour used most."""
    here = motif[row]
    for cells in ((here, motif) if len(np.unique(here)) > 1 else (motif,)):
        if (cells == base).any():
            return base
        if cells is here:
            ids, count = np.unique(cells, return_counts=True)
            return int(ids[count.argmax()])
    ids, count = np.unique(motif, return_counts=True)
    return int(ids[count.argmax()])


def fill_motif(motif: np.ndarray, row: int, col: int, colour: int) -> None:
    """Fill the area of one colour around a cell, in place. The area runs on from repeat to repeat
    in all directions, as it does in the knitting."""
    was = motif[row, col]
    if was == colour:
        return
    h, w = motif.shape
    todo = [(row, col)]
    while todo:
        r, c = todo.pop()
        if motif[r, c] == was:
            motif[r, c] = colour
            todo += [((r + 1) % h, c), ((r - 1) % h, c), (r, (c + 1) % w), (r, (c - 1) % w)]


# --- checks ----------------------------------------------------------------------------------

def _rows_text(rows: list[int]) -> str:
    """Row indices as the knitter counts them: "Row 5" or "Rows 5-8, 12 and 30 more"."""
    ranges: list[list[int]] = []
    for r in rows:
        if ranges and r == ranges[-1][1] + 1:
            ranges[-1][1] = r
        else:
            ranges.append([r, r])
    parts = [f"{a + 1}" if a == b else f"{a + 1}-{b + 1}" for a, b in ranges[:MAX_RANGES]]
    rest = sum(b - a + 1 for a, b in ranges[MAX_RANGES:])
    if rest:
        text = ", ".join(parts) + f" and {rest} more"
    else:
        text = " and ".join(filter(None, (", ".join(parts[:-1]), parts[-1])))
    return ("Row " if len(rows) == 1 else "Rows ") + text


def _check_row(row: np.ndarray) -> tuple[int, int]:
    """(most colours knitted together, longest float) in one row.

    Stitches on either side of a neck opening are knitted separately, with their own yarn, so
    each stretch is looked at by itself. Floats are only counted where exactly two colours are
    knitted together. Yarn that starts or ends inside a stretch does not float to the edge.
    """
    most, longest = 0, 0
    edge = np.diff(np.concatenate(([0], (row != NONE).astype(np.int8), [0])))
    for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
        part = row[a:b]
        ids = np.unique(part)
        most = max(most, len(ids))
        if len(ids) == 2:
            for colour in ids:
                at = np.flatnonzero(part == colour)
                if len(at) > 1:
                    longest = max(longest, int(np.diff(at).max()) - 1)
    return most, longest


def _cells(layer: FairIsleLayer, shape: PanelShape) -> np.ndarray:
    """The layer on its own; NONE where it is not."""
    out = np.full(shape.mask.shape, NONE, np.int16)
    rows = layer.panel_rows(shape)
    if len(rows) and layer.motif.size:
        h, w = layer.motif.shape
        k = np.array(rows) - shape.welt_rows - layer.start_row
        i = np.arange(shape.cols) - shape.origin_col - layer.offset
        out[rows.start:rows.stop] = layer.motif[np.ix_(k % h, i % w)]
    out[~shape.mask] = NONE
    return out


def layer_problems(layer: FairIsleLayer, shape: PanelShape, colours: np.ndarray,
                   machine: Machine, above: tuple[FairIsleLayer, ...] = ()) -> list[str]:
    """What would go wrong when knitting the rows of this layer, for the knitter to read.

    colours is the finished panel (from rasterise), so artwork over the fair isle counts too.
    ``above`` are the visible fair isle layers on top of this one; rows they take over are knitted
    from their card.
    """
    out = []
    width = layer.motif.shape[1]
    if width < 1 or machine.repeat % width:
        sizes = ", ".join(map(str, allowed_widths(machine.repeat)))
        out.append(f"The motif is {width} stitches wide, which does not fit the "
                   f"{machine.repeat}-stitch punchcard. Use {sizes}.")
    own = _cells(layer, shape)
    for l in above:
        own[l.panel_rows(shape).start:l.panel_rows(shape).stop] = NONE
    covered = (own != NONE) & (own != colours)
    if covered.any():
        n = int(covered.sum())
        out.append(f"{_rows_text(np.flatnonzero(covered.any(axis=1)).tolist())}: other artwork "
                   f"changes {n} {'stitch' if n == 1 else 'stitches'} of the pattern. "
                   f"The punchcard does not knit those.")
    crowded: dict[int, list[int]] = {}
    floats: dict[int, list[int]] = {}
    for r in layer.panel_rows(shape):
        most, longest = _check_row(colours[r])
        if most > 2:
            crowded.setdefault(most, []).append(r)
        if longest > machine.max_float:
            floats.setdefault(longest, []).append(r)
    for n in sorted(crowded, reverse=True):
        out.append(f"{_rows_text(crowded[n])}: {n} colours in one row; "
                   f"the machine knits at most 2.")
    lengths = sorted(floats, reverse=True)
    room = max(MAX_MESSAGES - len(out), 1)
    if len(lengths) > room:             # put the shortest ones together
        last = lengths[room - 1]
        floats[last] = sorted(r for n in lengths[room - 1:] for r in floats[n])
        lengths = lengths[:room]
    for n in lengths:
        out.append(f"{_rows_text(floats[n])}: floats of up to {n} stitches; "
                   f"the longest allowed is {machine.max_float}.")
    if len(out) > MAX_MESSAGES:
        out = out[:MAX_MESSAGES - 1] + [f"And {len(out) - MAX_MESSAGES + 1} more problems."]
    return out


def seam_problems(panels: dict[str, PanelDesign], shapes: dict[str, PanelShape]) -> list[str]:
    """Rows in which a fair isle pattern jumps at a side seam of the body.

    Front and back are compared stitch by stitch below the armhole, in rows where both have fair
    isle. The pattern runs on when the back continues where the front stops, or when both edge
    stitches are the same one: mattress stitch takes half of each. Sleeves are left out, because
    their edges slant and the repeat can never meet all the way up.
    """
    if "back" not in shapes:
        return []
    half = "left_front" in shapes
    # (panel on the left of the seam, panel on its right), seen from the right side
    seams = [("left_front" if half else "front", "back"), ("back", "right_front" if half else "front")]
    grids, bad = {}, []
    for name in {n for s in seams for n in s} & set(shapes):
        grid, width = np.full(shapes[name].mask.shape, NONE, np.int16), np.zeros(shapes[name].rows, int)
        for l in panels[name].layers if name in panels else ():
            if isinstance(l, FairIsleLayer) and l.visible and l.motif.size:
                rows = l.panel_rows(shapes[name])
                grid[rows.start:rows.stop] = _cells(l, shapes[name])[rows.start:rows.stop]
                width[rows.start:rows.stop] = l.motif.shape[1]
        grids[name] = grid, width
    for a, b in seams:
        rows = []
        if a in grids and b in grids:
            (ga, wa), (gb, wb) = grids[a], grids[b]
            for r in range(min(shapes[n].markers.get("armhole", shapes[n].rows) for n in (a, b))):
                w = int(max(wa[r], wb[r]))
                if not wa[r] or not wb[r]:
                    continue
                left, right = ga[r][shapes[a].mask[r]][-w:], gb[r][shapes[b].mask[r]][:w]
                if len(left) == len(right) and not (np.array_equal(left, right)
                                                    or np.array_equal(np.roll(left, 1), right)):
                    rows.append(r)
        bad.append(rows)
    where = {0: "left", 1: "right"}
    if bad[0] and bad[0] == bad[1]:
        bad, where = bad[:1], {0: "left and right"}
    return [f"{_rows_text(rows)}: the fair isle does not run on from front to back at the "
            f"{where[k]} side seam (as worn)." for k, rows in enumerate(bad) if rows]


# --- punchcard -------------------------------------------------------------------------------

def punchcard(layer: FairIsleLayer, machine: Machine,
              min_rows: int = 36) -> tuple[np.ndarray, list[dict]]:
    """The card for a layer: bool (rows, repeat), True = punched = contrast colour, and for every
    card row {"main": colour id, "contrast": colour id}.

    Columns are in the order of the chart seen from the right side; see the top of this file for
    the needles. Row 0 is the first pattern row (bottom) and the card holds whole motif repeats, at least
    min_rows rows. The main colour is the one used most in the whole motif, so that a background
    stays in the same yarn feeder. A row in one colour has no holes, and that colour is given as
    both main and contrast. Raises ValueError (readable) if the motif cannot be punched.
    """
    h, w = layer.motif.shape
    if h < 1 or w < 1 or machine.repeat % w:
        raise ValueError(f"A motif of {w} stitches does not fit a punchcard of "
                         f"{machine.repeat} stitches.")
    if (layer.motif == NONE).any():
        raise ValueError("The motif has stitches without a colour.")
    ids, counts = np.unique(layer.motif, return_counts=True)
    use = dict(zip(ids.tolist(), counts.tolist()))
    motif = layer.motif[:, (np.arange(machine.repeat) + 1 - layer.offset) % w]
    holes = np.zeros((h, machine.repeat), bool)
    yarns = []
    for k, row in enumerate(motif):
        found = sorted(set(row.tolist()), key=lambda c: (-use[c], c))
        if len(found) > 2:
            raise ValueError(f"Row {k + 1} of the motif has {len(found)} colours; "
                             f"the machine knits at most 2.")
        yarns.append({"main": found[0], "contrast": found[-1]})
        if len(found) == 2:
            holes[k] = row == found[1]
    times = max(1, -(-min_rows // h))
    return np.tile(holes, (times, 1)), [dict(y) for _ in range(times) for y in yarns]
