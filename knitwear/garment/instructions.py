"""Written shaping instructions, derived from the outline of a panel only.

Every edge of the panel gives a list of events (row, stitches removed at that edge). Each event
ends up in exactly one instruction, so the text always describes the chart completely.
Rows are counted from 1 at the cast-on; an event on row N means that row N is the first row
with the new number of stitches.
"""
from __future__ import annotations

from .shape import PanelShape

CAST = 3            # from this many stitches at once: cast off / cast on
STRAIGHT = 4        # shortest unshaped stretch that gets its own line

Event = tuple[int, int]      # (row counted from 1, stitches removed at this edge; < 0 is added)


def write_instructions(shape: PanelShape) -> list[str]:
    runs = [shape.row_runs(r) for r in range(shape.rows)]
    while runs and not runs[-1]:
        runs.pop()
    if not runs:
        return ["This panel has no stitches."]
    counts = [sum(b - a for a, b in row) for row in runs]
    split = next((r for r, row in enumerate(runs) if len(row) != 1), len(runs))
    if split == 0 or any(len(row) != 2 for row in runs[split:]):
        raise ValueError(f"The outline of '{shape.title}' cannot be knitted in one piece")

    # A cardigan front has the centre line of the garment at one of its sides.
    half = "left" if shape.x0 <= 0 else "right" if shape.x0 >= shape.cols else None
    n = len(runs)
    out = ["A row number is the first row with the new number of stitches: "
           "shape first, then knit that row. Rows count from 1 at the cast-on."]
    if half:
        other = "right" if half == "left" else "left"
        out.append(f"Seen from the right side the neck edge is on the {half} and the armhole edge "
                   f"on the {other}; on the machine, with the purl side towards you, it is the "
                   "other way round.")
    out.append(f"Cast on {_st(counts[0])}.")
    welt = min(shape.welt_rows, n)
    if welt:
        out.append(f"{_rows(1, welt)}: knit the welt.")

    # 1. The whole width, up to a neck opening.
    body = [row[0] for row in runs[:split]]
    if split < n:       # the outer edges may also move on the row that divides for the neck
        body.append((runs[split][0][0], runs[split][1][1]))
    left = [(r + 1, b[0] - a[0]) for r, (a, b) in enumerate(zip(body, body[1:]), 1) if a[0] != b[0]]
    right = [(r + 1, a[1] - b[1]) for r, (a, b) in enumerate(zip(body, body[1:]), 1) if a[1] != b[1]]
    symmetric = left == right and not half
    if symmetric:
        tracks = [("each end", _before(left, split))]
    else:
        names = ("neck", "armhole") if half == "left" else ("armhole", "neck") if half else \
            ("left", "right")
        tracks = [(f"at {name} edge", _before(ev, split)) for name, ev in zip(names, (left, right))]
        if half:        # below the armhole the outer edge is the side seam
            tracks = _name_side_edge(tracks, shape.markers.get("armhole", 0))
    out += _phase(tracks, counts, welt + 1, split, "")

    # 2. The two sides of the neck.
    if split < n:
        (a, b), (c, d) = runs[split]
        sides = []
        for k, edge in enumerate((left, right)):
            outer0 = [e for e in edge if e[0] == split + 1]     # shaped on the dividing row itself
            seq = [row[k] for row in runs[split:]]
            lo = [(split + r + 1, y[0] - x[0])
                  for r, (x, y) in enumerate(zip(seq, seq[1:]), 1) if x[0] != y[0]]
            hi = [(split + r + 1, x[1] - y[1])
                  for r, (x, y) in enumerate(zip(seq, seq[1:]), 1) if x[1] != y[1]]
            outer, inner = (lo, hi) if k == 0 else (hi, lo)
            sides.append((outer0 + outer, inner, [y[1] - y[0] for y in seq]))
        alike = sides[0] == sides[1]
        each = f"{b - a} stitches on each side" if b - a == d - c else \
            f"{b - a} stitches on the left and {d - c} on the right side"
        out.append(f"Row {split + 1}: divide for the neck. Cast off the centre {_st(c - b)}, then "
                   f"finish the two sides separately; row {split + 1} has {each}.")
        jobs = [("Both sides alike, mirrored", sides[0])] if alike else \
            [("Left side, seen from the right side", sides[0]),
             ("Right side, seen from the right side", sides[1])]
        for title, (outer, inner, width) in jobs:
            out.append(f"{title}. The armhole edge and the neck edge are shaped at the same time.")
            full = [0] * split + width
            out += _phase([("at armhole edge", outer), ("at neck edge", inner)], full,
                          split + 1, n, " per side" if alike else "")
            out.append(f"Row {n} is the last row: cast off the remaining {_st(width[-1])}"
                       f"{' of each side' if alike else ''}.")
    else:
        out.append(f"Row {n} is the last row: cast off the remaining {_st(counts[-1])}.")
    return out


def _st(n: int) -> str:
    return f"{n} stitch" if n == 1 else f"{n} stitches"


def _rows(a: int, b: int) -> str:
    return f"Row {a}" if a == b else f"Rows {a}-{b}"


def _nth(n: int) -> str:
    if n == 1:
        return "every row"
    end = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"every {n}{end} row"


def _before(events: list[Event], split: int) -> list[Event]:
    return [e for e in events if e[0] <= split]


def _name_side_edge(tracks, armhole: int):
    out = []
    for name, events in tracks:
        if name == "at armhole edge":
            out.append(("at side edge", [e for e in events if e[0] <= armhole]))
            events = [e for e in events if e[0] > armhole]
        out.append((name, events))
    return out


def _phase(tracks: list[tuple[str, list[Event]]], counts: list[int], first: int, last: int,
           per: str) -> list[str]:
    """Lines for rows first..last, in the order of their first row."""
    lines: list[tuple[int, str]] = []
    for where, events in tracks:
        for seg in _segments(events):
            end = seg[-1][0]
            lines.append((seg[0][0], f"{_describe(where, seg)}. Row {end} has "
                                     f"{_st(counts[end - 1])}{per}."))
    shaped = sorted({r for _, ev in tracks for r, _ in _covered(ev)} | {first - 1, last + 1})
    for a, b in zip(shaped, shaped[1:]):
        if b - a - 1 >= STRAIGHT:
            lines.append((a + 1, f"{_rows(a + 1, b - 1)}: knit straight ({b - a - 1} rows)."))
    return [text for _, text in sorted(lines, key=lambda t: t[0])]


def _covered(events: list[Event]) -> list[tuple[int, int]]:
    """Every row inside a regular or listed group; only the rows between groups are 'straight'."""
    return [(r, 0) for seg in _segments(events) for r in range(seg[0][0], seg[-1][0] + 1)]


def _kind(delta: int) -> str:
    if delta > 0:
        return "cast off" if delta >= CAST else "decrease"
    return "cast on" if -delta >= CAST else "increase"


def _regular(seg: list[Event]) -> bool:
    step = seg[1][0] - seg[0][0] if len(seg) > 1 else 0
    return all(b[0] - a[0] == step and a[1] == b[1] for a, b in zip(seg, seg[1:]))


def _segments(events: list[Event]) -> list[list[Event]]:
    """Split into as few readable instructions as possible: a regular group costs one line, an
    irregular one a line and a list of row numbers. On equal cost the first group is longest."""
    n = len(events)
    best: list[tuple[float, int]] = [(0.0, n)] * (n + 1)
    for i in range(n - 1, -1, -1):
        choice = (float("inf"), i + 1)
        regular = True
        for j in range(i + 1, n + 1):
            if _kind(events[j - 1][1]) != _kind(events[i][1]):
                break
            if regular and j - i > 2:       # extend the check by the newest event only
                x, y, z = events[j - 3:j]
                regular = z[0] - y[0] == y[0] - x[0] and z[1] == y[1]
            elif j - i == 2:
                regular = events[i][1] == events[i + 1][1]
            cost = (1.0 if regular else 1.5 + 0.2 * (j - i)) + best[j][0]
            if cost <= choice[0] + 1e-9:
                choice = (cost, j)
        best[i] = choice
    out, i = [], 0
    while i < n:
        j = best[i][1]
        out.append(events[i:j])
        i = j
    return out


def _describe(where: str, seg: list[Event]) -> str:
    kind, amount = _kind(seg[0][1]), abs(seg[0][1])
    first, last = seg[0][0], seg[-1][0]
    if len(seg) == 1:
        text = f"Row {first}: {kind} {_st(amount)} {where}"
        if where == "each end" and kind in ("cast off", "cast on"):
            text += f" (at the beginning of rows {first} and {first + 1})"
        return text
    if _regular(seg):
        return (f"{_rows(first, last)}: {kind} {_st(amount)} {where} "
                f"{_nth(seg[1][0] - first)}, {len(seg)} times")
    parts = []
    for amount in sorted({abs(d) for _, d in seg}, reverse=True):
        rows = [r for r, d in seg if abs(d) == amount]
        parts.append(f"{_st(amount)} " + (f"{len(rows)} times, on rows " if len(rows) > 1 else
                                          "on row ") + ", ".join(map(str, rows)))
    return f"{_rows(first, last)}: {kind} {where} " + "; ".join(parts)
