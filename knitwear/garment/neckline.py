"""Neck openings. A neckline is the number of stitches missing at the neck for each row."""
from __future__ import annotations

import numpy as np

# The rounded neckline drawn by hand for Singer 4 ply raglan, size I (sheet "front_panel").
# (row of the raglan shaping, stitches open at the centre); it starts on row 75, the last
# front row is 114 and the finished opening is 43 stitches.
_DRAWN = ((75, 9), (76, 19), (77, 23), (78, 25), (79, 27), (80, 29), (81, 31), (83, 33),
          (85, 35), (89, 37), (92, 39), (96, 41), (102, 43))
_FIRST, _LAST, _OPEN = 75, 114, 43

# Same curve as (depth fraction, opening fraction) steps: at depth t the opening is the value of
# the last step at or below t. This is also the format of GarmentSpec.neck_curve.
ROUNDED_CURVE: list[list[float]] = [[(r - _FIRST) / (_LAST - _FIRST + 1), g / _OPEN] for r, g in _DRAWN]


def curve_opening(curve, depth_rows: int, stitches: float) -> np.ndarray:
    """Opening (float stitches) for each of ``depth_rows`` rows, for a stepped curve."""
    t = np.arange(depth_rows) / max(depth_rows, 1)
    pts = sorted((float(a), float(b)) for a, b in curve)
    ts = np.array([p[0] for p in pts])
    fs = np.maximum.accumulate(np.array([p[1] for p in pts]))
    idx = np.searchsorted(ts, t + 1e-9, side="right") - 1
    return np.where(idx >= 0, fs[np.clip(idx, 0, None)], 0.0) * stitches


def booklet_opening(start_row: int, centre: int, every: int, times: int, sides: int,
                    total_rows: int) -> np.ndarray:
    """Opening per armhole row (index 0 = first armhole row) as the booklet knits it.

    ``sides`` is 2 when both neck edges belong to the panel, 1 for a cardigan front.
    """
    out = np.zeros(total_rows, dtype=int)
    for r in range(start_row, total_rows):
        out[r] = centre + sides * min(times, (r - start_row) // every)
    return out
