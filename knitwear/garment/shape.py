"""PanelShape: which stitches exist in one knitted panel."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gauge import Gauge

CARD = 24       # stitches after which the punchcard repeats


@dataclass
class PanelShape:
    """Outline of one panel on the stitch grid.

    ``mask[r, c]`` is True where a stitch exists. Row 0 is the cast-on row (bottom of the
    chart) and column 0 is the leftmost stitch seen from the right side of the garment.

    Two coordinate systems are used by the design layers:
      * centimetres: x = 0 on the garment's centre line, y = 0 at the top of the welt, y up.
      * stitch index: ``i = col - origin_col``, ``j = row - welt_rows`` (integers).
    """
    name: str
    title: str
    mask: np.ndarray
    x0: float                 # column coordinate (in stitch widths) of the garment centre line
    welt_rows: int
    gauge: Gauge
    markers: dict[str, int] = field(default_factory=dict)  # welt, armhole, shoulder, top, neck
    warnings: list[str] = field(default_factory=list)

    @property
    def rows(self) -> int:
        return self.mask.shape[0]

    @property
    def cols(self) -> int:
        return self.mask.shape[1]

    @property
    def origin_col(self) -> int:
        """Column holding stitch index 0 (the centre stitch on odd widths)."""
        return int(np.floor(self.x0))

    @property
    def needle_zero(self) -> int:
        """Column boundary that lies on the middle of the needle bed.

        An odd panel cannot be centred exactly; its centre stitch hangs on needle R1. A cardigan
        front hangs as near to the middle as possible while its stitches keep their place on the
        24-stitch punchcard, so that one card fits all pieces of the garment.
        """
        if 0 < self.x0 < self.cols:
            return int(np.ceil(self.x0))
        z = self.origin_col + 1
        return z + CARD * round((self.cols / 2 - z) / CARD)

    def needle(self, col: int) -> str:
        """Needle holding a stitch, e.g. "L12". The purl side faces the knitter, so the left
        half of the chart (seen from the right side) hangs on the right half of the bed."""
        d = col - self.needle_zero
        return f"L{d + 1}" if d >= 0 else f"R{-d}"

    @property
    def width_cm(self) -> float:
        return self.cols * self.gauge.stitch_w

    @property
    def height_cm(self) -> float:
        return self.rows * self.gauge.row_h

    @property
    def body_cm(self) -> float:
        """Height above the welt."""
        return (self.rows - self.welt_rows) * self.gauge.row_h

    @property
    def stitch_count(self) -> int:
        return int(self.mask.sum())

    def cell_to_cm(self, row, col):
        """Centre of a cell (or arrays of cells) as (x, y) in cm."""
        return ((col + 0.5 - self.x0) * self.gauge.stitch_w,
                (row + 0.5 - self.welt_rows) * self.gauge.row_h)

    def cm_to_grid(self, x, y):
        """(x, y) in cm to fractional (row, col); floor() gives the cell."""
        return (y / self.gauge.row_h + self.welt_rows, x / self.gauge.stitch_w + self.x0)

    def cell_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """x of every column and y of every row, in cm."""
        x, _ = self.cell_to_cm(0, np.arange(self.cols))
        _, y = self.cell_to_cm(np.arange(self.rows), 0)
        return x, y

    def row_runs(self, row: int) -> list[tuple[int, int]]:
        """Runs of stitches in a row as [start, end) column pairs."""
        d = np.diff(np.concatenate(([0], self.mask[row].astype(np.int8), [0])))
        return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))
