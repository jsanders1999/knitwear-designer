"""Gauge (stitches and rows per 10 cm) and the test swatch it is measured from."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Gauge:
    stitches: float  # per 10 cm
    rows: float      # per 10 cm

    def __post_init__(self):
        if not (self.stitches > 0 and self.rows > 0):
            raise ValueError("Gauge must be positive")

    @property
    def stitch_w(self) -> float:
        """Width of one stitch in cm."""
        return 10.0 / self.stitches

    @property
    def row_h(self) -> float:
        """Height of one row in cm."""
        return 10.0 / self.rows

    @property
    def aspect(self) -> float:
        """Stitch width divided by row height: how wide a chart cell must be drawn."""
        return self.rows / self.stitches


@dataclass
class Swatch:
    """A knitted, rested and weighed test swatch."""
    width_cm: float
    height_cm: float
    stitches: int
    rows: int
    weight_g: float = 0.0   # 0 means not weighed

    def is_valid(self) -> bool:
        return min(self.width_cm, self.height_cm, self.stitches, self.rows) > 0

    @property
    def gauge(self) -> Gauge:
        return Gauge(self.stitches / self.width_cm * 10.0, self.rows / self.height_cm * 10.0)

    @property
    def stitches_per_gram(self) -> float | None:
        if not self.is_valid() or self.weight_g <= 0:
            return None
        return self.stitches * self.rows / self.weight_g
