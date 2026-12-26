"""What the user has chosen in the interface. Not part of the design, not undone."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..design.model import NONE


class UiState(QObject):
    colourChanged = Signal()

    def __init__(self):
        super().__init__()
        self.panel = "front"
        self.layer_id: str | None = None
        self.selection: tuple | None = None     # see tools.Select
        self.colour = 1
        self.fill = True            # closed shapes are filled with the current colour
        self.outline = NONE         # outline colour of closed shapes
        self.thickness = 1.0        # cm
        self.brush = 1              # stitches

    def stroke_colour(self) -> int:
        return self.outline

    def set_colour(self, colour_id: int):
        self.colour = colour_id
        self.colourChanged.emit()
