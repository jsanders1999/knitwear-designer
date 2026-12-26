"""Moving, mirroring and scaling artwork."""
from __future__ import annotations

import copy
from dataclasses import replace

from ..garment.shape import PanelShape
from .model import (FairIsleLayer, ImageLayer, Layer, PanelDesign, Shape, StitchLayer,
                    VectorLayer, new_id)


def translate_shape(s: Shape, dx: float, dy: float) -> Shape:
    """A copy moved by (dx, dy) cm."""
    return replace(s, points=[(x + dx, y + dy) for x, y in s.points])


def mirror_layers(layers: list[Layer], between_stitches: bool = False) -> list[Layer]:
    """Deep copies mirrored about the garment's centre line, with new ids.

    Shapes and images are mirrored in cm (x -> -x), which is right for every panel. Layers that
    are stored in stitch indices need to know where the centre line lies: the centre of stitch i
    is (i + 0.5 - frac) stitches from it, where frac is the fractional part of PanelShape.x0.
    Panels that are symmetric have an odd width, so frac = 0.5, stitch 0 is on the centre line and
    i -> -i.

    The two fronts of a cardigan have the centre line between stitches (frac = 0), where the
    mirror image of stitch i is -1 - i; pass ``between_stitches=True`` for those.
    """
    out = []
    for layer in layers:
        m = copy.deepcopy(layer)
        m.id = new_id()
        if isinstance(m, VectorLayer):
            for s in m.shapes:
                s.points = [(-x, y) for x, y in s.points]
        elif isinstance(m, ImageLayer):
            m.x = -m.x - m.w
            m.flip = not m.flip
        elif isinstance(m, FairIsleLayer):
            # Stitch s must show motif[-s - offset]. In the reversed motif that is column
            # s + offset - 1, so the new offset is 1 - offset.
            m.motif = m.motif[:, ::-1].copy()
            m.offset = (1 - m.offset - between_stitches) % max(m.motif.shape[1], 1)
        elif isinstance(m, StitchLayer):
            m.col0 = 1 - m.col0 - m.cells.shape[1] - between_stitches
            m.cells = m.cells[:, ::-1].copy()
        out.append(m)
    return out


def mirror_in_panel(layers: list[Layer], shape: PanelShape) -> list[Layer]:
    """Mirrored copies about the middle of the panel itself. On a cardigan front that is not the
    centre line of the garment, so the artwork is moved back onto the panel afterwards."""
    between = float(shape.x0).is_integer()
    out = mirror_layers(layers, between)
    di = shape.cols - 2 * shape.origin_col - (0 if between else 1)     # stitches to the right
    dx = di * shape.gauge.stitch_w
    if di:
        for m in out:
            if isinstance(m, VectorLayer):
                m.shapes = [translate_shape(s, dx, 0) for s in m.shapes]
            elif isinstance(m, ImageLayer):
                m.x += dx
            elif isinstance(m, FairIsleLayer):
                m.offset = (m.offset + di) % max(m.motif.shape[1], 1)
            elif isinstance(m, StitchLayer):
                m.col0 += di
    return out


def scale_artwork(p: PanelDesign, sx: float, sy: float) -> None:
    """Scale shapes and images in place about the centre line at the top of the welt.

    Fair isle and hand-edited stitches are tied to stitches, not cm, and are left alone. Line
    thickness has no direction and follows the geometric mean of the two factors.
    """
    if not (sx > 0 and sy > 0):
        raise ValueError("Scale factors must be positive")
    for layer in p.layers:
        if isinstance(layer, VectorLayer):
            for s in layer.shapes:
                s.points = [(x * sx, y * sy) for x, y in s.points]
                s.thickness_cm *= (sx * sy) ** 0.5
        elif isinstance(layer, ImageLayer):
            layer.x, layer.w = layer.x * sx, layer.w * sx
            layer.y, layer.h = layer.y * sy, layer.h * sy
