"""Imported pictures: safe decoding and conversion to yarn colours.

Picture files come from anywhere, so only common formats are accepted and the size is checked
before any pixels are decoded.
"""
from __future__ import annotations

import io
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .model import NONE, Colour

FORMATS = ("PNG", "JPEG", "BMP", "GIF", "TIFF", "WEBP")
MAX_FILE_BYTES = 60_000_000
MAX_PIXELS = 64_000_000
WORK_SIZE = 1600            # decoded pictures are kept at most this large, in pixels per side
_ORIENTATION = 0x0112       # EXIF tag
_UPRIGHT = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
            4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
            6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90}


# --- decoding --------------------------------------------------------------------------------

def _open(data: bytes) -> Image.Image:
    """Read the header only."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(data), formats=FORMATS)
    except Image.DecompressionBombError:
        raise ValueError("This picture is too large to import.") from None
    except Exception:
        raise ValueError("This file is not a picture that can be read "
                         "(use PNG, JPEG, BMP, GIF, TIFF or WebP).") from None
    w, h = im.size
    if w < 1 or h < 1:
        raise ValueError("This picture is empty.")
    if w * h > MAX_PIXELS:
        raise ValueError(f"This picture is too large to import ({w} x {h} pixels; the limit is "
                         f"{MAX_PIXELS // 1_000_000} million pixels).")
    return im


def _to_8bit(im: Image.Image) -> Image.Image:
    """Greyscale with more than 8 bits, which Pillow would clip instead of scale."""
    a = np.nan_to_num(np.asarray(im, np.float64))
    if im.mode == "F":
        low, high = float(a.min()), float(a.max())
        a = (a - low) / (high - low) * 255 if high > low else a * 0
    else:
        a = a / 257
    return Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8))


@lru_cache(maxsize=8)
def _decoded(data: bytes) -> Image.Image:
    """Upright RGBA picture of at most WORK_SIZE pixels per side. Treat as read-only.

    bytes objects remember their hash, so repeated lookups are cheap even for large files.
    """
    im = _open(data)
    try:
        im.draft(None, (WORK_SIZE, WORK_SIZE))          # lets JPEG skip detail while decoding
        im.load()
        turned = im.getexif().get(_ORIENTATION, 1)
        if im.mode == "F" or im.mode.startswith("I"):
            im = _to_8bit(im)
        elif im.mode not in ("L", "RGB") or "transparency" in im.info:
            im = im.convert("RGBA")
        if max(im.size) > WORK_SIZE:
            f = WORK_SIZE / max(im.size)
            im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.BOX)
        if turned in _UPRIGHT:
            im = im.transpose(_UPRIGHT[turned])
        return im.convert("RGBA")
    except Exception as e:
        raise ValueError("This picture is damaged and cannot be read.") from e


def image_size(image_bytes: bytes) -> tuple[int, int]:
    """(width, height) in pixels of the original, as displayed (after EXIF rotation)."""
    w, h = _open(image_bytes).size
    upright = _decoded(image_bytes)
    # Pillow reports some formats before and some after rotation, so compare with the result.
    return (h, w) if (w > h) != (upright.width > upright.height) and w != h else (w, h)


def image_extension(image_bytes: bytes) -> str:
    """The usual file name ending for a picture, or "" if it cannot be read."""
    try:
        return {"JPEG": ".jpg", "MPO": ".jpg", "TIFF": ".tif"}.get(f := _open(image_bytes).format, f".{f.lower()}")
    except ValueError:
        return ""


def load_image(path) -> bytes:
    """The bytes of a picture file, after checking that it can be decoded."""
    path = Path(path)
    try:
        with open(path, "rb") as f:
            data = f.read(MAX_FILE_BYTES + 1)
    except OSError as e:
        raise ValueError(f"Cannot read {path.name}: {e.strerror or e}") from e
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"{path.name} is too large to import "
                         f"(the limit is {MAX_FILE_BYTES // 1_000_000} MB).")
    try:
        _decoded(data)
    except ValueError as e:
        raise ValueError(f"{path.name}: {e}") from e
    return data


# --- colour ----------------------------------------------------------------------------------

MAX_FINE_CELLS = 1_500_000      # keeps the finer grid for thin lines small in memory
LINE_SHARE = 0.25               # part of a stitch that a line has to cover

_LINEAR = np.arange(256) / 255.0
_LINEAR = np.where(_LINEAR <= 0.04045, _LINEAR / 12.92, ((_LINEAR + 0.055) / 1.055) ** 2.4)
_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                 [0.2126729, 0.7151522, 0.0721750],
                 [0.0193339, 0.1191920, 0.9503041]])
_XYZ = _XYZ / _XYZ.sum(axis=1, keepdims=True)           # relative to the white of the screen


def _lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 sRGB (..., 3) to CIELAB (D65)."""
    t = _LINEAR[rgb] @ _XYZ.T
    f = np.where(t > 216 / 24389, np.cbrt(t), t * (24389 / 27 / 116) + 16 / 116)
    x, y, z = f[..., 0], f[..., 1], f[..., 2]
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


def _rgb(hex_: str) -> tuple[int, int, int]:
    h = hex_.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _nearest(lab: np.ndarray, palette: np.ndarray) -> np.ndarray:
    best = np.zeros(lab.shape[:-1], np.int64)
    dist = np.full(lab.shape[:-1], np.inf)
    for n, c in enumerate(palette):
        d = ((lab - c) ** 2).sum(axis=-1)
        closer = d < dist
        best[closer], dist[closer] = n, d[closer]
    return best


def _diffuse(lab: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Nearest colours with the error spread over the neighbours (Floyd-Steinberg).

    Pillow does this quickly for RGB pictures; it is given CIELAB values in their place, so that
    distances are the visible differences, as without dithering.
    """
    def pack(a):
        return np.clip(np.round(a * (2.0, 1.0, 1.0) + (0, 128, 128)), 0, 255).astype(np.uint8)
    # Lightness is doubled to use the 8 bits better, which also gives it more weight.
    pal = Image.new("P", (1, 1))
    entries = pack(palette)
    # Pillow wants 256 entries; the unused ones repeat the first colour.
    full = np.tile(entries[:1], (256, 1))
    full[:len(entries)] = entries
    pal.putpalette(full.tobytes())
    out = np.asarray(Image.fromarray(pack(lab)).quantize(
        palette=pal, dither=Image.Dither.FLOYDSTEINBERG)).astype(np.int64)
    return np.where(out < len(entries), out, 0)


@lru_cache(maxsize=32)
def _quantised(data: bytes, w: int, h: int, colours: tuple[tuple[int, str], ...],
               dither: bool, keep_lines: bool, cut_background: bool) -> np.ndarray:
    palette = _lab(np.array([_rgb(c) for _, c in colours], np.uint8))
    fine = next((k for k in (4, 3, 2) if w * h * k * k <= MAX_FINE_CELLS), 1) if keep_lines else 1
    px = np.asarray(_decoded(data).resize((w * fine, h * fine), Image.BOX))[::-1]
    lab = _lab(px[..., :3])
    # _diffuse can only tell 256 colours apart, far more than anyone knits with.
    pick = _diffuse(lab, palette) if dither and 1 < len(colours) <= 256 else _nearest(lab, palette)
    out = np.array([i for i, _ in colours], np.int16)[pick]
    out[px[..., 3] < 128] = NONE
    if fine > 1:
        out = _with_lines(out, w, h, fine)
    if cut_background:
        out = _without_background(out)
    out.flags.writeable = False
    return out


def _with_lines(cells: np.ndarray, w: int, h: int, n: int) -> np.ndarray:
    """Reduce n x n cells to one. The colour that covers most of the picture gives way to another
    colour that covers at least LINE_SHARE of the stitch, so that thin lines survive."""
    ids, count = np.unique(cells, return_counts=True)
    ids = ids[np.argsort(-count, kind="stable")]
    share = np.stack([(cells == i).reshape(h, n, w, n).mean(axis=(1, 3)) for i in ids])
    if len(ids) == 1:
        return np.full((h, w), ids[0], np.int16)
    other = share[1:].argmax(axis=0) + 1
    line = np.take_along_axis(share, other[None], 0)[0] >= LINE_SHARE
    return ids[np.where(line, other, 0)].astype(np.int16)


def _without_background(cells: np.ndarray) -> np.ndarray:
    """Remove the colour along the edge of the picture as far as it is connected to the edge."""
    from .raster import flood_region        # raster imports this module
    edge = np.concatenate((cells[0], cells[-1], cells[:, 0], cells[:, -1]))
    edge = edge[edge != NONE]
    if not len(edge):
        return cells
    ids, count = np.unique(edge, return_counts=True)
    around = np.pad(cells, 1, constant_values=ids[count.argmax()])
    out = cells.copy()
    out[flood_region(around, 0, 0)[1:-1, 1:-1]] = NONE
    return out


def quantise_cached(image_bytes: bytes, w: int, h: int, colours: list[Colour], dither: bool,
                    keep_lines: bool = False, cut_background: bool = False) -> np.ndarray:
    """Like quantise(), but returns the shared read-only array."""
    if not colours:
        return np.full((h, w), NONE, np.int16)
    return _quantised(image_bytes, w, h, tuple((c.id, c.hex) for c in colours), bool(dither),
                      bool(keep_lines), bool(cut_background))


def quantise(image_bytes: bytes, w: int, h: int, colours: list[Colour], dither: bool,
             keep_lines: bool = False, cut_background: bool = False) -> np.ndarray:
    """The picture as (h, w) colour ids, row 0 at the bottom.

    Every cell gets the colour nearest in CIELAB to the average of the picture over that cell.
    Cells that are more than half transparent become NONE, as does everything when there are no
    colours to choose from.
    """
    if w < 1 or h < 1:
        raise ValueError("The picture must be at least one stitch and one row")
    return quantise_cached(image_bytes, w, h, colours, dither, keep_lines, cut_background).copy()


def suggest_colours(image_bytes: bytes, n: int) -> list[str]:
    """Up to n colours (hex) that represent the picture, most used first."""
    if n < 1:
        return []
    im = _decoded(image_bytes)
    f = min(1.0, 160 / max(im.size))
    # Nearest: averaging would invent colours along the edges of flat areas.
    im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.NEAREST)
    px = np.asarray(im).reshape(-1, 4)
    px = px[px[:, 3] >= 128][:, :3]
    if not len(px):
        return []
    rgb, count = np.unique(px, axis=0, return_counts=True)
    if len(rgb) > n:
        lab = _lab(rgb)
        # Start from the most used colour and add the one that is worst represented so far.
        centres = lab[[int(count.argmax())]]
        for _ in range(n - 1):
            d = ((lab[:, None] - centres[None]) ** 2).sum(axis=-1).min(axis=1)
            centres = np.vstack((centres, lab[int((d * np.sqrt(count)).argmax())]))
        for _ in range(12):
            group = _nearest(lab, centres)
            size = np.bincount(group, count, n)
            for axis in range(3):
                total = np.bincount(group, count * lab[:, axis], n)
                centres[:, axis] = np.where(size > 0, total / np.maximum(size, 1), centres[:, axis])
        group = _nearest(lab, centres)
        size = np.bincount(group, count, n)
        mean = [np.bincount(group, count * rgb[:, axis], n) / np.maximum(size, 1)
                for axis in range(3)]
        rgb, count = np.round(np.column_stack(mean)).astype(int)[size > 0], size[size > 0]
    order = np.argsort(-count, kind="stable")
    return list(dict.fromkeys("#%02x%02x%02x" % tuple(rgb[k].tolist()) for k in order))
