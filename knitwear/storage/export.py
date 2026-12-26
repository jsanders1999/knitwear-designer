"""Charts and written instructions as PNG and PDF, drawn with Pillow only.

Charts are drawn with the true proportions of a stitch. A ``mirror``-ed chart shows the purl
side, which is the side that faces the knitter at a knitting machine.
"""
from __future__ import annotations

import io
import math
import os
import re
import tempfile
import unicodedata
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..design.model import NONE, Design
from ..garment.engine import KEEP_SIZE, NECKLINES
from ..garment.instructions import write_instructions
from ..garment.shape import PanelShape
from ..yarn.estimate import estimate, neckbands

INK = (35, 35, 40)
GREY = (110, 110, 118)
FAINT = (222, 222, 226)
WELT = (196, 30, 40)
OVERLAP = (30, 95, 190)
UNKNOWN = (200, 200, 200)       # a colour id that is not in the palette
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ23456789"

DPI = 200
PAGE = (1654, 2339)             # A4
MARGIN = 80
CELL = 14.0                     # smallest side of a chart cell on paper: 1.8 mm
MAX_CELL = 24.0
OVERLAP_CELLS = 4


# ------------------------------------------------------------------------------------- text

@lru_cache(maxsize=None)
def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:           # Pillow before 10.1 only has a small bitmap font
        return ImageFont.load_default()


@lru_cache(maxsize=4096)
def _has_glyph(ch: str) -> bool:
    if " " <= ch <= "~":
        return True
    try:
        f = _font(24)
        a, b = f.getmask(ch), f.getmask("\uffff")
        return (a.size, bytes(a)) != (b.size, bytes(b))
    except (UnicodeError, OSError, ValueError):
        return False


_PLAIN = {"ß": "ss", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ø": "o", "Ø": "O", "ł": "l",
          "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "Ð": "D", "þ": "th", "Þ": "Th", "ı": "i",
          "–": "-", "—": "-", "×": "x", "‘": "'", "’": "'", "“": '"', "”": '"'}


def _clean(text) -> str:
    """The font that comes with Pillow has no accented letters: é becomes e, and signs without
    any plain form become a question mark."""
    out = []
    for ch in re.sub(r"\s+", " ", str(text)).strip():
        if _has_glyph(ch):
            out.append(ch)
        elif ch in _PLAIN:
            out.append(_PLAIN[ch])
        elif unicodedata.category(ch)[0] != "C" and not unicodedata.combining(ch):
            base = "".join(c for c in unicodedata.normalize("NFKD", ch) if _has_glyph(c))
            out.append(base or "?")
    return "".join(out)


@lru_cache(maxsize=20000)
def _width(text: str, font) -> int:
    return math.ceil(font.getlength(text))


@lru_cache(maxsize=20000)
def _fit(text: str, font, width: float) -> str:
    text = _clean(text)
    if _width(text, font) <= width:
        return text
    return text[:_most(text, font, width, "...")].rstrip() + "..."


def _most(text: str, font, width: float, end: str = "") -> int:
    """How many leading characters fit in ``width``."""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _width(text[:mid] + end, font) <= width:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _wrap(text: str, font, width: float) -> list[str]:
    lines, line = [], ""
    for word in _clean(text).split(" "):
        while _width(word, font) > width and len(word) > 1:     # one endless word
            n = max(1, _most(word, font, width))
            if line:
                lines.append(line)
                line = ""
            lines.append(word[:n])
            word = word[n:]
        trial = f"{line} {word}".strip()
        if line and _width(trial, font) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line]


# ---------------------------------------------------------------------------------- colours

@dataclass
class _Entry:
    rgb: tuple[int, int, int]
    letter: str         # "" for the colour that is left blank in charts
    name: str
    yarn: str


def _rgb(hex_: str) -> tuple[int, int, int]:
    try:
        return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5)) if len(hex_) == 7 else UNKNOWN
    except ValueError:
        return UNKNOWN


def _counts(rasters) -> dict[int, int]:
    out: dict[int, int] = {}
    for a in rasters:
        for c, n in zip(*(x.tolist() for x in np.unique(a[a != NONE], return_counts=True))):
            out[c] = out.get(c, 0) + n
    return out


def _palette(design: Design, counts: dict[int, int]) -> dict[int, _Entry]:
    """Every palette colour, plus ids that only occur in the charts. The most used colour gets no
    letter, which keeps the charts calm."""
    blank = max(counts, key=lambda c: (counts[c], -c), default=None)
    ids = [c.id for c in design.colours]
    ids += sorted(set(counts) - set(ids))
    letters = iter(LETTERS)
    out = {}
    for cid in ids:
        if cid in out:
            continue
        c = design.colour(cid)
        yarn = design.yarn(c.yarn_id) if c else None
        letter = "" if cid == blank or cid not in counts else next(letters, "")
        out[cid] = _Entry(_rgb(c.hex) if c else UNKNOWN, letter,
                          (c.name if c else "") or f"Colour {cid}", yarn.name if yarn else "")
    return out


def _is_light(rgb) -> bool:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 115


# ------------------------------------------------------------------------------------ charts

class _View:
    """A panel as it is printed: flipped left to right when mirrored."""

    def __init__(self, shape: PanelShape, colours: np.ndarray, mirror: bool):
        step = -1 if mirror else 1
        self.mask = shape.mask[:, ::step]
        self.colours = np.where(self.mask, colours[:, ::step], NONE)
        self.rows, self.cols = self.mask.shape
        self.x0 = self.cols - shape.x0 if mirror else shape.x0
        self.shape = shape
        self.mirror = mirror
        self.zero = self.cols - shape.needle_zero if mirror else shape.needle_zero

    def number(self, col: int) -> int:
        """Needle number, counted outward from the middle of the needle bed."""
        return int(self.needle(col)[1:])

    def needle(self, col: int) -> str:
        return self.shape.needle(self.cols - 1 - col if self.mirror else col)

    def heavy_cols(self, c0: int, c1: int) -> np.ndarray:
        """Column boundaries c0..c1 with ten stitches between them, from the middle."""
        b = np.arange(c0, c1 + 1)
        return b[(b - self.zero) % 10 == 0]


def _draw_cells(v: _View, r0: int, r1: int, c0: int, c1: int, cw: float, ch: float,
                palette: dict[int, _Entry], letters: bool, grid: bool,
                pale: np.ndarray | None = None) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """Cells of rows r0..r1-1 and columns c0..c1-1. Also returns the pixel position of column
    boundary c0 + i and of row boundary r0 + j. ``pale`` cells are lightened."""
    xs = np.round(np.arange(c1 - c0 + 1) * cw).astype(int)
    n = r1 - r0
    ys = np.round(np.arange(n + 1) * ch).astype(int)        # from the top
    w, h = int(xs[-1]), int(ys[-1])
    ci = np.repeat(np.arange(c1 - c0), np.diff(xs))
    ri = np.repeat(np.arange(n), np.diff(ys))

    cells = v.colours[r0:r1, c0:c1][::-1]
    mask = v.mask[r0:r1, c0:c1][::-1]
    rgb = np.full(cells.shape + (3,), 255.0)
    for cid in np.unique(cells[mask]).tolist():
        rgb[mask & (cells == cid)] = palette[cid].rgb if cid in palette else UNKNOWN
    if pale is not None:
        rgb[pale[::-1]] = rgb[pale[::-1]] * 0.55 + 255 * 0.45
    light = (rgb @ (0.299, 0.587, 0.114)) > 115
    toward = np.where(light[..., None], 0.0, 255.0)
    img = rgb.astype(np.uint8)[ri][:, ci]

    lines = min(cw, ch) >= 4
    if grid:
        if lines:
            thin = (rgb * 0.72 + toward * 0.28)
            thin[~mask] = 255
            thin = thin.astype(np.uint8)
            img[ys[:-1]] = thin[:, ci]
            img[:, xs[:-1]] = thin[ri]
        strength = 0.65 if lines else 0.4
        strong = rgb * (1 - strength) + toward * strength
        strong[~mask] = FAINT
        strong = strong.astype(np.uint8)
        thick = max(1, round(min(cw, ch) / 7))
        for b in v.heavy_cols(c0, c1) - c0:
            for k in range(thick):
                x = xs[b] - thick // 2 + k
                if 0 <= x < w:
                    img[:, x] = strong[ri, ci[x]]
        for r in range(-(-r0 // 10) * 10, r1 + 1, 10):
            for k in range(thick):
                y = ys[r1 - r] - thick // 2 + k
                if 0 <= y < h:
                    img[y] = strong[ri[y], ci]

    # Outline: along every stitch without a neighbour, also at the edge of this part of the chart.
    full = np.pad(v.mask, 1)
    part = lambda dr, dc: full[r0 + 1 + dr:r1 + 1 + dr, c0 + 1 + dc:c1 + 1 + dc][::-1]
    t = 1 if min(cw, ch) < 5 else 2
    px, py = np.arange(w), np.arange(h)
    for edge, near in ((mask & ~part(0, -1), (px - xs[ci] < t)[None, :]),
                       (mask & ~part(0, 1), (xs[ci + 1] - px <= t)[None, :]),
                       (mask & ~part(1, 0), (py - ys[ri] < t)[:, None]),
                       (mask & ~part(-1, 0), (ys[ri + 1] - py <= t)[:, None])):
        if near.shape[0] == 1:
            sel = np.flatnonzero(near[0])
            sub = img[:, sel]
            sub[edge[ri][:, ci[sel]]] = INK
            img[:, sel] = sub
        else:
            sel = np.flatnonzero(near[:, 0])
            sub = img[sel]
            sub[edge[ri[sel]][:, ci]] = INK
            img[sel] = sub

    im = Image.fromarray(img)
    if letters:
        size = max(8, round(min(ch * 0.85, cw * 0.95)))
        for cid in np.unique(cells[mask]).tolist():
            e = palette.get(cid)
            if not e or not e.letter:
                continue
            bw, bh = int(cw) + 1, int(ch) + 1
            stamp = Image.new("L", (bw, bh))
            ImageDraw.Draw(stamp).text((bw / 2, bh / 2), e.letter, 255, _font(size), anchor="mm")
            for shade in (True, False):
                ink = Image.new("RGB", stamp.size, (20, 20, 20) if shade else (255, 255, 255))
                for r, c in np.argwhere(mask & (cells == cid) & (light == shade)).tolist():
                    im.paste(ink, (int(xs[c]), int(ys[r])), stamp)
    return im, xs, ys[::-1]


def _step(cell: float, room: float) -> int:
    return next((s for s in (5, 10, 20, 50, 100, 200) if s * cell >= room), 500)


def _spread(wanted, room: float) -> list:
    """Keep (position, label) pairs, given in order of importance, that do not collide."""
    out = []
    for p, label in wanted:
        if all(abs(p - q) >= room for q, _ in out):
            out.append((p, label))
    return out


def _dashed(d: ImageDraw.ImageDraw, x0, y0, x1, y1, colour, width=2, dash=12):
    length = max(abs(x1 - x0), abs(y1 - y0), 1)
    for a in range(0, int(length), dash * 2):
        b = min(a + dash, length)
        d.line([(x0 + (x1 - x0) * a / length, y0 + (y1 - y0) * a / length),
                (x0 + (x1 - x0) * b / length, y0 + (y1 - y0) * b / length)], colour, width)


def _axis_size(v: _View, fs: int) -> tuple[int, int, int]:
    """Space left, right, and above/below the cells for numbers and labels."""
    f = _font(fs)
    num = _width(str(max(v.rows, 100)), f) + 12
    marks = max((_width(t, f) for t, _ in _markers(v)), default=0)
    return num, num + marks + 10, fs + 14


def _markers(v: _View) -> list[tuple[str, int]]:
    m = v.shape.markers
    out = [("welt", v.shape.welt_rows)] if 0 < v.shape.welt_rows < v.rows else []
    return out + [(k, m[k]) for k in ("armhole", "neck", "shoulder") if 0 < m.get(k, 0) < v.rows]


def _framed(v: _View, r0, r1, c0, c1, cw, ch, palette, *, fs: int, letters: bool, grid=True,
            pale=None) -> tuple[Image.Image, tuple[int, int], np.ndarray, np.ndarray]:
    """Cells with row numbers, stitch numbers and markers around them, the position of the cells
    in the picture, and the pixel positions of the boundaries within the cells."""
    cells, xs, ys = _draw_cells(v, r0, r1, c0, c1, cw, ch, palette, letters, grid, pale)
    left, right, side = _axis_size(v, fs)
    im = Image.new("RGB", (left + cells.width + right, cells.height + 2 * side), "white")
    im.paste(cells, (left, side))
    d = ImageDraw.Draw(im)
    f = _font(fs)
    x1, y1 = left + cells.width, side + cells.height

    # Row numbers: multiples first, then the ends when there is room for them.
    step = _step(ch, fs * 1.5)
    rows = [r for r in range(r0, r1) if (r + 1) % step == 0] + [r0, r1 - 1]
    for y, text in _spread([(side + (ys[r - r0] + ys[r - r0 + 1]) / 2, str(r + 1)) for r in rows],
                           fs * 1.15):
        d.line([(left - 5, y), (left - 1, y)], GREY)
        d.line([(x1 + 1, y), (x1 + 5, y)], GREY)
        d.text((left - 8, y), text, INK, f, anchor="rm")
        d.text((x1 + 8, y), text, INK, f, anchor="lm")

    # Needle numbers, counted from the middle of the bed.
    room = _width("L000", f) * 1.3
    step = _step(cw, room)
    mid = lambda c: left + (xs[c - c0] + xs[c - c0 + 1]) / 2
    wanted = []
    if c0 < v.zero < c1:
        wanted.append((left + xs[v.zero - c0], "0"))
    wanted += [(mid(c), v.needle(c)) for c in range(c0, c1) if v.number(c) % step == 0]
    wanted += [(mid(c), v.needle(c)) for c in (c0, c1 - 1)]
    for x, text in _spread(wanted, room):
        d.line([(x, side - 5), (x, side - 1)], GREY)
        d.line([(x, y1 + 1), (x, y1 + 5)], GREY)
        d.text((x, side - 8), text, INK, f, anchor="ms")
        d.text((x, y1 + 8), text, INK, f, anchor="mt")

    # Markers sit on the boundary below their first row.
    last_y = None
    for name, b in sorted(_markers(v), key=lambda m: m[1]):
        if not r0 < b < r1 and not (b == r0 and r0 > 0):
            continue
        y = side + int(ys[b - r0])
        colour = WELT if name == "welt" else GREY
        if name == "welt":
            _dashed(d, left - 5, y, x1 + 5, y, colour, 3 if ch >= 5 else 2)
        _dashed(d, x1 + left - 2, y, im.width - 2, y, colour, 1, 5)      # beyond the row numbers
        ty = y - 3 if last_y is None else min(y - 3, last_y - fs)
        d.text((im.width - 2, ty), name, colour, f, anchor="rs")
        last_y = ty
    return im, (left, side), xs, ys


def _side_text(mirror: bool) -> str:
    return ("Shown from the purl side, as the knitting faces you on the machine (mirrored)" if mirror
            else "Shown from the right side (knit side), as worn")


def _legend(d: ImageDraw.ImageDraw, x: int, y: int, width: int, entries: list[tuple[_Entry, str]],
            fs: int, draw=True) -> int:
    """Swatches with letter, name and a text, in columns. Returns the y below them."""
    f = _font(fs)
    box, gap = round(fs * 1.5), round(fs * 1.5)
    texts = []
    for e, info in entries:
        name = f"{e.name} ({e.yarn})" if e.yarn else e.name
        name = _fit(name, f, max(width - box - 12 - _width(info, f) - fs, 3 * fs))
        texts.append(f"{name}: {info}" if info else name)
    if not texts:
        return y
    col = min(width, box + 10 + max(_width(t, f) for t in texts) + gap)
    n = max(1, (width + gap) // col)
    line = box + round(fs * 0.5)
    for i, ((e, _), text) in enumerate(zip(entries, texts)):
        px, py = x + i % n * col, y + i // n * line
        if draw:
            d.rectangle([px, py, px + box, py + box], e.rgb, INK)
            if e.letter:
                d.text((px + box / 2 + 0.5, py + box / 2), e.letter,
                       (20, 20, 20) if _is_light(e.rgb) else "white", f, anchor="mm")
            d.text((px + box + 10, py + box / 2), text, INK, f, anchor="lm")
    return y + -(-len(texts) // n) * line


def _legend_for(entries, width: int, room: int, sizes) -> tuple[list, int, int]:
    """Entries, font size and height of a legend that fits in ``room``: smaller letters first, and
    if that is not enough the last colours are left to the list on the cover page."""
    for fs in sizes:
        h = _legend(None, 0, 0, width, entries, fs, draw=False)
        if h <= room:
            return entries, fs, h
    more = _Entry((255, 255, 255), "", "More colours: see the list at the start", "")
    n = len(entries)
    while n and _legend(None, 0, 0, width, entries[:n] + [(more, "")], fs, draw=False) > room:
        n -= 1
    short = entries[:n] + [(more, "")]
    return short, fs, _legend(None, 0, 0, width, short, fs, draw=False)


def _legend_entries(palette, counts) -> list[tuple[_Entry, str]]:
    return [(e, f"{counts[c]} stitches") for c, e in palette.items() if counts.get(c)]


def chart_image(design: Design, panel, shape: PanelShape, colours: np.ndarray, *, cell=10,
                mirror=False, grid=True) -> Image.Image:
    """The whole chart of one panel with numbers and a colour legend.

    ``cell`` is the height of a row in pixels; stitches are ``cell * gauge.aspect`` wide.
    ``panel`` is the panel's name or PanelDesign; everything drawn comes from the other arguments.
    Colour letters are printed in the stitches when the cells are large enough (14 pixels).
    """
    v = _View(shape, colours, mirror)
    counts = _counts([v.colours])
    palette = _palette(design, counts)
    cw, ch = cell * shape.gauge.aspect, float(cell)
    letters = min(cw, ch) >= 14
    if not letters:
        for e in palette.values():
            e.letter = ""
    fs = min(24, max(13, round(cell * 1.2)))
    chart, *_ = _framed(v, 0, v.rows, 0, v.cols, cw, ch, palette, fs=fs, letters=letters, grid=grid)

    pad, big = 16, round(fs * 1.5)
    width = max(chart.width, 460)
    f = _font(fs)
    info = [_side_text(mirror),
            f"{v.cols} stitches wide, {v.rows} rows, {shape.width_cm:.1f} x {shape.height_cm:.1f} cm"
            f" (gauge {shape.gauge.stitches:.4g} x {shape.gauge.rows:.4g} per 10 cm)"]
    lines = [l for t in info for l in _wrap(t, f, width)]
    top = pad + round(big * 1.4) + len(lines) * round(fs * 1.35) + 8
    entries = _legend_entries(palette, counts)
    bottom = _legend(None, 0, 0, width, entries, fs, draw=False)
    im = Image.new("RGB", (width + 2 * pad, top + chart.height + 10 + bottom + pad), "white")
    d = ImageDraw.Draw(im)
    d.text((pad, pad), _fit(f"{design.name}: {shape.title}", _font(big), width), INK, _font(big), anchor="lt")
    for i, l in enumerate(lines):
        d.text((pad, pad + round(big * 1.4) + i * round(fs * 1.35)), l, GREY, f, anchor="lt")
    im.paste(chart, (pad + (width - chart.width) // 2, top))
    _legend(d, pad, top + chart.height + 10, width, entries, fs)
    return im


def export_png(design: Design, panel, shape: PanelShape, colours: np.ndarray, path, *, cell=10,
               mirror=False, grid=True) -> None:
    b = io.BytesIO()
    chart_image(design, panel, shape, colours, cell=cell, mirror=mirror, grid=grid).save(b, "PNG")
    _write(path, b.getvalue())


def _write(path, data: bytes) -> None:
    """Replace the file only when the new one is complete."""
    path = os.path.realpath(path)
    if os.path.exists(path) and not os.path.isfile(path):
        raise OSError(f"{path} is not a file")
    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


# -------------------------------------------------------------------------------- punchcard

def export_punchcard_png(card, path, names: dict[int, str] | None = None, title: str = "",
                         start_row: int | None = None) -> None:
    """``card`` is the boolean array of fairisle.punchcard(), or that function's whole result, in
    which case the yarn for the holes and for the rest is printed next to the rows. ``names`` are
    the colour names, ``start_row`` is the chart row (from 1) that card row 1 knits."""
    holes, yarns = card if isinstance(card, tuple) else (card, None)
    holes = np.asarray(holes, bool)
    rows, cols = holes.shape
    s, fs, pad = 26, 16, 24
    f, small = _font(fs), _font(13)
    left, top = pad + 40, pad + 74
    names = names or {}
    called = lambda cid: _clean(names.get(cid, f"colour {cid}"))
    left_needles = ", ".join(f"L{n}" for n in range(1, 101, cols))
    right_needles = ", ".join(f"R{n}" for n in range(cols, 101, cols))
    notes = [f"{cols} stitches x {rows} rows. Black circles are punched.",
             "Row 1 is the first pattern row" + (f": row {start_row} of the chart." if start_row else "."),
             "Columns run as on the chart seen from the right side of the knitting. Column 1 belongs to "
             f"needles {left_needles} and {right_needles}, for every piece hung on the needles in its chart.",
             "Knit a small test first to see which way round your machine reads the card."]
    text = [l for t in notes for l in _wrap(t, f, max(cols * s + 80, 420))]
    extra = 0
    labels = []
    if yarns:
        for r, y in enumerate(yarns):
            if r == 0 or y != yarns[r - 1]:
                same = next((k for k in range(r, rows) if yarns[k] != y), rows)
                at = f"row {r + 1}" if same == r + 1 else f"rows {r + 1}-{same}"
                labels.append((r, f"{at}: {called(y['main'])} only" if y["main"] == y["contrast"] else
                               f"{at}: holes {called(y['contrast'])}, rest {called(y['main'])}"))
        extra = max(_width(t, small) for _, t in labels) + 12
    width = max(left + cols * s + 44 + extra + pad, max(_width(l, f) for l in text) + 2 * pad)
    im = Image.new("RGB", (width, top + rows * s + 40 + len(text) * 22 + pad), "white")
    d = ImageDraw.Draw(im)
    d.text((pad, pad), _fit(f"Punchcard: {title}" if title else "Punchcard", _font(26), width - 2 * pad), INK, _font(26), anchor="lt")
    x1, y1 = left + cols * s, top + rows * s
    d.rectangle([left, top, x1, y1], (250, 246, 232), INK, 2)
    for c in range(1, cols):
        d.line([(left + c * s, top), (left + c * s, y1)], GREY if c % 6 == 0 else FAINT)
    for r in range(1, rows):
        d.line([(left, y1 - r * s), (x1, y1 - r * s)], GREY if r % 10 == 0 else FAINT,
               2 if r % 10 == 0 else 1)
    for c in range(cols):
        x = left + (c + 0.5) * s
        d.text((x, top - 8), str(c + 1), INK, small, anchor="ms")
        d.text((x, y1 + 8), str(c + 1), INK, small, anchor="mt")
    big = Image.new("L", (s * 4, s * 4))         # holes are pasted from one smooth stamp
    ImageDraw.Draw(big).ellipse([14, 14, s * 4 - 15, s * 4 - 15], 255)
    stamp = big.resize((s, s), Image.LANCZOS)
    for r in range(rows):
        y = y1 - (r + 1) * s
        d.text((left - 8, y + s / 2), str(r + 1), INK, small, anchor="rm")
        d.text((x1 + 8, y + s / 2), str(r + 1), INK, small, anchor="lm")
        for c in np.flatnonzero(holes[r]).tolist():
            im.paste(INK, (left + c * s, y), stamp)
    for r, t in labels:
        d.text((x1 + 40, y1 - (r + 0.5) * s), t, INK, small, anchor="lm")
    for i, l in enumerate(text):
        d.text((pad, y1 + 40 + i * 22), l, INK, f, anchor="lt")
    b = io.BytesIO()
    im.save(b, "PNG")
    _write(path, b.getvalue())


# -------------------------------------------------------------------------------------- PDF

class _Pdf:
    """Pages of pictures. Pillow's own PDF writer would store them as JPEG, which smears the thin
    lines of a chart; here they are stored losslessly."""

    def __init__(self, title: str):
        self.title = title
        self.pages: list[tuple[int, int, bytes]] = []

    def add(self, im: Image.Image) -> None:
        self.pages.append((*im.size, zlib.compress(im.convert("RGB").tobytes(), 4)))

    def data(self) -> bytes:
        kids = " ".join(f"{4 + 3 * i} 0 R" for i in range(len(self.pages)))
        title = ("\ufeff" + self.title).encode("utf-16-be", "replace").hex()
        objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
                f"<< /Type /Pages /Kids [{kids}] /Count {len(self.pages)} >>".encode(),
                f"<< /Title <{title}> /Producer (Knitwear designer) >>".encode()]
        for i, (w, h, px) in enumerate(self.pages):
            pw, ph = w * 72 / DPI, h * 72 / DPI
            draw = f"q {pw:.3f} 0 0 {ph:.3f} 0 0 cm /I Do Q".encode()
            n = 4 + 3 * i
            objs += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.3f} {ph:.3f}] /Contents {n + 1} 0 R "
                     f"/Resources << /XObject << /I {n + 2} 0 R >> >> >>".encode(),
                     b"<< /Length %d >>\nstream\n%s\nendstream" % (len(draw), draw),
                     b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB "
                     b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream"
                     % (w, h, len(px), px)]
        out = io.BytesIO()
        out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        at = []
        for n, o in enumerate(objs, 1):
            at.append(out.tell())
            out.write(b"%d 0 obj\n%s\nendobj\n" % (n, o))
        xref = out.tell()
        out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
        out.write(b"".join(b"%010d 00000 n \n" % a for a in at))
        out.write(b"trailer\n<< /Size %d /Root 1 0 R /Info 3 0 R >>\nstartxref\n%d\n%%%%EOF\n"
                  % (len(objs) + 1, xref))
        return out.getvalue()


class _Book:
    """Adds numbered pages with the design's name and a page label to the PDF."""
    TOP = MARGIN + 74
    BOTTOM = PAGE[1] - MARGIN - 40
    WIDTH = PAGE[0] - 2 * MARGIN

    def __init__(self, design: Design, mirror: bool):
        self.design, self.mirror = design, mirror
        self.pdf = _Pdf(design.name)
        self.im: Image.Image | None = None

    def start(self, label: str) -> ImageDraw.ImageDraw:
        self.finish()
        self.label = label
        self.im = Image.new("RGB", PAGE, "white")
        self.d = d = ImageDraw.Draw(self.im)
        big = _font(36)
        w = _width(label, big)
        d.text((PAGE[0] - MARGIN, MARGIN), label, INK, big, anchor="rt")
        d.text((MARGIN, MARGIN + 6), _fit(self.design.name, _font(28), self.WIDTH - w - 60), GREY,
               _font(28), anchor="lt")
        d.line([(MARGIN, MARGIN + 50), (PAGE[0] - MARGIN, MARGIN + 50)], FAINT, 2)
        y = PAGE[1] - MARGIN
        d.text((MARGIN, y), _side_text(self.mirror), GREY, _font(22), anchor="ls")
        d.text((PAGE[0] - MARGIN, y), f"Page {len(self.pdf.pages) + 1}", GREY, _font(22), anchor="rs")
        self.y = self.TOP
        return d

    def finish(self) -> None:
        if self.im is not None:
            self.pdf.add(self.im)
            self.im = None

    # Flowing text: goes on to a new page with the same label when the page is full.

    def need(self, height: int) -> None:
        if self.y + height > self.BOTTOM:
            self.start(self.label)

    def heading(self, text: str) -> None:
        self.need(150)
        self.y += 22 if self.y > self.TOP else 0
        self.d.text((MARGIN, self.y), _fit(text, _font(34), self.WIDTH), INK, _font(34), anchor="lt")
        self.y += 54

    def text(self, text: str, indent: int = 0, fs: int = 28, bullet: str = "", colour=INK) -> None:
        f = _font(fs)
        for i, line in enumerate(_wrap(text, f, self.WIDTH - indent)):
            self.need(round(fs * 1.45))
            if bullet and i == 0:
                self.d.text((MARGIN, self.y), bullet, GREY, f, anchor="lt")
            self.d.text((MARGIN + indent, self.y), line, colour, f, anchor="lt")
            self.y += round(fs * 1.45)
        self.y += round(fs * 0.3)

    def pair(self, key: str, value: str) -> None:
        self.text(value, 330, bullet=key)

    def table(self, rows: list[list[str]], widths: list[int], swatches=None) -> None:
        """First row is the header. ``swatches`` holds an _Entry for each further row."""
        f = _font(26)
        for i, row in enumerate(rows):
            self.need(46)
            x = MARGIN
            if swatches:
                if i:
                    e = swatches[i - 1]
                    self.d.rectangle([x, self.y, x + 36, self.y + 36], e.rgb, INK)
                    self.d.text((x + 18.5, self.y + 18), e.letter,
                                (20, 20, 20) if _is_light(e.rgb) else "white", f, anchor="mm")
                x += 56
            for k, (cell, w) in enumerate(zip(row, widths)):
                text = _fit(cell, f, w - 16)
                at = (x, self.y + 18) if k == 0 or (swatches and k == 1) else (x + w - 16, self.y + 18)
                self.d.text(at, text, INK if i else GREY, f, anchor="lm" if at[0] == x else "rm")
                x += w
            self.y += 46


def export_pdf(design: Design, shapes: dict[str, PanelShape], rasters: dict[str, np.ndarray], path,
               *, mirror=False) -> None:
    """A4: a cover page, and for every panel an overview, the shaping and the chart in parts."""
    views = {n: _View(s, rasters[n], mirror) for n, s in shapes.items()}
    palette = _palette(design, _counts(v.colours for v in views.values()))
    book = _Book(design, mirror)
    _cover(book, shapes, rasters, palette)
    for name, v in views.items():
        counts = _counts([v.colours])
        _overview(book, v, palette, counts)
        _shaping(book, v)
        _tiles(book, v, palette, counts)
    book.finish()
    _write(path, book.pdf.data())


def _cover(book: _Book, shapes, rasters, palette) -> None:
    design = book.design
    g, t = design.garment, design.template()
    d = book.start("Knitting pattern")
    for line in _wrap(design.name, _font(64), book.WIDTH)[:3]:
        d.text((MARGIN, book.y + 20), line, INK, _font(64), anchor="lt")
        book.y += 84
    book.y += 40
    book.heading("Garment")
    book.pair("Pattern", t.name)
    book.pair("Model", f"{g.garment.capitalize()}, {g.sleeve} {t.construction.replace('_', '-')} sleeves")
    book.pair("Size", g.size)
    polo = " with polo collar" if g.polo and g.garment == "jumper" and g.neckline != "v" else ""
    book.pair("Neckline", NECKLINES.get(g.neckline, g.neckline) + polo)
    book.pair("Welt", "Rib" if g.welt == "rib" else "Hem (stocking stitch, folded)")
    adjust = [f"{n} {x:+g} cm" for n, x in (("body length", g.body_adjust_cm), ("sleeve length", g.sleeve_adjust_cm),
                                            ("neck depth", g.neck_depth_adjust_cm),
                                            ("neck width", g.neck_width_adjust_cm)) if x]
    if adjust:
        book.pair("Adjusted", ", ".join(adjust))
    bands = neckbands(design)
    if bands:
        book.pair("Neckband" if g.garment == "jumper" else "Bands",
                  " + ".join(f"{st} stitches x {n} rows" for st, n in bands) + " (check against your own neck edge)")
    gauge = next(iter(shapes.values())).gauge if shapes else design.gauge()
    yarn = design.yarn(design.gauge_yarn_id)
    source = f"test swatch of {yarn.name}" if yarn and yarn.swatch and yarn.swatch.is_valid() else "as in the booklet"
    book.pair("Gauge", f"{gauge.stitches:.4g} stitches x {gauge.rows:.4g} rows per 10 cm ({source})")
    book.pair("Sizing", "Stitches recalculated to keep the booklet's measurements" if g.scaling == KEEP_SIZE
              else "Stitch and row numbers of the booklet")

    book.heading("Panels")
    book.table([["Panel", "Stitches", "Rows", "Width", "Height"]] +
               [[s.title, str(s.cols), str(s.rows), f"{s.width_cm:.1f} cm", f"{s.height_cm:.1f} cm"]
                for s in shapes.values()], [420, 200, 200, 220, 220])
    wide = [s.title for s in shapes.values() if s.cols > design.machine.needles]
    if wide:
        book.y += 10
        book.text(f"Too wide for {design.machine.needles} needles ({design.machine.name}): {', '.join(wide)}.",
                  colour=WELT)
    for s in shapes.values():
        for w in s.warnings:
            book.text(f"{s.title}: {w}", colour=WELT)

    book.heading("Colours")
    usage = [u for u in estimate(design, shapes, rasters) if u.stitches]
    book.table([["Colour", "Yarn", "Stitches", "Yarn needed"]] +
               [[palette[u.colour_id].name if u.colour_id in palette else f"Colour {u.colour_id}",
                 palette[u.colour_id].yarn if u.colour_id in palette else "", str(u.stitches),
                 "no weighed swatch" if u.grams is None else f"{math.ceil(u.grams)} g"] for u in usage],
               [450, 450, 220, 300],
               [palette.get(u.colour_id) or _Entry(UNKNOWN, "", "", "") for u in usage])
    book.y += 12
    book.text(f"Stitches include the neckband; the yarn includes {design.waste_percent:g}% for waste. "
              "Letters are printed in the stitches of the charts; the most used colour has none.",
              fs=24, colour=GREY)
    if design.notes.strip():
        book.heading("Notes")
        for par in design.notes.splitlines():
            if par.strip():
                book.text(par)


def _overview(book: _Book, v: _View, palette, counts) -> None:
    s = v.shape
    d = book.start(f"{s.title}: overview")
    d.text((MARGIN, book.y), f"{v.cols} stitches, {v.rows} rows, {s.width_cm:.1f} x {s.height_cm:.1f} cm",
           INK, _font(26), anchor="lt")
    top = book.y + 44
    entries, fs, room = _legend_for(_legend_entries(palette, counts), book.WIDTH, 560, (24, 20, 18))
    left, right, side = _axis_size(v, 20)
    aspect = s.gauge.aspect
    ch = min((book.BOTTOM - room - 16 - top - 2 * side) / v.rows,
             (book.WIDTH - left - right) / (v.cols * aspect), 40)
    chart, *_ = _framed(v, 0, v.rows, 0, v.cols, ch * aspect, ch, palette, fs=20, letters=False)
    book.im.paste(chart, (MARGIN + (book.WIDTH - chart.width) // 2, top))
    _legend(d, MARGIN, top + chart.height + 16, book.WIDTH, entries, fs)


def _shaping(book: _Book, v: _View) -> None:
    book.start(f"{v.shape.title}: shaping")
    for i, line in enumerate(write_instructions(v.shape), 1):
        book.text(line, 60, bullet=f"{i}.")
        book.y += 8


def _parts(n: int, k: int) -> list[tuple[int, int]]:
    """Overlapping stretches of at most k of n cells, of nearly equal length."""
    if n <= k:
        return [(0, n)]
    m = -(-(n - OVERLAP_CELLS) // (k - OVERLAP_CELLS))
    step = (n - OVERLAP_CELLS) / m
    cuts = [round(i * step) for i in range(m + 1)]
    return [(a, b + OVERLAP_CELLS) for a, b in zip(cuts, cuts[1:])]


def _tiles(book: _Book, v: _View, palette, counts) -> None:
    fs = 20
    aspect = v.shape.gauge.aspect
    # Names only, and cut short: the overview has the full names, the yarns and the stitch counts.
    names = [(_Entry(e.rgb, e.letter, _fit(e.name, _font(fs), 330), ""), "")
             for e, _ in _legend_entries(palette, counts)]
    entries, legend_fs, legend = _legend_for(names, book.WIDTH, 400, (22, 20, 18))
    left, right, side = _axis_size(v, fs)
    edge = 30                               # for "continues on"
    head = 130                              # small map of the parts
    top = book.TOP + head
    w = book.WIDTH - left - right - 2 * edge
    h = book.BOTTOM - top - legend - 2 * side - 2 * edge - 12
    ch = CELL * max(1.0, 1 / aspect)
    ch = min(ch, w / aspect / 12, h / 12)   # extreme gauges: at least 12 cells on a page
    layout = lambda c: (_parts(v.cols, int(w / (c * aspect))), _parts(v.rows, int(h / c)))
    xparts, yparts = layout(ch)
    while ch + 0.5 <= MAX_CELL * max(1.0, 1 / aspect):      # fill the pages
        bigger = layout(ch + 0.5)
        if (len(bigger[0]), len(bigger[1])) != (len(xparts), len(yparts)):
            break
        ch += 0.5
        xparts, yparts = bigger

    number: dict[tuple[int, int], int] = {}
    for j, (r0, r1) in enumerate(yparts):   # from the cast-on up, in knitting order
        for i, (c0, c1) in enumerate(xparts):
            if v.mask[r0:r1, c0:c1].any():
                number[i, j] = len(number) + 1
    title, total = v.shape.title, len(number)
    for (i, j), n in number.items():
        (c0, c1), (r0, r1) = xparts[i], yparts[j]
        d = book.start(f"{title} {n}/{total}")
        first = f"Rows {r0 + 1}-{r1}"
        d.text((MARGIN, book.y), first, INK, _font(30), anchor="lt")
        near = {k: number.get(p) for k, p in (("left", (i - 1, j)), ("right", (i + 1, j)),
                                              ("below", (i, j - 1)), ("above", (i, j + 1)))}
        if any(near.values()):
            d.text((MARGIN, book.y + 46), f"Pale cells beyond a blue line are {OVERLAP_CELLS} stitches or rows "
                   "that are also on the neighbouring part.", GREY, _font(20), anchor="lt")
        _map(d, v, xparts, yparts, number, (i, j), PAGE[0] - MARGIN, book.y, head - 14)

        k = OVERLAP_CELLS
        pale = np.zeros((r1 - r0, c1 - c0), bool)
        if near["left"]:
            pale[:, :k] = True
        if near["right"]:
            pale[:, -k:] = True
        if near["below"]:
            pale[:k] = True
        if near["above"]:
            pale[-k:] = True
        chart, (ox, oy), xs, ys = _framed(v, r0, r1, c0, c1, ch * aspect, ch, palette, fs=fs, letters=True,
                                          pale=pale)
        px = MARGIN + edge + (book.WIDTH - 2 * edge - chart.width) // 2
        py = top + edge
        book.im.paste(chart, (px, py))
        x0, y0, x1, y1 = px + ox, py + oy, px + ox + int(xs[-1]), py + oy + int(ys[0])
        f = _font(fs)
        for where, m in near.items():
            if not m:
                continue
            text = f"continues on {title} {m}/{total}"
            if where in ("left", "right"):
                x = x0 + int(xs[k] if where == "left" else xs[-1 - k])
                _dashed(d, x, y0, x, y1, OVERLAP, 3)
                tag = Image.new("RGB", (_width(text, f) + 4, edge), "white")
                ImageDraw.Draw(tag).text((2, edge / 2), text, OVERLAP, f, anchor="lm")
                tag = tag.rotate(90, expand=True)
                tx = px - edge + 2 if where == "left" else px + chart.width - 2
                book.im.paste(tag, (tx, (y0 + y1 - tag.height) // 2))
            else:
                y = y0 + int(ys[k] if where == "below" else ys[-1 - k])
                _dashed(d, x0, y, x1, y, OVERLAP, 3)
                ty = py + chart.height + 2 if where == "below" else py - edge + 4
                d.text(((x0 + x1) / 2, ty), text, OVERLAP, f, anchor="mt")
        _legend(d, MARGIN, book.BOTTOM - legend, book.WIDTH, entries, legend_fs)


def _map(d, v: _View, xparts, yparts, number, here, right: int, top: int, height: int) -> None:
    """Small picture of the panel, divided into its parts, with this part highlighted."""
    aspect = v.shape.gauge.aspect
    ch = min(height / v.rows, 400 / (v.cols * aspect))
    w, h = v.cols * aspect * ch, v.rows * ch
    x, y = right - w, top
    n = max(1, int(h))
    for k in range(n):
        for a, b in v.shape.row_runs(min(v.rows - 1, int((k + 0.5) / n * v.rows))):
            if v.x0 != v.shape.x0:
                a, b = v.cols - b, v.cols - a
            d.line([(x + a / v.cols * w, y + h - k - 1), (x + b / v.cols * w, y + h - k - 1)], (205, 205, 212))
    f = _font(18)
    half = OVERLAP_CELLS / 2
    for (i, j), m in number.items():
        (c0, c1), (r0, r1) = xparts[i], yparts[j]
        c0, c1 = c0 + (half if i else 0), c1 - (half if i + 1 < len(xparts) else 0)
        r0, r1 = r0 + (half if j else 0), r1 - (half if j + 1 < len(yparts) else 0)
        box = [x + c0 / v.cols * w, y + h - r1 / v.rows * h, x + c1 / v.cols * w, y + h - r0 / v.rows * h]
        current = (i, j) == here
        d.rectangle(box, OVERLAP if current else None, GREY)
        d.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), str(m), "white" if current else INK, f, anchor="mm")
