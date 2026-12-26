"""Saving and loading designs as ``.zip`` files (see docs/ARCHITECTURE.md for the format).

A file that is opened may come from anywhere, so nothing in it is trusted: members are only read
into memory, never unpacked to disk, every read has a size limit, and everything that does not
fit the model becomes a ProjectError with a sentence the knitter can act on.
"""
from __future__ import annotations

import dataclasses
import io
import json
import math
import os
import re
import tempfile
import types
import typing
import warnings
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from ..design.images import image_extension, image_size
from ..design.model import (NONE, Design, FairIsleLayer, ImageLayer, Layer, StitchLayer,
                            VectorLayer)
from ..garment.engine import KEEP_SIZE, KEEP_STITCHES, NECKLINES, build_panels
from ..templates import loader

FORMAT = 1
LAYER_KINDS = {"vector": VectorLayer, "image": ImageLayer, "fairisle": FairIsleLayer,
               "stitch": StitchLayer}
SHAPE_KINDS = ("line", "freehand", "polygon", "rect", "ellipse")

MAX_JSON = 50 * 2**20           # bytes, unpacked
MAX_LAYER_PNG = 50 * 2**20
MAX_IMAGE = 200 * 2**20
MAX_TOTAL = 600 * 2**20         # everything together
MAX_MEMBERS = 5000
MAX_SIDE = 20000                # stitches or rows in one layer
MAX_CELLS = 40_000_000
MAX_ID = 32766                  # colour ids live in int16 arrays
MAX_NUMBER = 1e9
MAX_ADJUST_CM = 200.0
MAX_GAUGE = 500.0               # stitches or rows per 10 cm

_SAFE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,99}")
_READ_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError, OSError, RuntimeError,
                NotImplementedError, KeyError, ValueError)


class ProjectError(Exception):
    """A design cannot be saved or opened; the message is meant for the knitter."""


class _Damaged(ProjectError):
    def __init__(self, detail: str):
        super().__init__(f"This design file is damaged: {detail}.")
        self.detail = detail


def _damaged(detail: str) -> ProjectError:
    return _Damaged(detail)


# ---------------------------------------------------------------------------------- saving

def save(design: Design, path) -> None:
    """Write ``design`` to ``path``. The old file stays untouched until the new one is complete
    and has been read back successfully."""
    target = Path(os.path.realpath(path))
    try:
        data = _encode(design)
        _decode(data)               # never replace a good file by one that cannot be opened
    except ProjectError as e:
        why = f"In this design {e.detail}." if isinstance(e, _Damaged) else str(e)
        raise ProjectError(f"The design was not saved. {why}") from e
    tmp = None
    try:
        try:
            mode = target.stat().st_mode & 0o777
        except FileNotFoundError:
            umask = os.umask(0)
            os.umask(umask)
            mode = 0o666 & ~umask
        fd, tmp = tempfile.mkstemp(prefix=".", suffix=".zip.tmp", dir=target.parent)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, target)
        tmp = None
    except OSError as e:
        raise ProjectError(f"The design could not be saved to {target}: "
                           f"{e.strerror or e}.") from e
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _encode(design: Design) -> bytes:
    members: dict[str, bytes] = {}

    def add(folder: str, name: str, ext: str, data: bytes) -> str:
        """Store under the given name, or under a neutral one if it is unsafe or taken."""
        base = name if _SAFE.fullmatch(name) else "item"
        member, n = f"{folder}/{base}{ext}", 1
        while member in members:
            n += 1
            member = f"{folder}/{base}~{n}{ext}"
        members[member] = data
        return member

    def layer(l: Layer) -> dict:
        kind = next((k for k, c in LAYER_KINDS.items() if type(l) is c), None)
        if kind is None:
            raise ProjectError(f"Layer '{l.name}' is of a kind that cannot be saved.")
        out: dict = {"kind": kind}
        for f in dataclasses.fields(l):
            v = getattr(l, f.name)
            if isinstance(v, np.ndarray):
                cells = _check_cells(v, l.name)
                out[f.name] = {"shape": list(cells.shape),
                               "file": add("layers", l.id, ".png", _to_png(cells))
                               if cells.size else None}
            else:
                out[f.name] = plain(v)
        return out

    def plain(v):
        if isinstance(v, Layer):
            return layer(v)
        if dataclasses.is_dataclass(v):
            return {f.name: plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, np.generic):
            return v.item()
        return v

    used = {l.image_key for p in design.panels.values() for l in p.layers if isinstance(l, ImageLayer)}
    images = {key: add("images", key, image_extension(bytes(data)), bytes(data)) for key, data in design.images.items()
              if key in used}       # undo keeps deleted pictures in memory; the file does not
    doc = {"format": FORMAT}
    for f in dataclasses.fields(design):
        doc[f.name] = images if f.name == "images" else plain(getattr(design, f.name))
    try:
        text = json.dumps(doc, allow_nan=False, indent=1).encode("ascii")
    except (TypeError, ValueError) as e:
        raise ProjectError(f"It contains a value that cannot be stored ({e}).") from e

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("design.json", text)
        for name, data in members.items():
            z.writestr(name, data, zipfile.ZIP_STORED)      # PNG and JPEG are compressed already
    return buf.getvalue()


def _check_cells(a: np.ndarray, name: str) -> np.ndarray:
    if a.ndim != 2:
        raise ProjectError(f"The stitches of layer '{name}' are not a grid.")
    if a.size and (a.min() < NONE or a.max() > MAX_ID):
        raise ProjectError(f"Layer '{name}' uses a colour number that cannot be stored.")
    return a


def _to_png(cells: np.ndarray) -> bytes:
    buf = io.BytesIO()
    values = np.ascontiguousarray(cells[::-1].astype(np.int32) + 1).astype(np.uint16)
    Image.fromarray(values).save(buf, "PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------------- loading

def load(path) -> Design:
    path = Path(path)
    try:
        if path.exists() and not path.is_file():
            raise ProjectError(f"{path} is not a file.")
        if path.exists() and path.stat().st_size > MAX_TOTAL:
            raise ProjectError(f"{path.name} is too large to be a knitting design.")
        data = path.read_bytes()
    except FileNotFoundError as e:
        raise ProjectError(f"There is no file {path}.") from e
    except OSError as e:
        raise ProjectError(f"{path} could not be read: {e.strerror or e}.") from e
    return _decode(data)


def _decode(data: bytes) -> Design:
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except _READ_ERRORS as e:
        raise ProjectError("This is not a knitting design (.zip), or the file is damaged or "
                           "incomplete.") from e
    with z:
        return _Reader(z).design()


class _Reader:
    def __init__(self, z: zipfile.ZipFile):
        self.z = z
        self.budget = MAX_TOTAL
        if len(z.infolist()) > MAX_MEMBERS:
            raise _damaged("it contains far too many parts")

    def member(self, name: str, limit: int, what: str) -> bytes:
        """Contents of one member. The size written in the zip is not believed."""
        try:
            info = self.z.getinfo(name)
        except KeyError as e:
            raise _damaged(f"{what} is missing") from e
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise _damaged(f"{what} is packed in an unknown way")
        limit = min(limit, self.budget)
        try:
            with self.z.open(info) as f:
                data = f.read(limit + 1)
        except _READ_ERRORS as e:
            raise _damaged(f"{what} cannot be read") from e
        if len(data) > limit:
            raise _damaged(f"{what} is too large")
        self.budget -= len(data)
        return data

    def design(self) -> Design:
        if "design.json" not in self.z.namelist():
            raise ProjectError("This zip file is not a knitting design: it does not contain a design.json.")
        raw = self.member("design.json", MAX_JSON, "the description of the design")
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError) as e:
            raise _damaged("the description of the design cannot be read") from e
        if not isinstance(doc, dict):
            raise _damaged("the description of the design cannot be read")
        version = doc.get("format")
        if type(version) is not int or version < 1:
            raise _damaged("it does not say which version it is")
        if version > FORMAT:
            raise ProjectError("This design was made with a newer version of the program. "
                               "Update the program to open it.")
        images = doc.pop("images", {})
        if not isinstance(images, dict):
            raise _damaged("the list of pictures is wrong")
        d = self.convert(doc, Design, "design")
        for key, name in images.items():
            what = f"the picture '{key[:60]}'"
            if not isinstance(name, str):
                raise _damaged(f"{what} is missing")
            d.images[key] = self.member(name, MAX_IMAGE, what)
            self.check_image(d.images[key], what)
        _validate(d)
        return d

    @staticmethod
    def check_image(data: bytes, what: str) -> None:
        try:
            image_size(data)
        except ValueError as e:
            raise _damaged(f"{what} is not a picture that can be used") from e

    # -- JSON to dataclasses, driven by the type hints of the model

    def convert(self, v, hint, where: str):
        origin, args = typing.get_origin(hint), typing.get_args(hint)
        if origin in (typing.Union, types.UnionType):
            if v is None and type(None) in args:
                return None
            return self.convert(v, next(a for a in args if a is not type(None)), where)
        if origin is list:
            if isinstance(v, list):
                return [self.convert(x, args[0], where) for x in v]
        elif origin is tuple:
            if isinstance(v, list) and len(v) == len(args):
                return tuple(self.convert(x, a, where) for x, a in zip(v, args))
        elif origin is dict:
            if isinstance(v, dict):
                return {k: self.convert(x, args[1], where) for k, x in v.items()}
        elif hint is Layer:
            return self.layer(v)
        elif dataclasses.is_dataclass(hint):
            return self.dataclass(v, hint, where)
        elif hint is bool or hint is str:
            if isinstance(v, hint):
                return v
        elif hint in (int, float) and isinstance(v, (int, float)) and not isinstance(v, bool):
            if abs(v) <= MAX_NUMBER and math.isfinite(v) and (hint is float or v == int(v)):
                return hint(v)
        raise _damaged(f"the value of '{where}' is wrong")

    def dataclass(self, v, cls, where: str, **ready):
        if not isinstance(v, dict):
            raise _damaged(f"the value of '{where}' is wrong")
        hints = typing.get_type_hints(cls)
        kw = dict(ready)
        for f in dataclasses.fields(cls):
            if f.name in kw:
                continue
            if f.name in v:
                kw[f.name] = self.convert(v[f.name], hints[f.name], f.name)
            elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise _damaged(f"the {where.rstrip('s')} has no '{f.name}'")
        return cls(**kw)

    def layer(self, v) -> Layer:
        if not isinstance(v, dict):
            raise _damaged("a layer cannot be read")
        cls = LAYER_KINDS.get(v.get("kind")) if isinstance(v.get("kind"), str) else None
        if cls is None:
            raise _damaged("there is a kind of layer this program does not know")
        name = str(v.get("name", "Layer"))[:60]
        hints = typing.get_type_hints(cls)
        ready = {f.name: self.cells(v[f.name], f"layer '{name}'")
                 for f in dataclasses.fields(cls) if hints[f.name] is np.ndarray and f.name in v}
        return self.dataclass(v, cls, "layer", **ready)

    def cells(self, v, what: str) -> np.ndarray:
        shape = v.get("shape") if isinstance(v, dict) else None
        if not (isinstance(shape, list) and len(shape) == 2
                and all(type(n) is int and 0 <= n <= MAX_SIDE for n in shape)
                and shape[0] * shape[1] <= MAX_CELLS):
            raise _damaged(f"the size of {what} is wrong")
        h, w = shape
        if h * w == 0:
            return np.full((h, w), NONE, np.int16)
        name = v.get("file")
        if not isinstance(name, str):
            raise _damaged(f"the stitches of {what} are missing")
        data = self.member(name, MAX_LAYER_PNG, f"the stitches of {what}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
                    if im.size != (w, h) or not im.mode.startswith("I"):
                        raise ValueError("unexpected size or mode")
                    a = np.asarray(im).astype(np.int64)
        except Exception as e:      # Pillow raises SyntaxError, struct.error and more
            raise _damaged(f"the stitches of {what} cannot be read") from e
        if a.min() < 0 or a.max() > MAX_ID + 1:
            raise _damaged(f"the stitches of {what} have an unknown colour")
        return (a[::-1] - 1).astype(np.int16)


def _validate(d: Design) -> None:
    """What the type hints cannot express, but the rest of the program relies on."""
    g = d.garment
    t = loader.load_all().get(g.template_id)
    if t is None:
        raise ProjectError(f"This design uses the pattern '{g.template_id[:60]}', which this "
                           "program does not have.")
    if g.garment not in t.garments():
        raise ProjectError(f"{t.name} has no instructions for a '{g.garment[:60]}'.")
    if g.size not in t.sizes:
        raise ProjectError(f"{t.name} has no size '{g.size[:60]}'.")
    if g.sleeve not in t.sleeves(g.garment):
        raise ProjectError(f"{t.name} has no '{g.sleeve[:60]}' sleeve for a {g.garment}.")
    for value, allowed, what in ((g.neckline, NECKLINES, "neckline"),
                                 (g.welt, ("rib", "hem"), "welt"),
                                 (g.scaling, (KEEP_STITCHES, KEEP_SIZE), "way of scaling")):
        if value not in allowed:
            raise _damaged(f"the {what} '{value[:60]}' is not known")
    if max(abs(x) for x in (g.body_adjust_cm, g.sleeve_adjust_cm, g.neck_depth_adjust_cm,
                            g.neck_width_adjust_cm)) > MAX_ADJUST_CM:
        raise ProjectError(f"A length adjustment is more than {MAX_ADJUST_CM:g} cm.")
    if any(len(p) != 2 for p in g.neck_curve or ()):
        raise _damaged("the drawn neckline cannot be read")
    if d.machine.repeat < 1:
        raise _damaged("the punchcard width of the machine is wrong")
    for c in d.colours:
        if not 0 <= c.id <= MAX_ID:
            raise _damaged(f"the number of colour '{c.name[:60]}' is wrong")
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", c.hex):
            raise _damaged(f"the shade of colour '{c.name[:60]}' is wrong")
    for p in d.panels.values():
        for l in p.layers:
            if isinstance(l, VectorLayer) and any(s.kind not in SHAPE_KINDS for s in l.shapes):
                raise _damaged(f"layer '{l.name[:60]}' contains an unknown shape")
            if isinstance(l, FairIsleLayer) and l.height < 0:
                raise _damaged(f"the height of layer '{l.name[:60]}' is wrong")
            if isinstance(l, FairIsleLayer) and not l.motif.size:
                raise _damaged(f"the motif of layer '{l.name[:60]}' is empty")
    try:
        gauge = d.gauge()
    except (ValueError, OverflowError, ZeroDivisionError):
        gauge = None
    if gauge is None or max(gauge.stitches, gauge.rows) > MAX_GAUGE:
        raise ProjectError("The test swatch gives an impossible gauge. Check its size in cm and "
                           "its number of stitches and rows.")
    try:
        build_panels(g, t, gauge)
    except Exception as e:          # any failure here would crash the program on opening
        raise ProjectError("The garment cannot be worked out with these sizes, adjustments and "
                           "gauge.") from e
