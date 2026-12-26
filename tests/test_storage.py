import dataclasses
import io
import json
import os
import re
import zipfile
import zlib

import numpy as np
import pytest
from PIL import Image

from knitwear.design.model import (NONE, Colour, Design, FairIsleLayer, ImageLayer, Machine,
                                   PanelDesign, Shape, StitchLayer, VectorLayer, Yarn)
from knitwear.garment.engine import KEEP_SIZE, GarmentSpec
from knitwear.garment.gauge import Gauge, Swatch
from knitwear.garment.shape import PanelShape
from knitwear.storage import export, project
from knitwear.storage.project import ProjectError, load, save


def picture(fmt="PNG", size=(7, 5)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", size, "#b5532a").save(b, fmt)
    return b.getvalue()


def full_design() -> Design:
    """Every field of every dataclass differs from its default."""
    rng = np.random.default_rng(1)
    d = Design(
        name="Trui für Zoë 毛衣 🧶",
        garment=GarmentSpec("singer_4ply_set_in", "cardigan", "C", "round", True, "short", "hem",
                            KEEP_SIZE, 1.1, -2.2, 0.1 + 0.2, -0.7, [[0.0, 0.25], [0.5, 1.0]]),
        yarns=[Yarn("y1", "Yak", Swatch(10.1, 9.9, 31, 44, 2.2733), Swatch(1.5, 2.5, 3, 4),
                    Swatch(5.0, 6.0, 7, 8, 9.0)), Yarn("y2", "")],
        colours=[Colour(4, "Crème brûlée", "#EFe6d2", "y1"), Colour(300, "", "#000000", "")],
        gauge_yarn_id="y1",
        neckband_colour=300, waste_percent=12.5,
        machine=Machine("Other", 180, 12, 5), notes='Line 1\nline "2" \\ \u2028 \x00 end')
    d.panels = {
        "back": PanelDesign(4, 300, [
            VectorLayer("Vormen", False, "v1", [
                Shape("line", [(0.1, 0.2), (-3.3, 4.4)], 4, NONE, 0.75),
                Shape("polygon", [(0.0, 0.0), (1.0, 0.0), (1e-9, 1 / 3)], NONE, 300, 0.0),
                Shape("freehand", []), Shape("rect", [(1.0, 2.0), (3.0, 4.0)], 4, 4),
                Shape("ellipse", [(1.0, 2.0), (3.0, 4.0)], 300, 4)]),
            ImageLayer("Kat.jpg", False, "i1", "cat", -1.5, 2.5, 3.25, 4.125, [4, 300], True, True,
                       True, True),
            FairIsleLayer("Ster", False, "f1", rng.choice([4, 300], (6, 8)).astype(np.int16), 3, 60, -5),
            StitchLayer("Steken", False, "s1", rng.integers(-1, 32000, (5, 9)).astype(np.int16), -12, -3),
            StitchLayer("Leeg", True, "s2")]),
        "unused panel ü": PanelDesign(1, 2, [
            StitchLayer("same id", True, "s1", np.array([[1, NONE]], np.int16), 2, 3),
            StitchLayer("bad id", True, "../../evil/é", np.array([[NONE]], np.int16)),
            StitchLayer("flat", True, "", np.full((0, 5), NONE, np.int16), 7, -8), VectorLayer(),
            *(ImageLayer(image_key=k) for k in ("../étoile 1.png", "cat.png", ""))])}
    d.images = {"cat": picture("JPEG"), "../étoile 1.png": picture(), "cat.png": picture("GIF"), "": picture("BMP")}
    return d


def same(a, b, where="design"):
    assert type(a) is type(b), where
    if dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            same(getattr(a, f.name), getattr(b, f.name), f"{where}.{f.name}")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and (a == b).all(), where
    elif isinstance(a, dict):
        assert list(a) == list(b), where
        for k in a:
            same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    else:
        assert a == b, where


def test_every_field_survives(tmp_path):
    d = full_design()
    keep = d.snapshot()
    save(d, tmp_path / "a.zip")
    got = load(tmp_path / "a.zip")
    same(keep, got)
    same(keep, d)                   # saving changes nothing
    save(got, str(tmp_path / "b.zip"))
    same(keep, load(str(tmp_path / "b.zip")))


def test_full_design_really_covers_every_field():
    """Guards the test above when a field is added to the model."""
    d = full_design()
    layers = d.panels["back"].layers[:4]
    objects = [d, d.garment, d.machine, d.yarns[0], d.yarns[0].swatch, d.colours[0],
               d.panels["back"], layers[0].shapes[0], layers[0].shapes[3], *layers]
    varied = {}
    for o in objects:
        for f in dataclasses.fields(o):
            default = f.default if f.default is not dataclasses.MISSING else \
                f.default_factory() if f.default_factory is not dataclasses.MISSING else None
            v = getattr(o, f.name)
            diff = not np.array_equal(v, default) if isinstance(v, np.ndarray) else v != default
            varied[type(o), f.name] = varied.get((type(o), f.name), False) or diff
    assert [k for k, v in varied.items() if not v] == []


def test_new_and_minimal_designs(tmp_path):
    for d in (Design.new(), Design()):
        save(d, tmp_path / "a.zip")
        same(d, load(tmp_path / "a.zip"))


def test_numpy_numbers_are_stored_as_numbers(tmp_path):
    d = Design.new()
    d.panels["back"].layers.append(VectorLayer(shapes=[Shape("line", [(np.float64(0.1), np.float32(0.5))],
                                                             np.int64(1))]))
    d.panels["back"].layers.append(StitchLayer(cells=np.array([[1, -1]], np.int64), col0=np.int64(-4)))
    save(d, tmp_path / "a.zip")
    v, s = load(tmp_path / "a.zip").panels["back"].layers
    assert v.shapes[0].points == [(0.1, 0.5)] and type(v.shapes[0].stroke) is int
    assert s.col0 == -4 and s.cells.dtype == np.int16 and s.cells.tolist() == [[1, -1]]


def test_layer_png_follows_the_documented_format(tmp_path):
    d = Design.new()
    d.panels["back"].layers.append(StitchLayer(id="abc", cells=np.array([[0, 1], [NONE, 700]], np.int16)))
    d.panels["back"].layers.append(ImageLayer(image_key="k1"))
    d.images["k1"] = picture()
    d.images["deleted"] = picture()         # only undo still needs it
    save(d, tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        assert set(z.namelist()) == {"design.json", "layers/abc.png", "images/k1.png"}
        assert json.loads(z.read("design.json"))["format"] == 1
        assert z.read("images/k1.png") == picture()
        im = Image.open(io.BytesIO(z.read("layers/abc.png")))
        assert im.mode.startswith("I;16") and np.asarray(im).tolist() == [[0, 701], [1, 2]]


# ------------------------------------------------------------------------ saving safely

def test_failed_save_keeps_the_old_file(tmp_path, monkeypatch):
    f = tmp_path / "a.zip"
    save(Design(name="old"), f)
    before = f.read_bytes()

    def broken(*a):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(ProjectError, match="No space left"):
        save(Design(name="new"), f)
    monkeypatch.undo()
    monkeypatch.setattr(os, "fsync", broken)
    with pytest.raises(ProjectError, match="No space left"):
        save(Design(name="new"), f)
    assert f.read_bytes() == before and os.listdir(tmp_path) == ["a.zip"]


@pytest.mark.parametrize("break_it", [
    lambda d: setattr(d, "waste_percent", float("nan")),
    lambda d: setattr(d.garment, "template_id", "gone"),
    lambda d: setattr(d, "notes", object()),
    lambda d: d.panels["back"].layers.append(StitchLayer(cells=np.array([[40000]]))),
    lambda d: d.panels["back"].layers.append(StitchLayer(cells=np.array([1, 2]))),
    lambda d: (d.images.update(x=b"not a picture"), d.panels["back"].layers.append(ImageLayer(image_key="x")))])
def test_a_design_that_could_not_be_opened_again_is_not_written(tmp_path, break_it):
    f = tmp_path / "a.zip"
    d = Design.new()
    save(d, f)
    before = f.read_bytes()
    break_it(d)
    with pytest.raises(ProjectError, match="not saved") as e:
        save(d, f)
    assert "file is damaged" not in str(e.value)
    assert f.read_bytes() == before and os.listdir(tmp_path) == ["a.zip"]


def test_save_keeps_links_and_permissions(tmp_path):
    real = tmp_path / "real.zip"
    save(Design(name="1"), real)
    os.chmod(real, 0o640)
    link = tmp_path / "link.zip"
    link.symlink_to(real)
    save(Design(name="2"), link)
    assert link.is_symlink() and load(real).name == "2" and real.stat().st_mode & 0o777 == 0o640


def test_unwritable_places(tmp_path):
    with pytest.raises(ProjectError, match="could not be saved"):
        save(Design(), tmp_path / "missing" / "a.zip")
    with pytest.raises(ProjectError, match="could not be saved"):
        save(Design(), tmp_path)
    assert os.listdir(tmp_path) == []


# ------------------------------------------------------------------- opening untrusted files

def rebuild(path, change=lambda doc: None, members=None, drop=()):
    """A valid file with its JSON changed and members replaced or dropped."""
    save(full_design(), path)
    with zipfile.ZipFile(path) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    doc = json.loads(parts["design.json"])
    doc = change(doc) or doc
    parts["design.json"] = json.dumps(doc).encode()
    parts.update(members or {})
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in parts.items():
            if n not in drop:
                z.writestr(n, b)
    return path


def put(*keys, value):
    def change(doc):
        for k in keys[:-1]:
            doc = doc[k]
        doc[keys[-1]] = value
    return change


def png16(a) -> bytes:
    b = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint16)).save(b, "PNG")
    return b.getvalue()


LAYERS = ("panels", "back", "layers")


@pytest.mark.parametrize("change,message", [
    (put("format", value=2), "newer version"),
    (put("format", value=0), "which version"),
    (put("format", value="1"), "which version"),
    (put("format", value=None), "which version"),
    (lambda doc: [doc], "cannot be read"),
    (put("garment", "template_id", value="singer_9ply"), "'singer_9ply'.*does not have"),
    (put("garment", "size", value="Z"), "no size 'Z'"),
    (put("garment", "garment", value="sock"), "no instructions for a 'sock'"),
    (put("garment", "sleeve", value="cap"), "no 'cap' sleeve"),
    (put("garment", "neckline", value="boat"), "neckline 'boat'"),
    (put("garment", "body_adjust_cm", value=1e8), "more than 200 cm"),
    (put("garment", "body_adjust_cm", value="1"), "'body_adjust_cm' is wrong"),
    (put("garment", "neck_curve", value=[[1.0], [2.0]]), "drawn neckline"),
    (put("garment", value=None), "'garment' is wrong"),
    (put("waste_percent", value=float("inf")), "'waste_percent' is wrong"),
    (put("waste_percent", value=10**400), "'waste_percent' is wrong"),
    (put("neckband_colour", value=1.5), "'neckband_colour' is wrong"),
    (put("neckband_colour", value=True), "'neckband_colour' is wrong"),
    (put("name", value=3), "'name' is wrong"),
    (put("yarns", value={}), "'yarns' is wrong"),
    (put("yarns", 0, value={"name": "x"}), "yarn has no 'id'"),
    (put("yarns", 0, "swatch", "stitches", value=10**8), "impossible gauge"),
    (put("colours", 0, "id", value=-1), "number of colour"),
    (put("colours", 0, "hex", value="red"), "shade of colour"),
    (put("machine", "repeat", value=0), "punchcard width"),
    (put(*LAYERS, 0, "kind", value="hologram"), "kind of layer"),
    (put(*LAYERS, 0, "kind", value=["vector"]), "kind of layer"),
    (put(*LAYERS, 0, value=7), "layer cannot be read"),
    (put(*LAYERS, 0, "shapes", 0, "kind", value="blob"), "unknown shape"),
    (put(*LAYERS, 0, "shapes", 0, "points", 0, value=[1.0]), "'points' is wrong"),
    (put(*LAYERS, 3, "cells", value=None), "size of layer 'Steken'"),
    (put(*LAYERS, 3, "cells", "shape", value=[10**6, 10**6]), "size of layer 'Steken'"),
    (put(*LAYERS, 3, "cells", "shape", value=[9, 5]), "'Steken' cannot be read"),
    (put(*LAYERS, 3, "cells", "file", value="layers/none.png"), "'Steken' is missing"),
    (put(*LAYERS, 3, "cells", "file", value="../../../etc/passwd"), "'Steken' is missing"),
    (put(*LAYERS, 3, "cells", "file", value=5), "'Steken' are missing"),
    (put(*LAYERS, 2, "motif", "shape", value=[0, 0]), "motif of layer 'Ster' is empty"),
    (put("images", value=[]), "list of pictures"),
    (put("images", "cat", value="/etc/passwd"), "picture 'cat' is missing"),
])
def test_bad_descriptions(tmp_path, change, message):
    f = rebuild(tmp_path / "a.zip", change)
    with pytest.raises(ProjectError, match=message) as e:
        load(f)
    assert str(e.value).endswith(".") and str(e.value)[0].isupper()


@pytest.mark.parametrize("members,drop,message", [
    ({}, ["design.json"], "not a knitting design"),
    ({"design.json": b"{"}, [], "description of the design cannot be read"),
    ({"design.json": b"\xff\xfe"}, [], "description of the design cannot be read"),
    ({"design.json": b"[" * 100000}, [], "description of the design cannot be read"),
    ({}, ["layers/s1.png"], "'Steken' is missing"),
    ({"layers/s1.png": b"garbage"}, [], "'Steken' cannot be read"),
    ({"layers/s1.png": picture("PNG", (9, 5))}, [], "'Steken' cannot be read"),
    ({"layers/s1.png": png16(np.zeros((4, 9)))}, [], "'Steken' cannot be read"),
    ({"layers/s1.png": png16(np.zeros((5, 9)))[:-30]}, [], "'Steken' cannot be read"),
    ({"layers/s1.png": png16(np.full((5, 9), 65535))}, [], "unknown colour"),
    ({}, ["images/cat.jpg"], "picture 'cat' is missing"),
    ({"images/cat.jpg": b"garbage"}, [], "picture 'cat' is not a picture"),
])
def test_bad_members(tmp_path, members, drop, message):
    f = rebuild(tmp_path / "a.zip", members=members, drop=drop)
    with pytest.raises(ProjectError, match=message):
        load(f)


def test_not_a_design_at_all(tmp_path):
    f = tmp_path / "a.zip"
    for data in (b"", b"hello", picture()):
        f.write_bytes(data)
        with pytest.raises(ProjectError, match="not a knitting design"):
            load(f)
    with pytest.raises(ProjectError, match="no file"):
        load(tmp_path / "none.zip")
    with pytest.raises(ProjectError, match="not a file"):
        load(tmp_path)


def test_any_truncation_or_flipped_byte_is_a_clean_error_or_loads(tmp_path):
    f = tmp_path / "a.zip"
    save(full_design(), f)
    data = f.read_bytes()
    rng = np.random.default_rng(0)
    for n in rng.integers(0, len(data), 40):
        f.write_bytes(data[:n])
        with pytest.raises(ProjectError):
            load(f)
    for n in rng.integers(0, len(data), 300):
        f.write_bytes(data[:n] + bytes([data[n] ^ 0x55]) + data[n + 1:])
        try:
            load(f)
        except ProjectError:
            pass


def test_size_limits_hold_for_what_is_really_unpacked(tmp_path, monkeypatch):
    f = rebuild(tmp_path / "a.zip", members={"layers/s1.png": bytes(10**6)})
    monkeypatch.setattr(project, "MAX_LAYER_PNG", 10**5)
    with pytest.raises(ProjectError, match="too large"):
        load(f)
    monkeypatch.undo()
    monkeypatch.setattr(project, "MAX_TOTAL", f.stat().st_size - 1)
    with pytest.raises(ProjectError, match="too large"):
        load(f)


def test_nothing_is_written_when_opening(tmp_path):
    f = rebuild(tmp_path / "a.zip", members={"../evil.txt": b"x", "/tmp/evil_knit.txt": b"x"})
    load(f)
    assert os.listdir(tmp_path) == ["a.zip"] and not os.path.exists("/tmp/evil_knit.txt")


def test_unknown_keys_ignored_and_missing_ones_default(tmp_path):
    def change(doc):
        doc["future"] = {"x": 1}
        doc["garment"]["future"] = 1
        doc["panels"]["back"]["layers"][3]["future"] = 1
        doc["panels"]["back"]["layers"][0]["shapes"][0] = {"kind": "line", "points": []}
        del doc["machine"], doc["notes"], doc["garment"]["polo"], doc["yarns"][0]["swatch"]["weight_g"]
        del doc["panels"]["back"]["layers"][3]["cells"], doc["panels"]["back"]["layers"][1]["dither"]
    d = load(rebuild(tmp_path / "a.zip", change))
    assert d.machine == Machine() and d.notes == "" and d.garment.polo is False
    assert d.yarns[0].swatch.weight_g == 0.0
    layers = d.panels["back"].layers
    assert layers[3].cells.shape == (0, 0) and layers[1].dither is False
    assert layers[0].shapes[0] == Shape("line", [])


# ------------------------------------------------------------------------------- exporting

def garment(seed=0, **kw):
    """A design with blocks of its four colours on every panel."""
    d = Design.new()
    d.name = "Trui für Zoë 毛衣"
    d.garment = GarmentSpec(**kw)
    shapes = d.shapes()
    ras = {}
    for n, s in shapes.items():
        r, c = np.indices(s.mask.shape)
        ras[n] = np.where(s.mask, (r // 7 + c // 5 + (c > 9)) % 4, NONE).astype(np.int16)
    return d, shapes, ras


def rgb(hex_):
    return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5))


def cell_colours(d, v, cw, ch, **kw):
    """Colour in the middle of every drawn cell, row 0 at the bottom."""
    pal = export._palette(d, export._counts([v.colours]))
    im, xs, ys = export._draw_cells(v, 0, v.rows, 0, v.cols, cw, ch, pal, False, True, **kw)
    assert im.size == (xs[-1], ys[0])
    return np.asarray(im)[((ys[:-1] + ys[1:]) // 2)][:, ((xs[:-1] + xs[1:]) // 2)]


@pytest.mark.parametrize("mirror", [False, True])
def test_chart_shows_every_stitch_in_its_colour(mirror):
    d, shapes, ras = garment(garment="cardigan")
    for n in ("back", "left_front"):
        s, a = shapes[n], ras[n]
        got = cell_colours(d, export._View(s, a, mirror), 14.2, 10)
        want = np.full(a.shape + (3,), 255)
        for c in d.colours:
            want[a == c.id] = rgb(c.hex)
        assert (got == (want[:, ::-1] if mirror else want)).all()


def test_chart_has_true_proportions():
    for gauge in (Gauge(31, 44), Gauge(20, 20), Gauge(44, 31)):
        s = PanelShape("p", "P", np.ones((60, 40), bool), 20.0, 4, gauge)
        v = export._View(s, np.zeros((60, 40), np.int16), False)
        im, *_ = export._draw_cells(v, 0, 60, 0, 40, 10 * gauge.aspect, 10, {}, False, True)
        assert im.width / im.height == pytest.approx(s.width_cm / s.height_cm, rel=2e-3)


def view(cols, x0, mirror=False):
    s = PanelShape("p", "P", np.ones((3, cols), bool), x0, 1, Gauge(31, 44))
    return export._View(s, np.zeros((3, cols), np.int16), mirror)


def test_needles_are_numbered_as_on_the_machine():
    names = lambda v: [v.needle(c) for c in range(v.cols)]
    # Purl side: what the knitter sees, left needles on the left.
    assert names(view(5, 2.5, mirror=True)) == ["L2", "L1", "R1", "R2", "R3"]
    assert names(view(5, 2.5)) == ["R3", "R2", "R1", "L1", "L2"]
    assert names(view(6, 3.0, mirror=True)) == ["L3", "L2", "L1", "R1", "R2", "R3"]
    # Cardigan fronts hang near the middle, a multiple of 24 needles from the front edge.
    for cols in (40, 85, 102, 109):
        for x0 in (0.0, float(cols)):
            v = view(cols, x0)
            assert max(v.number(0), v.number(cols - 1)) <= cols / 2 + 13
            assert (v.shape.needle_zero - v.shape.origin_col) % 24 == 1
    for mirror in (False, True):
        v = view(41, 20.5, mirror)
        for b in v.heavy_cols(1, 40):       # ten needles between heavy lines
            assert v.number(b) % 10 in (0, 1) and v.number(b - 1) % 10 in (0, 1)


def test_heavy_line_after_every_ten_rows():
    s = PanelShape("p", "P", np.ones((30, 12), bool), 6.0, 0, Gauge(30, 30))
    v = export._View(s, np.zeros((30, 12), np.int16), False)
    pal = {0: export._Entry((200, 200, 200), "", "x", "")}
    im, xs, ys = export._draw_cells(v, 0, 30, 0, 12, 14, 14, pal, False, True)
    column = np.asarray(im)[:, 7 + 14, 0]
    dark = {r for r in range(1, 30) if column[ys[r]] < 100}
    assert dark == {10, 20}


def test_png_files(tmp_path):
    d, shapes, ras = garment()
    f = tmp_path / "a.png"
    export.export_png(d, "front", shapes["front"], ras["front"], f)
    a = export.chart_image(d, "front", shapes["front"], ras["front"])
    with Image.open(f) as im:
        assert im.format == "PNG" and im.size == a.size and im.convert("RGB").tobytes() == a.tobytes()
    b = export.chart_image(d, d.panels["front"], shapes["front"], ras["front"], mirror=True)
    assert a.size == b.size and a.tobytes() != b.tobytes()
    for cell in (1, 3, 16):
        for grid in (True, False):
            export.chart_image(d, "back", shapes["back"], ras["back"], cell=cell, grid=grid)
    with pytest.raises(OSError):
        export.export_png(d, "front", shapes["front"], ras["front"], tmp_path / "no" / "a.png")


def pdf_pages(data: bytes) -> list[np.ndarray]:
    out = []
    for m in re.finditer(rb"/Width (\d+) /Height (\d+) .*?/Length (\d+) >>\nstream\n", data):
        w, h, n = map(int, m.groups())
        out.append(np.frombuffer(zlib.decompress(data[m.end():m.end() + n]), np.uint8).reshape(h, w, 3))
    return out


def test_pdf(tmp_path, monkeypatch):
    labels = []
    start = export._Book.start
    monkeypatch.setattr(export._Book, "start", lambda self, label: (labels.append(label), start(self, label))[1])
    d, shapes, ras = garment(size="C")
    f = tmp_path / "a.pdf"
    export.export_pdf(d, shapes, ras, f, mirror=True)
    data = f.read_bytes()
    pages = pdf_pages(data)
    assert data.startswith(b"%PDF-1.4") and data.endswith(b"%%EOF\n")
    assert len(pages) == len(labels) and b"/Count %d " % len(pages) in data
    assert labels[0] == "Knitting pattern"
    for title in ("Back", "Front", "Left sleeve", "Right sleeve"):
        mine = [l for l in labels if l.startswith(title)]
        n = len(mine) - 2
        assert mine == [f"{title}: overview", f"{title}: shaping"] + [f"{title} {i}/{n}" for i in range(1, n + 1)]
    for p in pages:
        assert p.shape == (2339, 1654, 3)
        edge = np.concatenate([p[:40].ravel(), p[-40:].ravel(), p[:, :40].ravel(), p[:, -40:].ravel()])
        assert (edge == 255).all()          # nothing runs off the paper
    # every offset in the cross-reference table points at its object
    xref = int(re.search(rb"startxref\n(\d+)", data)[1])
    offsets = re.findall(rb"(\d{10}) 00000 n", data[xref:])
    assert all(data[int(o):].startswith(b"%d 0 obj" % i) for i, o in enumerate(offsets, 1))


def test_parts_cover_the_chart_with_overlap():
    for n in range(1, 400):
        for k in (12, 13, 50, 137):
            parts = export._parts(n, k)
            assert parts[0][0] == 0 and parts[-1][1] == n
            assert all(0 < b - a <= k for a, b in parts)
            assert all(b - c == export.OVERLAP_CELLS for (_, b), (c, _) in zip(parts, parts[1:]))


def test_pdf_with_awkward_designs(tmp_path):
    """Extreme gauges, many colours, ids without a colour, long names; nothing over the margins."""
    d, *_ = garment(size="A", garment="cardigan")
    d.name = "Donaudampfschifffahrtsgesellschaft" * 9
    d.notes = "x" * 3000 + "\n\n" + "notes " * 900
    for i in range(80):
        d.add_colour("Łódź ß 毛 " * 12, "#%02x4080" % i)
    for st, rows in ((31, 44), (20, 90), (90, 20)):
        shapes = {n: PanelShape(s.name, s.title, s.mask, s.x0, s.welt_rows, Gauge(st, rows), s.markers,
                                ["A warning that is shown on the cover."])
                  for n, s in d.shapes().items() if n in ("back", "left_front")}
        rng = np.random.default_rng(0)
        ras = {n: np.where(s.mask, rng.integers(0, 90, s.mask.shape), NONE).astype(np.int16) for n, s in shapes.items()}
        export.export_pdf(d, shapes, ras, tmp_path / "a.pdf")
        for p in pdf_pages((tmp_path / "a.pdf").read_bytes()):
            assert (p[:, :60] == 255).all() and (p[:, -60:] == 255).all()
            assert (p[:60] == 255).all() and (p[-60:] == 255).all()
            assert (p[export._Book.BOTTOM + 6:-MARGIN_FOOTER] == 255).all()


MARGIN_FOOTER = export.MARGIN + 24


def test_text_without_glyphs_is_readable():
    assert export._clean("Crème brûlée, Łódź, straße") == "Creme brulee, Lodz, strasse"
    assert export._clean("a\n\tb\x00c") == "a bc" and export._clean("毛") == "?"
    assert export._clean("e\u0301") == "e"
    f = export._font(20)
    assert " ".join(export._wrap("one two three four", f, 80)) == "one two three four"
    assert "".join(export._wrap("x" * 200, f, 100)) == "x" * 200
    assert all(export._width(l, f) <= 100 for l in export._wrap("x" * 200, f, 100))


def test_punchcard_png(tmp_path):
    card = np.zeros((36, 24), bool)
    card[0, 2] = True
    export.export_punchcard_png(card, tmp_path / "a.png")
    a = np.asarray(Image.open(tmp_path / "a.png").convert("L")).astype(int)
    card[0, 2] = False
    export.export_punchcard_png(card, tmp_path / "b.png")
    b = np.asarray(Image.open(tmp_path / "b.png").convert("L")).astype(int)
    ys, xs = np.nonzero(a != b)                         # one hole: third column, bottom row
    left, top, s = 64, 98, 26
    assert left + 2 * s <= xs.min() and xs.max() < left + 3 * s
    assert top + 35 * s <= ys.min() and ys.max() < top + 36 * s
    export.export_punchcard_png((card, [{"main": 0, "contrast": 1}] * 36), tmp_path / "c.png")
    assert Image.open(tmp_path / "c.png").width > b.shape[1]
    export.export_punchcard_png((card, [{"main": 0, "contrast": 1}] * 36), tmp_path / "d.png",
                                {0: "Cream", 1: "Navy"}, "Diamonds", 33)
    assert Image.open(tmp_path / "d.png").tobytes() != Image.open(tmp_path / "c.png").tobytes()


@pytest.mark.parametrize("kind,ending", [("PNG", ".png"), ("JPEG", ".jpg"), ("GIF", ".gif"), ("BMP", ".bmp"),
                                         ("TIFF", ".tif"), ("WEBP", ".webp")])
def test_pictures_in_the_zip_can_be_opened_elsewhere(tmp_path, kind, ending):
    b = io.BytesIO()
    Image.new("RGB", (9, 6), "#24375c").save(b, kind)
    d = Design.new()
    d.images["k"] = b.getvalue()
    d.panels["front"].layers.append(ImageLayer(image_key="k", colours=[1]))
    save(d, tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        assert "images/k" + ending in z.namelist() and z.testzip() is None
    assert load(tmp_path / "a.zip").images == d.images


def test_files_from_the_first_version_still_open(tmp_path):
    """They were called .knit and stored pictures without an extension."""
    f, d = tmp_path / "old.knit", full_design()
    save(d, f)
    with zipfile.ZipFile(f) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    doc = json.loads(parts["design.json"])
    for key, name in doc["images"].items():
        parts[f"images/{key}"] = parts.pop(name)
        doc["images"][key] = f"images/{key}"
    parts["design.json"] = json.dumps(doc).encode()
    with zipfile.ZipFile(f, "w") as z:
        for n, b in parts.items():
            z.writestr(n, b)
    same(d, load(f))


def test_some_other_zip_is_not_called_damaged(tmp_path):
    with zipfile.ZipFile(tmp_path / "holiday.zip", "w") as z:
        z.writestr("photo.jpg", b"x")
    with pytest.raises(ProjectError, match="not a knitting design") as e:
        load(tmp_path / "holiday.zip")
    assert "damaged" not in str(e.value)
