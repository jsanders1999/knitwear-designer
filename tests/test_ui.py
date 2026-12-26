"""Drives the real main window without a screen, using real mouse and key events."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import io
import sys
import traceback

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from knitwear.design.model import NONE, FairIsleLayer, ImageLayer, Shape, StitchLayer, VectorLayer
from knitwear.garment.gauge import Swatch
from knitwear.ui import docks, mainwindow


@pytest.fixture(scope="session")
def app(tmp_path_factory):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("settings")))
    a = QApplication.instance() or QApplication([])
    yield a


@pytest.fixture
def win(app, monkeypatch, capfd):
    """The main window. Errors in event handlers do not stop Qt, so they are collected and fail the test."""
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *e: errors.append("".join(traceback.format_exception(*e))))
    w = mainwindow.MainWindow()
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    w.canvas.grab()
    yield w
    w.doc.undo.setClean()
    w.close()
    w.settings.remove("ghosts")
    w.settings.remove("ghost_depth")
    w.deleteLater()
    printed = capfd.readouterr().err
    assert not errors, errors[0]
    assert "Traceback" not in printed and "Error calling" not in printed, printed


def at(win, x, y) -> QPoint:
    q = win.canvas.to_widget(x, y)
    return QPoint(round(q.x()), round(q.y()))


def drag(win, *pts, mod=Qt.NoModifier):
    c = win.canvas
    QTest.mousePress(c, Qt.LeftButton, mod, at(win, *pts[0]))
    for a, b in zip(pts, pts[1:]):
        for k in range(1, 6):
            QTest.mouseMove(c, at(win, a[0] + (b[0] - a[0]) * k / 5, a[1] + (b[1] - a[1]) * k / 5))
    QTest.mouseRelease(c, Qt.LeftButton, mod, at(win, *pts[-1]))


def colour_at(win, x, y):
    r, c = win.canvas.cell_at(x, y)
    return int(win.doc.raster(win.state.panel)[r, c])


@pytest.mark.parametrize("tool", ["rect", "ellipse"])
def test_filled_shapes(win, tool):
    win.use_tool(tool)
    win.state.set_colour(2)
    drag(win, (-5, 10), (5, 20))
    assert colour_at(win, 0, 15) == 2 and colour_at(win, 8, 15) == 0
    win._undo(win.doc.undo.undo)
    assert colour_at(win, 0, 15) == 0 and not win.canvas.panel.layers
    win._undo(win.doc.undo.redo)
    assert colour_at(win, 0, 15) == 2


def test_line_freehand_and_thickness(win):
    win.state.thickness = 2.0
    win.use_tool("line")
    drag(win, (-10, 10), (10, 10))
    assert colour_at(win, 0, 10.7) == 1 and colour_at(win, 0, 11.6) == 0
    win.use_tool("freehand")
    drag(win, (-10, 20), (0, 25), (10, 20))
    layer = win.canvas.panel.layers[0]
    assert len(win.canvas.panel.layers) == 1 and [s.kind for s in layer.shapes] == ["line", "freehand"]
    assert colour_at(win, 0, 24.7) == 1


@pytest.mark.parametrize("finish", ["double", "enter", "right"])
def test_polygon_by_clicking(win, finish):
    win.use_tool("polygon")
    c = win.canvas
    for q in ((-8, 8), (8, 8)):
        QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, at(win, *q))
    last = at(win, 0, 24)
    QTest.mouseMove(c, last)
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, last)
    if finish == "double":
        QTest.mouseDClick(c, Qt.LeftButton, Qt.NoModifier, last)
    elif finish == "enter":
        QTest.keyClick(c, Qt.Key_Return)
    else:
        QTest.mouseClick(c, Qt.RightButton, Qt.NoModifier, last)
    shape = win.canvas.panel.layers[0].shapes[0]
    assert len(shape.points) == 3 and colour_at(win, 0, 14) == 1
    assert win.doc.undo.count() == 1


def test_escape_cancels_shape(win):
    win.use_tool("polygon")
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, 0, 10))
    QTest.keyClick(win.canvas, Qt.Key_Escape)
    assert not win.canvas.panel.layers and win.doc.undo.count() == 0


def test_select_move_resize_nudge_delete(win):
    win.use_tool("rect")
    drag(win, (-5, 10), (5, 20))
    win.use_tool("select")
    drag(win, (0, 15), (10, 15))
    assert colour_at(win, 10, 15) == 1 and colour_at(win, 2, 15) == 0
    drag(win, (15, 20), (17, 28))
    assert colour_at(win, 16, 26) == 1
    s = win.canvas.panel.layers[0].shapes[0]
    x = min(p[0] for p in s.points)
    QTest.keyClick(win.canvas, Qt.Key_Left)
    s = win.canvas.panel.layers[0].shapes[0]
    assert min(p[0] for p in s.points) == pytest.approx(x - win.canvas.shape.gauge.stitch_w)
    win.tools["select"].duplicate()
    assert len(win.canvas.panel.layers[0].shapes) == 2
    win.tools["select"].delete()
    assert len(win.canvas.panel.layers[0].shapes) == 1


def test_pencil_fill_eraser_picker(win):
    win.use_tool("pencil")
    win.state.set_colour(3)
    drag(win, (0, 10), (6, 10))
    assert colour_at(win, 3, 10) == 3 and isinstance(win.canvas.panel.layers[0], StitchLayer)
    win.use_tool("eraser")
    drag(win, (0, 10), (6, 10))
    assert colour_at(win, 3, 10) == 0
    win.use_tool("fill")
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, 0, 30))
    assert colour_at(win, -10, 5) == 3
    win.state.set_colour(1)
    win.use_tool("picker")
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, 0, 30))
    assert win.state.colour == 3


def test_fair_isle_repeats_follow_every_edit(win):
    win.layers.add_fairisle()
    layer = win.canvas.panel.layers[0]
    s = win.canvas.shape
    win.use_tool("pencil")
    win.state.set_colour(2)
    x, y = s.cell_to_cm(s.welt_rows + layer.start_row, s.origin_col)
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, x, y))
    layer = win.canvas.panel.layers[0]
    rows, cols = layer.motif.shape
    grid = win.doc.raster("front")
    band = grid[s.welt_rows + layer.start_row: s.welt_rows + layer.start_row + layer.height]
    assert (band == 2).sum() == 3 * len([c for c in range(s.cols) if (c - s.origin_col) % cols == 0])
    assert (band[:, :-cols] == band[:, cols:]).all()
    win.layers.cols.setCurrentIndex(win.layers.cols.findData(12))
    win.layers._resize()
    assert win.canvas.panel.layers[0].motif.shape == (8, 12)
    win.layers._whole()
    win.later.stop()
    win._slow_refresh()
    assert win.checks.count() >= 1


def test_swatch_sets_gauge_and_yarn_use(win):
    d = win.doc.design
    d.yarns[0].swatch = Swatch(20, 20, 60, 80, 8.0)      # 600 stitches per gram
    d.gauge_yarn_id = d.yarns[0].id
    win.doc.commit("Swatch", outline=True)
    assert win.canvas.shape.gauge.stitches == pytest.approx(30)
    win._slow_refresh()
    rows = win.yarns.table.rowCount()
    assert win.yarns.table.item(rows - 1, 2).text().endswith("g")
    g = win.garment
    assert g.gauge.currentData() == d.yarns[0].id
    cols = win.canvas.shape.cols
    g.scaling.setCurrentIndex(g.scaling.findData("keep_size"))
    g.apply()
    assert win.canvas.shape.cols != cols


def test_every_garment_choice(win):
    g = win.garment
    for t in range(g.template.count()):
        g.template.setCurrentIndex(t)
        g.apply()
        for garment in ("cardigan", "jumper"):
            g.garment.setCurrentIndex(g.garment.findData(garment))
            g.apply()
            for neck in ("round", "v", "rounded"):
                g.neck.setCurrentIndex(g.neck.findData(neck))
                g.apply()
                win.canvas.grab()
                win._slow_refresh()
                assert win.tabs.count() == (4 if garment == "jumper" else 5)


def test_artwork_scales_with_size(win):
    win.use_tool("rect")
    drag(win, (-10, 10), (10, 20))
    old = win.canvas.shape.width_cm
    g = win.garment
    g.size.setCurrentIndex(g.size.findData("A"))
    g.apply()
    pts = win.canvas.panel.layers[0].shapes[0].points
    f = win.canvas.shape.width_cm / old
    assert abs(pts[0][0] - pts[1][0]) == pytest.approx(20 * f, abs=0.3)
    n = pts[1][1]
    g.body.setValue(5)
    assert win.canvas.panel.layers[0].shapes[0].points[1][1] == n


def test_image_import(win, monkeypatch):
    im = Image.new("RGB", (60, 40), "#efe6d2")
    im.paste("#24375c", (0, 0, 30, 40))
    b = io.BytesIO()
    im.save(b, "PNG")
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", lambda self: QDialog.Accepted)
    win.place_image(b.getvalue(), 60, 40, "blocks")
    l = win.canvas.panel.layers[0]
    assert isinstance(l, ImageLayer)
    y = l.y + l.h / 2
    assert colour_at(win, l.x + l.w * .25, y) == 1 and colour_at(win, l.x + l.w * .75, y) == 0
    drag(win, (l.x + l.w / 2, y), (l.x + l.w / 2 + 3, y))
    assert win.canvas.panel.layers[0].x == pytest.approx(l.x, abs=3.5)


def test_copy_mirrored_to_back(win):
    win.use_tool("rect")
    drag(win, (5, 10), (15, 20))
    win.copy_to(["back"], True, True, True)
    win.tabs.setCurrentIndex([win.tabs.tabData(i) for i in range(4)].index("back"))
    assert win.state.panel == "back"
    assert colour_at(win, -10, 15) == 1 and colour_at(win, 10, 15) == 0


def test_purl_side_view_keeps_mouse_and_picture_together(win):
    win.canvas.set_flip(True)
    win.use_tool("rect")
    drag(win, (5, 10), (15, 20))
    assert colour_at(win, 10, 15) == 1
    q = win.canvas.to_widget(10, 15)
    img = win.canvas.grab().toImage()
    ratio = img.devicePixelRatio()
    px = img.pixelColor(int(q.x() * ratio) + 2, int(q.y() * ratio) + 2)
    assert px.blue() > px.red()      # navy


def test_undo_during_drag_is_safe(win):
    win.use_tool("pencil")
    c = win.canvas
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, at(win, 0, 10))
    win._undo(win.doc.undo.undo)
    QTest.mouseMove(c, at(win, 3, 10))
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, at(win, 3, 10))
    assert colour_at(win, 3, 10) == 0


def test_layer_list_edits(win):
    win.use_tool("rect")
    drag(win, (-5, 10), (5, 20))
    it = win.layers.list.item(0)
    it.setCheckState(Qt.Unchecked)
    assert colour_at(win, 0, 15) == 0
    win.layers.list.item(0).setText("Cloud")
    assert win.canvas.panel.layers[0].name == "Cloud"
    win.layers._remove()
    assert not win.canvas.panel.layers


def test_save_open_export(win, tmp_path, monkeypatch):
    win.use_tool("ellipse")
    drag(win, (-5, 10), (5, 20))
    win.layers.add_fairisle()
    p = str(tmp_path / "a.zip")
    before = {n: g.copy() for n, g in win.doc.rasters().items()}
    assert win._write(p) and win.doc.undo.isClean()
    win.doc.open(mainwindow.Design.new())
    win.open_path(p)
    for n, g in win.doc.rasters().items():
        assert (g == before[n]).all()
    monkeypatch.setattr(win, "_ask_side", lambda: True)
    errors = []
    monkeypatch.setattr(win, "_error", lambda *a: errors.append(a))
    for f, name in ((win.export_pdf, "a.pdf"), (win.export_png, "a.png"), (win.export_card, "c.png")):
        monkeypatch.setattr(win, "_ask", lambda *a, name=name: str(tmp_path / name))
        win.state.layer_id = win.canvas.panel.layers[-1].id
        f()
        assert (tmp_path / name).stat().st_size > 500
    assert not errors


def test_broken_file_gives_message(win, tmp_path, monkeypatch):
    p = tmp_path / "x.zip"
    p.write_bytes(b"nonsense")
    errors = []
    monkeypatch.setattr(win, "_error", lambda t, e: errors.append(str(e)))
    win.open_path(str(p))
    assert errors and errors[0]


def test_cardigan_fronts_mirror_exactly(win):
    g = win.garment
    g.garment.setCurrentIndex(g.garment.findData("cardigan"))
    g.apply()
    win.tabs.setCurrentIndex([win.tabs.tabData(i) for i in range(5)].index("left_front"))
    win.use_tool("pencil")
    drag(win, (5, 10), (12, 14))
    win.layers.add_fairisle()
    win.copy_to(["right_front"], True, True, True)
    a, b = win.doc.raster("left_front"), win.doc.raster("right_front")
    assert (a == b[:, ::-1]).all() and (a == 1).any()
    win.mirror_panel()
    assert ((win.doc.raster("left_front") == 1).sum() > 0)


# ---- problems found in review ----------------------------------------------------------------

def cell(win, r, c) -> QPoint:
    return at(win, *win.canvas.shape.cell_to_cm(r, c))


def add_diamonds(win):
    win.layers.add_fairisle()
    s = win.canvas.shape
    return win.canvas.panel.layers[-1], s.welt_rows + 10, s.origin_col


def repeats(win, colour):
    """Stitches of a colour in the band, and whether the band is still a strict repeat of 8."""
    band = win.doc.raster("front")[32:56]
    return int((band == colour).sum()), bool((band[:, 8:] == band[:, :-8]).all())


def test_stitches_and_fill_follow_the_repeat_on_the_chart(win, tmp_path, monkeypatch):
    l, r, c = add_diamonds(win)
    monkeypatch.setattr(mainwindow.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "a.zip"), ""))
    assert win.save()
    win.open_path(str(tmp_path / "a.zip"))
    assert win.state.layer_id == win.canvas.panel.layers[-1].id
    for select in (lambda: None, lambda: setattr(win.state, "layer_id", None)):
        select()
        win.state.set_colour(2)
        win.use_tool("pencil")
        QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, cell(win, r, c))
        n, strict = repeats(win, 2)
        assert n >= 63 and strict and len(win.canvas.panel.layers) == 1
        win._undo(win.doc.undo.undo)
    win.use_tool("fill")
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, cell(win, r + 3, c + 3))      # inside a diamond
    n, strict = repeats(win, 2)
    assert n > 400 and strict and len(win.canvas.panel.layers) == 1
    win._slow_refresh()
    assert not any("other artwork" in win.checks.item(i).text() for i in range(win.checks.count()))


def test_a_stitches_layer_still_changes_one_stitch(win):
    _, r, c = add_diamonds(win)
    win.layers._add(StitchLayer(name="Loose"))
    win.state.set_colour(2)
    win.use_tool("pencil")
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, cell(win, r, c))
    assert (win.doc.raster("front") == 2).sum() == 1
    win._slow_refresh()
    assert any("other artwork changes 1 stitch " in win.checks.item(i).text() for i in range(win.checks.count()))


def test_clicks_beside_the_panel_leave_the_motif_alone(win):
    l, r, c = add_diamonds(win)
    before = l.motif.copy()
    win.use_tool("pencil")
    win.state.set_colour(3)
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, cell(win, r, -4))
    assert (l.motif == before).all() and not (win.doc.raster("front") == 3).any()


def test_erasing_a_motif_uses_its_own_background(win):
    l, r, c = add_diamonds(win)
    win.canvas.panel.base_colour = 3
    win.doc.commit("Panel colour")
    win.use_tool("eraser")
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, cell(win, r, c + 3))
    assert l.motif[0, 3] == 0 and not (l.motif == 3).any()


def test_whole_panel_fits_every_panel_and_size(win):
    add_diamonds(win)
    win.layers._whole()
    win.copy_to(["back", "left_sleeve", "right_sleeve"], False, True, True)
    win.garment.size.setCurrentIndex(9)
    win.garment.apply()
    for n, s in win.doc.shapes.items():
        l = win.doc.design.panels[n].layers[0]
        assert l.panel_rows(s) == range(s.welt_rows, s.rows), n
        wide = win.doc.raster(n)[s.welt_rows:][s.mask[s.welt_rows:].sum(axis=1) >= 24]
        assert all((row == 1).any() for row in wide), n


def test_settings_for_the_next_shape_leave_the_last_one_alone(win):
    win.use_tool("rect")
    drag(win, (-10, 10), (-2, 20))
    win.options.thick.setValue(3)
    win.options.fill.setChecked(False)
    s = win.canvas.panel.layers[0].shapes[0]
    assert s.thickness_cm == 1.0 and s.fill == 1
    win.use_tool("select")
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, -6, 15))
    win.options.thick.setValue(2)
    assert win.canvas.panel.layers[0].shapes[0].thickness_cm == 2.0


def test_an_unfinished_polygon_is_finished_before_a_panel_is_used(win, app):
    win.activateWindow()
    app.processEvents()
    win.use_tool("polygon")
    for p in ((-10, 10), (0, 10), (0, 20)):
        QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, *p))
    from PySide6.QtGui import QFocusEvent
    from PySide6.QtCore import QEvent
    app.sendEvent(win.canvas, QFocusEvent(QEvent.FocusOut, Qt.MouseFocusReason))
    assert win.canvas.tool.current is None and win.doc.undo.undoText() == "Polygon"
    assert len(win.canvas.panel.layers[0].shapes[0].points) == 3


def test_commit_after_the_design_was_replaced(win):
    win.use_tool("rect")
    QTest.mousePress(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, -5, 10))
    QTest.mouseMove(win.canvas, at(win, 5, 20))
    win.doc.rollback()
    QTest.mouseRelease(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, 5, 20))
    win.options.refresh()
    assert not win.canvas.panel.layers and not win.doc.undo.canUndo()


def test_outline_colour_that_no_longer_exists(win):
    c = win.doc.design.add_colour("Pink", "#ff00ff")
    win.doc.commit("Add colour")
    win.state.outline = c.id
    win._undo(win.doc.undo.undo)
    assert win.state.outline == NONE


def test_swatch_in_the_yarn_panel_rescales_the_artwork(win, monkeypatch):
    win.use_tool("rect")
    drag(win, (-10, 10), (10, 30))
    before = (win.doc.raster("front") == 1).sum()

    def fill_in(dlg):
        dlg.plain.setChecked(True)
        for w, v in ((dlg.plain.st, 24), (dlg.plain.rw, 34)):
            w.setValue(v)
        return True
    monkeypatch.setattr(docks.YarnDialog, "exec", fill_in)
    win.yarns.edit()
    assert win.doc.design.gauge().stitches != 31
    assert abs((win.doc.raster("front") == 1).sum() - before) < 0.04 * before
    win._undo(win.doc.undo.undo)
    assert (win.doc.raster("front") == 1).sum() == before


def test_a_number_that_is_still_being_typed_is_saved(win, app, tmp_path, monkeypatch):
    from knitwear.storage import project
    box = win.garment.body
    monkeypatch.setattr(QApplication, "focusWidget", staticmethod(lambda: box))
    box.lineEdit().setText(box.locale().toString(5.0, "f", 1) + " cm")
    monkeypatch.setattr(mainwindow.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "a.zip"), ""))
    assert win.save()
    assert project.load(tmp_path / "a.zip").garment.body_adjust_cm == 5.0


def test_nothing_is_recorded_when_nothing_changed(win):
    win.doc.commit("Nothing")
    win.garment.apply()
    assert not win.doc.undo.canUndo() and win.doc.undo.isClean()


def test_image_shrinks_when_a_corner_is_pulled_sideways(win):
    win.canvas.panel.layers.append(ImageLayer(image_key="k", x=-10, y=10, w=20, h=20, colours=[1]))
    win.doc.commit("Image")
    l = win.canvas.panel.layers[0]
    win.use_tool("select")
    win.state.selection = [(l.id, None)]
    drag(win, (10, 30), (4, 30))
    assert l.w == pytest.approx(l.h) and 15 < l.w < 18 and (l.x, l.y) == (-10, 10)


def test_flat_shape_does_not_explode(win):
    win.use_tool("polyline")
    for p in ((-10, 20), (0, 20), (10, 20)):
        QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, *p))
    win.canvas.tool.finish()
    s = win.canvas.panel.layers[0].shapes[0]
    y = s.points[0][1]
    s.points = [(x, y) for x, _ in s.points]
    s.kind = "freehand"
    win.doc.commit("Flat")
    win.use_tool("select")
    win.state.selection = [(win.canvas.panel.layers[0].id, 0)]
    for mod in (Qt.NoModifier, Qt.ShiftModifier):
        x = max(x for x, _ in s.points)
        drag(win, (x, y), (x + 3, y + 2), mod=mod)
        assert all(abs(a) < 30 and abs(b - y) < 5 for a, b in s.points)


def test_drawing_on_a_covered_welt_says_so(win):
    win.canvas.panel.welt_colour = 2
    win.doc.commit("Welt")
    said = []
    win.canvas.message.connect(said.append)
    for tool in ("pencil", "fill"):
        win.use_tool(tool)
        QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, cell(win, 5, 80))
    assert len(said) == 2 and not win.canvas.panel.layers


def test_motif_editor_is_large_enough_for_a_card(win, app):
    l, *_ = add_diamonds(win)
    l.motif = np.zeros((40, 24), np.int16)
    win.doc.commit("Large motif")
    app.processEvents()
    w, h = win.layers.motif._cell()
    assert w > 10 and h > 6 and win.layers.motif.height() >= 40 * h


def test_a_long_undo_history_stays_small(win):
    """A crash of the whole desktop taught us to look at this."""
    import tracemalloc
    from knitwear.design.model import Shape
    layer = VectorLayer()
    win.canvas.panel.layers.append(layer)
    pts = [(x / 10 - 15, 20 + (x % 7) / 10) for x in range(300)]
    for k in range(50):
        layer.shapes.append(Shape("freehand", list(pts), 1))
    win.doc.commit("Start")
    tracemalloc.start()
    for k in range(100):
        layer.shapes.append(Shape("freehand", list(pts), 1))
        win.doc.commit("Stroke")
    used = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    assert used < 10e6                  # full copies took 200 MB
    for _ in range(100):
        win.doc.undo.undo()
    assert len(win.canvas.panel.layers[0].shapes) == 50


@pytest.mark.parametrize("a,b", [((30, 40), (60, 100)), ((60, 100), (30, 40)), ((30, 100), (30, 40))])
def test_rectangle_includes_the_stitches_under_the_pointer(win, a, b):
    s = win.canvas.shape
    win.use_tool("rect")
    for fa, fb in ((0.1, 0.9), (0.9, 0.1)):
        pts = [((c + f - s.x0) * s.gauge.stitch_w, (r + f - s.welt_rows) * s.gauge.row_h) for (r, c), f in ((a, fa), (b, fb))]
        win.canvas.zoom(8)
        win.canvas.offset = QPointF(600, 500)
        drag(win, *pts)
        rows, cols = np.nonzero(win.doc.raster("front") == 1)
        assert (rows.min(), rows.max()) == (min(a[0], b[0]), max(a[0], b[0]))
        assert (cols.min(), cols.max()) == (min(a[1], b[1]), max(a[1], b[1]))
        win._undo(win.doc.undo.undo)
        win.canvas.fit()


# ---- selecting several things with a box -----------------------------------------------------

def three_shapes(win):
    """A rectangle and a line in one layer, and an image in another."""
    from knitwear.design.model import Shape
    v = VectorLayer(shapes=[Shape("rect", [(-20, 10), (-15, 15)], NONE, 1), Shape("line", [(-10, 10), (-5, 15)], 2)])
    i = ImageLayer(image_key="k", x=0, y=10, w=5, h=5, colours=[1])
    win.canvas.panel.layers += [v, i]
    win.doc.commit("Start")
    win.use_tool("select")
    return v, i


def colour_near(win, x, y):
    img = win.canvas.grab().toImage()
    q, k = win.canvas.to_widget(x, y), img.devicePixelRatio()
    return img.pixelColor(int(q.x() * k), int(q.y() * k))


def test_box_is_drawn_and_selects_while_dragging(win):
    v, i = three_shapes(win)
    c = win.canvas
    plain = colour_near(win, -12.4, 12.3)
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, at(win, -22, 8))
    QTest.mouseMove(c, at(win, -12, 17))
    assert win.state.selection == [(v.id, 0)]
    shown = colour_near(win, -12.4, 12.3)
    assert shown != plain and shown.red() - shown.green() > plain.red() - plain.green()
    QTest.mouseMove(c, at(win, 6, 17))
    assert win.state.selection == [(v.id, 0), (v.id, 1), (i.id, None)]
    QTest.mouseMove(c, at(win, -3, 17))
    assert win.state.selection == [(v.id, 0), (v.id, 1)]
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, at(win, -3, 17))
    assert win.state.selection == [(v.id, 0), (v.id, 1)] and colour_near(win, -12.4, 12.3) == plain
    assert win.doc.undo.count() == 1 and win.state.layer_id == v.id


def test_a_box_in_any_direction_and_from_the_purl_side(win):
    v, i = three_shapes(win)
    for flip in (False, True):
        win.canvas.set_flip(flip)
        for a, b in (((-22, 8), (6, 17)), ((6, 17), (-22, 8)), ((6, 8), (-22, 17))):
            win.state.selection = []
            drag(win, a, b)
            assert len(win.state.selection) == 3


def test_a_group_is_moved_nudged_recoloured_duplicated_and_deleted(win):
    three_shapes(win)
    drag(win, (-22, 8), (6, 17))

    def where():
        v, i = win.canvas.panel.layers[:2]
        return [*v.shapes[0].points, *v.shapes[1].points, (i.x, i.y)]
    a = where()
    drag(win, (-18, 12), (-18, 22))
    assert all(q[1] - p[1] == pytest.approx(10, abs=0.2) and abs(q[0] - p[0]) < 0.01 for p, q in zip(a, where()))
    assert len(win.state.selection) == 3 and win.doc.undo.undoText() == "Move"
    win._undo(win.doc.undo.undo)
    assert where() == a and len(win.state.selection) == 3
    QTest.keyClick(win.canvas, Qt.Key_Right)
    assert all(q[0] > p[0] for p, q in zip(a, where()))
    win._undo(win.doc.undo.undo)
    win.state.set_colour(3)
    win.options.recolour.click()
    s = win.canvas.panel.layers[0].shapes
    assert s[0].fill == 3 and s[1].stroke == 3
    assert not win.options.up.isEnabled()
    win.tools["select"].duplicate()
    ls = win.canvas.panel.layers
    assert len(ls[0].shapes) == 4 and len(ls) == 3 and ls[1].id != ls[2].id
    assert win.state.selection == [(ls[0].id, 2), (ls[0].id, 3), (ls[2].id, None)]
    win.tools["select"].delete()
    assert len(win.canvas.panel.layers[0].shapes) == 2 and len(win.canvas.panel.layers) == 2
    win._undo(win.doc.undo.undo)
    assert len(win.canvas.panel.layers[0].shapes) == 4 and len(win.canvas.panel.layers) == 3


def test_shift_adds_and_removes(win):
    v, i = three_shapes(win)
    click = lambda x, y, m=Qt.NoModifier: QTest.mouseClick(win.canvas, Qt.LeftButton, m, at(win, x, y))
    click(-18, 12)
    click(2, 12, Qt.ShiftModifier)
    assert win.state.selection == [(v.id, 0), (i.id, None)]
    click(-18, 12, Qt.ShiftModifier)
    assert win.state.selection == [(i.id, None)]
    drag(win, (-22, 8), (-3, 17), mod=Qt.ShiftModifier)
    assert len(win.state.selection) == 3
    click(-18, 12)                                  # one of several: only that one stays
    assert win.state.selection == [(v.id, 0)]
    click(-25, 30)
    assert win.state.selection == [] and win.doc.undo.count() == 1


def test_shift_drag_starts_a_box_on_top_of_an_image(win):
    v, i = three_shapes(win)
    i.x, i.y, i.w, i.h = -26, 0, 52, 50
    win.canvas.panel.layers.reverse()
    win.doc.commit("Large image underneath")
    drag(win, (-22, 8), (-3, 17), mod=Qt.ShiftModifier)
    assert win.state.selection == [(v.id, 0), (v.id, 1)]
    assert (win.canvas.panel.layers[0].x, win.doc.undo.count()) == (-26, 2)


def test_escape_and_undo_during_a_box(win):
    v, _ = three_shapes(win)
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, -18, 12))
    QTest.mousePress(win.canvas, Qt.LeftButton, Qt.ShiftModifier, at(win, -11, 8))
    QTest.mouseMove(win.canvas, at(win, 6, 17))
    assert win.tools["select"].drag
    QTest.keyClick(win.canvas, Qt.Key_Escape)
    assert win.state.selection == [(v.id, 0)] and win.tools["select"].drag is None
    QTest.mouseRelease(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, 6, 17))
    QTest.mousePress(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, -22, 8))
    QTest.mouseMove(win.canvas, at(win, 6, 17))
    win._undo(win.doc.undo.undo)
    QTest.mouseMove(win.canvas, at(win, 8, 18))
    QTest.mouseRelease(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, 8, 18))
    win.canvas.grab()
    assert not win.canvas.panel.layers and win.tools["select"].items() == []


def test_an_empty_box_explains_itself(win):
    win.use_tool("pencil")
    QTest.mouseClick(win.canvas, Qt.LeftButton, Qt.NoModifier, at(win, 0, 10))
    win.use_tool("select")
    said = []
    win.canvas.message.connect(said.append)
    drag(win, (-3, 7), (3, 13))
    assert len(said) == 1 and "completely inside" in said[0]


def test_outline_of_what_a_click_would_select(win, app):
    v, i = three_shapes(win)
    QTest.mouseMove(win.canvas, at(win, 2, 12))
    assert win.tools["select"].hover == (i.id, None)
    from PySide6.QtCore import QEvent
    app.sendEvent(win.canvas, QEvent(QEvent.Leave))
    assert win.tools["select"].hover is None


# ---- size of an imported image ---------------------------------------------------------------

def picture(w, h):
    im = Image.new("RGB", (w, h), "#efe6d2")
    im.paste("#24375c", (0, 0, w // 2, h))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue(), w, h, "picture"


@pytest.mark.parametrize("garment,panel", [("jumper", "front"), ("jumper", "left_sleeve"), ("cardigan", "left_front")])
def test_image_starts_as_wide_as_the_panel(win, monkeypatch, garment, panel):
    win.garment.garment.setCurrentIndex(["jumper", "cardigan"].index(garment))
    win.garment.apply()
    win.state.panel = panel
    win.refresh()
    seen = []
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", lambda d: seen.append(
        (d.width.value(), d.height.value(), d.size_note.text())) or QDialog.Accepted)
    win.place_image(*picture(60, 40))
    s, l = win.canvas.shape, win.canvas.panel.layers[-1]
    assert l.w == pytest.approx(s.width_cm) and l.h == pytest.approx(s.width_cm * 2 / 3)
    assert seen[0][0] == pytest.approx(s.width_cm, abs=.06) and f"{s.cols} stitches" in seen[0][2]
    from knitwear.design.raster import layer_cells
    r, c = np.nonzero(layer_cells(l, s, win.doc.design) != NONE)
    assert (c.min(), c.max()) == (0, s.cols - 1)


def test_image_size_is_chosen_while_importing(win, monkeypatch):
    def use(d):
        d.width.setValue(20)
        assert d.height.value() == 10 and "62 stitches × 44 rows" in d.size_note.text()
        d.height.setValue(15)
        assert d.width.value() == 30 and d.layer.w == pytest.approx(30)
        return QDialog.Accepted
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", use)
    win.place_image(*picture(80, 40))
    l, s = win.canvas.panel.layers[0], win.canvas.shape
    assert (l.w, l.h) == (pytest.approx(30), pytest.approx(15))
    assert l.x + l.w / 2 == pytest.approx((s.cols / 2 - s.x0) * s.gauge.stitch_w)
    assert l.y + l.h / 2 == pytest.approx(s.body_cm / 2)


def test_tall_image_warns_and_can_be_fitted(win, monkeypatch):
    s, notes = win.canvas.shape, []

    def use(d):
        notes.append(d.size_note.text())
        next(b for b in d.findChildren(docks.QPushButton) if b.text() == "Fit inside the front").click()
        notes.append(d.size_note.text())
        return QDialog.Accepted
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", use)
    win.place_image(*picture(40, 90))
    l = win.canvas.panel.layers[0]
    assert "Sticks out of the front" in notes[0] and "Sticks" not in notes[1]
    assert l.h == pytest.approx(s.body_cm) and l.y == pytest.approx(0) and l.w < s.width_cm


def test_the_preview_is_what_the_chart_shows(win, monkeypatch):
    from knitwear.ui.widgets import cells_image
    add_diamonds(win)
    seen = []

    def use(d):
        d.width.setValue(33.3)
        for _ in range(100):                # the preview follows a moment later
            QTest.qWait(30)
            if not d.later.isActive():
                break
        seen.append(d.preview.pixmap().toImage())
        d.alone.setChecked(True)
        assert d.preview.pixmap().width() == d.PREVIEW[0]
        return QDialog.Accepted
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", use)
    win.place_image(*picture(60, 40))
    win.edit_image(win.canvas.panel.layers[-1])         # nothing typed but the same width
    chart = cells_image(win.doc.raster("front"), win.doc.design.colours)
    for img in seen:
        for r in range(4, chart.height(), 17):
            for c in range(3, chart.width(), 13):
                q = img.pixelColor(int((c + .5) * img.width() / chart.width()), int((r + .5) * img.height() / chart.height()))
                assert q.rgba() == chart.pixelColor(c, r).rgba() or q.alpha() == chart.pixelColor(c, r).alpha() == 0


def test_editing_an_image_keeps_place_and_stretch(win, monkeypatch):
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", lambda d: QDialog.Accepted)
    win.place_image(*picture(60, 40))
    l = win.canvas.panel.layers[0]
    l.x, l.y, l.w, l.h = -7.123, 3.21, 12.3456, 30.0
    win.doc.commit("Stretched")
    n = win.doc.undo.count()
    win.edit_image(l)
    assert (l.x, l.y, l.w, l.h) == (-7.123, 3.21, 12.3456, 30.0) and win.doc.undo.count() == n
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", lambda d: d.height.setValue(15) or QDialog.Accepted)
    win.edit_image(l)
    assert l.w == pytest.approx(12.3456 / 2) and l.x + l.w / 2 == pytest.approx(-7.123 + 12.3456 / 2)
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", lambda d: d.height.setValue(5) or QDialog.Rejected)
    win.edit_image(l)
    assert l.h == pytest.approx(15)


# ---- pop-up windows --------------------------------------------------------------------------

def press_in_popup(what):
    from PySide6.QtCore import QTimer

    def go():
        d = QApplication.activeModalWidget()
        d.repaint()
        limits.append((d.maximumWidth(), d.maximumHeight()))
        what(d)
    limits = []
    QTimer.singleShot(50, go)
    return limits


def test_closing_asks_first(win, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    win.use_tool("rect")
    drag(win, (-5, 10), (5, 20))
    n = press_in_popup(lambda d: d.button(QMessageBox.Cancel).click())
    assert win.confirm_discard() is False and n == [(16777215, 16777215)]
    press_in_popup(lambda d: d.button(QMessageBox.Discard).click())
    assert win.confirm_discard() is True and not win.doc.undo.isClean()
    win.doc.path = str(tmp_path / "a.zip")
    press_in_popup(lambda d: d.button(QMessageBox.Save).click())
    assert win.confirm_discard() is True and (tmp_path / "a.zip").exists()


def test_other_popups(win):
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QMessageBox
    from knitwear.ui import ask
    press_in_popup(lambda d: (d.setTextValue("Purl"), d.accept()))
    assert ask.choose(win, "t", "l", ["Right", "Purl"], 0) == 1
    press_in_popup(lambda d: d.reject())
    assert win._ask_side() is None
    press_in_popup(lambda d: (d.setTextValue(" Sea "), d.accept()))
    win.colours.rename()
    assert win.doc.design.colour(win.state.colour).name == "Sea"
    press_in_popup(lambda d: (d.setCurrentColor(QColor("#102030")), d.accept()))
    win.colours.edit()
    assert win.doc.design.colour(win.state.colour).hex == "#102030"
    press_in_popup(lambda d: d.reject())
    win.colours.add()
    assert len(win.doc.design.colours) == 4
    press_in_popup(lambda d: d.button(QMessageBox.Yes).click())
    assert ask.confirm(win, "t", "Replace?") is True
    win.state.set_colour(0)                         # in use, so it cannot be deleted
    for job in (win.colours.remove, win.export_card, lambda: win._error("t", ValueError("x"))):
        n = press_in_popup(lambda d: d.accept())
        job()
        assert n


# ---- found in the second review --------------------------------------------------------------

def test_drawn_shapes_are_selected_when_select_is_chosen(win):
    for tool in ("rect", "line"):
        win.use_tool(tool)
        drag(win, (-10, 10), (-2, 18))
        win.canvas.grab()
    win.use_tool("select")
    l = win.canvas.panel.layers[0]
    assert win.state.selection == [(l.id, 1)]
    win.canvas.grab()
    a = list(l.shapes[0].points)
    drag(win, (-9, 16), (-9, 26))
    assert l.shapes[0].points != a and win.state.selection == [(l.id, 0)]
    win.tools["select"].delete()
    assert len(l.shapes) == 1


def test_another_layer_can_be_picked_right_after_drawing(win):
    add_diamonds(win)
    win.use_tool("rect")
    drag(win, (-10, 10), (-2, 18))
    fair = next(r for r in range(2) if win.layers.list.item(r).text() == "Fair isle")
    win.layers.list.setCurrentRow(fair)
    assert isinstance(win.layers.layer(), FairIsleLayer) and win.state.selection == []


def test_shift_click_near_a_corner(win):
    from knitwear.design.model import Shape
    v = VectorLayer(shapes=[Shape("rect", [(-10, 10), (-9.4, 10.6)], NONE, 1), Shape("rect", [(-9.2, 10), (0, 18)], NONE, 2)])
    win.canvas.panel.layers.append(v)
    win.doc.commit("Start")
    win.use_tool("select")
    click = lambda x, y, m=Qt.NoModifier: QTest.mouseClick(win.canvas, Qt.LeftButton, m, at(win, x, y))
    click(-9.7, 10.3)
    assert win.state.selection == [(v.id, 0)]
    click(-9.7, 10.3, Qt.ShiftModifier)
    assert win.state.selection == []
    click(-9.7, 10.3)
    click(-9, 10.3, Qt.ShiftModifier)
    assert win.state.selection == [(v.id, 0), (v.id, 1)] and win.doc.undo.count() == 1


def test_duplicates_keep_their_stacking_order(win):
    from knitwear.design.model import Shape
    v = VectorLayer(shapes=[Shape("rect", [(-10, 10), (0, 20)], NONE, 1), Shape("rect", [(-6, 14), (4, 24)], NONE, 2)])
    win.canvas.panel.layers.append(v)
    win.doc.commit("Start")
    win.state.selection = [(v.id, 1), (v.id, 0)]        # the top one was clicked first
    win.tools["select"].duplicate()
    assert [s.fill for s in v.shapes] == [1, 2, 1, 2]


def test_undo_never_leaves_the_wrong_shape_selected(win):
    v, i = three_shapes(win)
    sel = win.tools["select"]
    win.state.selection = [(v.id, 0)]
    sel.restack(True)
    win._undo(win.doc.undo.undo)
    assert win.state.selection == []
    v = win.canvas.panel.layers[0]
    win.state.selection = [(v.id, 0)]
    sel.duplicate()
    win._undo(win.doc.undo.undo)
    assert win.state.selection == []
    drag(win, (10, 30), (14, 34), mod=Qt.ShiftModifier)
    assert win.state.selection == []


def test_portrait_image_stays_off_the_welt(win, monkeypatch):
    notes = []
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", lambda d: notes.append(d.size_note.text()) or QDialog.Accepted)
    win.place_image(*picture(30, 40))
    s, l = win.canvas.shape, win.canvas.panel.layers[0]
    welt = win.doc.raster("front")[:s.welt_rows]
    assert l.y == 0 and set(np.unique(welt)) == {0} and "not knitted" in notes[0]
    l.y = -4
    win.doc.commit("Lower")
    win.edit_image(l)
    assert "over the welt" in notes[1]


def test_edit_window_of_a_hidden_off_centre_image(win, monkeypatch):
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", lambda d: QDialog.Accepted)
    win.place_image(*picture(60, 40))
    l, s = win.canvas.panel.layers[0], win.canvas.shape
    l.x, l.w, l.h, l.visible = 5, 12, 8, False
    win.doc.commit("Hidden")

    def use(d):
        img = d.preview.pixmap().toImage()
        assert any(img.pixelColor(x, y).name() == "#24375c" for x in range(0, img.width(), 5) for y in range(0, img.height(), 5))
        next(b for b in d.findChildren(docks.QPushButton) if b.text() == "As wide as the front").click()
        return QDialog.Accepted
    monkeypatch.setattr(mainwindow.ImageDialog, "exec", use)
    win.edit_image(l)
    assert not l.visible and l.x == pytest.approx(-s.x0 * s.gauge.stitch_w) and l.w == pytest.approx(s.width_cm)


def test_stitch_count_in_the_image_window_is_the_real_one(win, monkeypatch):
    from knitwear.design.raster import layer_cells
    for width in (15.0, 35.0, 20.0):
        notes = []
        monkeypatch.setattr(mainwindow.ImageDialog, "exec", lambda d: (
            d.width.setValue(width), notes.append(d.size_note.text())) and QDialog.Accepted)
        win.place_image(*picture(60, 40))
        cols = np.nonzero((layer_cells(win.canvas.panel.layers[-1], win.canvas.shape, win.doc.design) != NONE).any(axis=0))[0]
        assert notes[0].startswith(f"{len(cols)} stitches")


@pytest.mark.parametrize("language,shown", [("nl_NL", "20,5 cm"), ("en_GB", "20.5 cm")])
def test_point_and_comma_both_work_in_numbers(app, language, shown):
    from PySide6.QtCore import QLocale
    from knitwear.ui.widgets import DSpin
    for typed in ("20.5", "20,5"):
        b = DSpin(0.1, 999, 54.5, " cm")
        b.setLocale(QLocale(language))
        b.selectAll()
        QTest.keyClicks(b, typed)
        QTest.keyClick(b, Qt.Key_Tab)
        b.interpretText()
        assert b.value() == 20.5 and b.text() == shown


def test_popups_are_released_without_errors(win, app):
    from PySide6.QtCore import QCoreApplication, QEvent
    from knitwear.ui import ask
    for job in (lambda: ask.save_first(win), lambda: ask.text(win, "t", "l", "x"), lambda: ask.inform(win, "t", "x")):
        press_in_popup(lambda d: d.reject())
        job()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not win.findChildren(ask.MessageBox) and not win.findChildren(ask.InputDialog)


def test_an_old_knit_design_is_saved_as_zip(win, tmp_path, monkeypatch):
    from knitwear.storage import project
    old, asked = tmp_path / "jumper.knit", []
    project.save(win.doc.design, old)
    before = old.read_bytes()
    win.open_path(str(old))
    win.use_tool("rect")
    drag(win, (-5, 10), (5, 20))
    monkeypatch.setattr(mainwindow.QFileDialog, "getSaveFileName", lambda *a: (asked.append(a), (a[2], ""))[1])
    assert win.save() and win.save()
    assert len(asked) == 1 and asked[0][2] == str(tmp_path / "jumper.zip") and "*.zip" in asked[0][3]
    assert old.read_bytes() == before and win.doc.path == str(tmp_path / "jumper.zip")
    win.open_path(win.doc.path)
    assert colour_at(win, 0, 15) == 1


def test_zip_is_added_to_a_name_without_it(win, tmp_path, monkeypatch):
    monkeypatch.setattr(mainwindow.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "my jumper"), ""))
    assert win.save_as() and (tmp_path / "my jumper.zip").exists()


def chart(win):
    return win.canvas.grab().toImage()


def test_attached_pieces(win):
    doc, c = win.doc, win.canvas
    assert not c.ghosts and not win.ghost_depth.isEnabled()
    x = c.shape.x0 * c.shape.gauge.stitch_w + 3          # 3 cm right of the front: the back's left side
    before = chart(win).pixelColor(at(win, x, 10))
    doc.design.panels["back"].layers.append(VectorLayer(shapes=[Shape("rect", [(-40, 5), (40, 15)], NONE, 1)]))
    doc.commit("Band on the back")
    assert chart(win).pixelColor(at(win, x, 10)) == before
    win.ghosts.setChecked(True)
    c.repaint()
    blue = chart(win).pixelColor(at(win, x, 10))
    plain = chart(win).pixelColor(at(win, x, 20))
    assert blue != before and blue.lightness() < plain.lightness() - 20
    assert 0 <= at(win, -x, 10).x() < at(win, x, 10).x() <= c.width()       # both sides fit on screen
    said = []
    c.hovered.connect(said.append)
    QTest.mouseMove(c, at(win, x, 10))
    assert said and said[-1].startswith("Attached: back, row")
    # Drawing on the attached piece is not possible: it only shows.
    win.use_tool("pencil")
    drag(win, (x, 10), (x + 1, 10))
    assert not doc.design.panels["back"].layers[1:] and not c.panel.layers and doc.undo.count() == 1
    # Follows undo, garment changes, every panel and the purl side.
    doc.undo.undo()
    assert chart(win).pixelColor(at(win, x, 10)).lightness() > blue.lightness() + 20
    for garment in ("cardigan", "jumper"):
        doc.design.garment.garment = garment
        doc.commit("Garment")
        for k in range(win.tabs.count()):
            win.tabs.setCurrentIndex(k)
            for depth in range(win.ghost_depth.count()):
                win.ghost_depth.setCurrentIndex(depth)
                chart(win)
    win.purl.trigger()
    chart(win)
    win.ghosts.setChecked(False)
    assert not c.ghosts


def test_strokes_beside_the_piece_leave_no_trace(win):
    doc, c = win.doc, win.canvas
    s = c.shape
    win.ghosts.setChecked(True)
    c.repaint()
    row = s.rows - 5
    inside_grid = (s.cell_to_cm(row, 5), s.cell_to_cm(row, 9))         # in the grid, beside the raglan edge
    assert not s.mask[row, 5:10].any()
    outside = ((s.x0 * s.gauge.stitch_w + 3, 10), (s.x0 * s.gauge.stitch_w + 5, 12))
    for tool in ("pencil", "eraser"):
        win.use_tool(tool)
        for a, b in (inside_grid, outside):
            drag(win, a, b)
            assert not c.panel.layers and doc.undo.count() == 0 and doc.undo.isClean()
    # Neither a hidden nor another active layer changes, and redo stays possible.
    fair, top = FairIsleLayer(motif=np.zeros((4, 4), np.int16)), StitchLayer(name="Top", visible=False)
    c.panel.layers += [fair, top]
    doc.commit("Layers")
    doc.design.neckband_colour = 1
    doc.commit("Neckband")
    doc.undo.undo()
    win.use_tool("pencil")
    win.state.layer_id = fair.id
    drag(win, *outside)
    assert win.state.layer_id == fair.id and not c.panel.layers[1].visible and doc.undo.canRedo()
    # A stroke that starts beside the piece and runs onto it counts.
    win.state.layer_id = top.id
    drag(win, outside[0], (0, 10))
    assert doc.undo.undoText() == "Stitches" and c.panel.layers[1].cells.size


def test_wheel_button_during_a_stroke(win):
    c, count = win.canvas, lambda: int((win.doc.raster("front") == 3).sum())
    win.use_tool("pencil")
    win.state.set_colour(3)
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, at(win, -3, 10))
    QTest.mouseMove(c, at(win, -2, 10))
    QTest.mousePress(c, Qt.MiddleButton, Qt.NoModifier, at(win, -2, 10))
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, at(win, -2, 10))
    QTest.mouseRelease(c, Qt.MiddleButton, Qt.NoModifier, at(win, -2, 10))
    before = count()
    assert before and win.doc.undo.count() == 1 and c._pan is None
    QTest.mouseMove(c, at(win, 8, 30))
    assert count() == before


def test_attached_pieces_during_a_stroke(win):
    c = win.canvas
    win.use_tool("pencil")
    win.state.set_colour(3)
    win.ghosts.setChecked(False)
    c.repaint()
    p = at(win, 0, 20)
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, p)
    QTest.keyClick(c, Qt.Key_A)
    c.repaint()
    assert c.ghosts
    QTest.mouseMove(c, p + QPoint(1, 0))
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, p + QPoint(1, 0))
    assert (win.doc.raster("front") == 3).sum() == 1


@pytest.mark.parametrize("stored,shown", [("abc", 10), ("", 10), ("10.0", 10), ("15", 10), ("20", 20)])
def test_stored_ghost_depth(win, stored, shown):
    win.settings.setValue("ghost_depth", stored)
    w = mainwindow.MainWindow()
    assert w.ghost_depth.currentData() == shown
    w.doc.undo.setClean()
    w.close()
