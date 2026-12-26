"""Drives the real main window without a screen, using real mouse and key events."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import io

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from knitwear.design.model import NONE, FairIsleLayer, ImageLayer, StitchLayer, VectorLayer
from knitwear.garment.gauge import Swatch
from knitwear.ui import docks, mainwindow


@pytest.fixture(scope="session")
def app(tmp_path_factory):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("settings")))
    a = QApplication.instance() or QApplication([])
    yield a


@pytest.fixture
def win(app):
    w = mainwindow.MainWindow()
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    w.canvas.grab()
    yield w
    w.doc.undo.setClean()
    w.close()
    w.deleteLater()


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
    p = str(tmp_path / "a.knit")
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
    p = tmp_path / "x.knit"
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
    monkeypatch.setattr(mainwindow.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "a.knit"), ""))
    assert win.save()
    win.open_path(str(tmp_path / "a.knit"))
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
    monkeypatch.setattr(mainwindow.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "a.knit"), ""))
    assert win.save()
    assert project.load(tmp_path / "a.knit").garment.body_adjust_cm == 5.0


def test_nothing_is_recorded_when_nothing_changed(win):
    win.doc.commit("Nothing")
    win.garment.apply()
    assert not win.doc.undo.canUndo() and win.doc.undo.isClean()


def test_image_shrinks_when_a_corner_is_pulled_sideways(win):
    win.canvas.panel.layers.append(ImageLayer(image_key="k", x=-10, y=10, w=20, h=20, colours=[1]))
    win.doc.commit("Image")
    l = win.canvas.panel.layers[0]
    win.use_tool("select")
    win.state.selection = (l.id, None)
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
    win.state.selection = (win.canvas.panel.layers[0].id, 0)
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
