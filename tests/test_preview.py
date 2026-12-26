"""The 3D preview: sewing the panels into one mesh, letting it settle, and the window around it."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QVector3D, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from knitwear.design.model import NONE, Shape, VectorLayer
from knitwear.garment.drape import Drape
from knitwear.garment.sewing import NotSewable, sew
from knitwear.ui import mainwindow, preview
from knitwear.yarn.estimate import band_sizes
from test_seams import CASES, make


def sewn(d, shapes):
    return sew(shapes, d.template().construction, *band_sizes(d))


def openings(faces) -> int:
    """Holes in a closed surface: 2 - (corners - edges + faces)."""
    edges, count = set(), 0
    for q in faces.tolist():
        q = [a for i, a in enumerate(q) if a != q[i - 1]]
        if len(set(q)) > 2:
            count += 1
            edges |= {frozenset(e) for e in zip(q, q[1:] + q[:1])}
    return 2 - (len({v for e in edges for v in e}) - len(edges) + count)


@pytest.mark.parametrize("template,garment,size", CASES)
@pytest.mark.parametrize("neckline", ["rounded", "v"])
def test_every_garment_is_sewn_shut(template, garment, size, neckline):
    d, shapes = make(template, garment, size, neckline)
    m = sewn(d, shapes)
    assert openings(m.faces) == 4                       # hem, two cuffs and the neck
    assert set(np.unique(m.faces)) == set(range(m.count))
    for name, s in shapes.items():                      # every panel is there in its full size
        g = m.grids[name]
        dx, dy = np.diff(g.x, axis=1), np.diff(g.y, axis=0)
        area = ((dx[1:] + dx[:-1]) / 2 * (dy[:, 1:] + dy[:, :-1]) / 2 * g.solid).sum()
        assert area == pytest.approx(s.mask.sum() * s.gauge.stitch_w * s.gauge.row_h, rel=0.03)


def test_wide_neck_leaves_no_open_shoulders():
    for template, size, wider in (("singer_4ply_set_in", "A", 5), ("singer_5ply_set_in", "C", 10), ("singer_4ply_set_in", "I", 4)):
        for garment in ("jumper", "cardigan"):
            d, _ = make(template, garment, size)
            d.garment.neck_width_adjust_cm = wider
            m = sewn(d, d.shapes())
            f, b = m.grids["front" if garment == "jumper" else "left_front"], m.grids["back"]
            for k in range(10):                         # the same particles, as many stitches from the armhole
                assert f.ids[-1, -1 - k] == b.ids[-1, k]
                assert f.col[-1, -1] - f.col[-1, -1 - k] == pytest.approx(b.col[-1, k] - b.col[-1, 0], abs=0.6)


def test_folded_hem_shows_half():
    d, shapes = make()
    rib = sewn(d, shapes).grids["back"].y[0, 0]
    d.garment.welt = "hem"
    shapes = d.shapes()
    m = sew(shapes, d.template().construction, *band_sizes(d), folded_hem=True)
    assert m.grids["back"].y[0, 0] == pytest.approx(rib, abs=0.3) and openings(m.faces) == 4
    assert m.grids["left_sleeve"].row[0, 0] == pytest.approx(shapes["left_sleeve"].welt_rows / 2)


def test_front_that_ends_at_the_armhole_is_refused():
    d, _ = make(size="A", neckline="round")
    d.garment.neck_width_adjust_cm, d.garment.neck_depth_adjust_cm = 15, 14
    with pytest.raises(NotSewable):
        sewn(d, d.shapes())


@pytest.mark.parametrize("template,garment,size,neckline,polo", [
    ("singer_4ply_raglan", "jumper", "I", "rounded", False), ("singer_4ply_set_in", "cardigan", "I", "v", False),
    ("singer_8ply_raglan", "jumper", "J", "round", True), ("singer_5ply_set_in", "jumper", "A", "v", False),
    ("singer_2ply_raglan", "cardigan", "D", "round", False)])
def test_settling(template, garment, size, neckline, polo):
    d, _ = make(template, garment, size, neckline)
    d.garment.polo = polo
    m = sewn(d, d.shapes())
    drape = Drape(m)
    drape.step(1000)
    assert drape.done and np.isfinite(drape.pos).all()
    p, g = drape.pos, m.grids
    length = np.linalg.norm(p[drape.i] - p[drape.j], axis=1)
    knit = drape.stiff == 1
    assert length[knit].sum() == pytest.approx(drape.rest[knit].sum(), rel=0.05)      # keeps its size
    assert np.linalg.norm(drape.speed, axis=1).max() < 0.2                             # at rest
    assert drape.body.push(p, drape.allowed)[0].min() > -0.5                           # around the body
    # The front is in front, the wearer's left sleeve is on x > 0, and both halves are alike.
    front = g["front"].ids if garment == "jumper" else g["left_front"].ids
    assert p[front[5:12]][..., 2].mean() > 0 > p[g["back"].ids[5:12]][..., 2].mean()
    left, right = p[g["left_sleeve"].ids], p[g["right_sleeve"].ids]
    assert left[..., 0].mean() > 0 and np.allclose(left.mean((0, 1)), right.mean((0, 1)) * [-1, 1, 1], atol=0.5)
    # The outside of the knitting faces outwards.
    n = drape.normals()
    assert n[g["back"].ids[8, 13]][2] < -0.7 and n[front[8, front.shape[1] // 2]][2] > 0.5
    # The hem hangs level, more or less.
    hem = p[g["back"].ids[0]][:, 1]
    assert abs(p[front[0]][:, 1].mean() - hem.mean()) < 5


def test_picture_shows_every_stitch_where_it_belongs():
    d, shapes = make()
    rasters = {n: np.where(s.mask, 0, NONE).astype(np.int16) for n, s in shapes.items()}
    s = shapes["left_sleeve"]
    rasters["left_sleeve"][100, 50] = 2
    pic = preview.Picture(shapes, list(shapes))
    image = pic.image(d, rasters)
    c = d.colour(2).hex
    rust = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    x, y = pic.place("left_sleeve", np.array([50.5]), np.array([100.5]))
    assert image[int(y[0]), int(x[0]), :3].tolist() == rust
    assert (image[..., :3] == rust).all(axis=2).sum() == 1
    m = sewn(d, shapes)
    ids, data = preview.corners(m, pic, True)
    assert len(ids) == len(data) and len(ids) % 3 == 0 and ids.min() >= 0
    assert (data[:, 6] < image.shape[1]).all() and (data[:, 7] < image.shape[0]).all() and (data[:, 6:8] >= 0).all()
    assert set(np.unique(data[:, 10])) == {0, 1}


def on_screen(cam, p, w=600, h=600):
    view, projection = cam.matrices((0, 0, 0), 50, w, h)
    q = projection.map(view.map(QVector3D(*p)))
    return q.x(), q.y()


def test_camera():
    cam = preview.Camera()
    cam.reset(0, 0)
    x0, y0 = on_screen(cam, (0, 0, 10))
    assert abs(x0) < 1e-6 and abs(y0) < 1e-6
    assert on_screen(cam, (10, 0, 0))[0] > 0            # the wearer's left is on the right, seen from the front
    cam.turn(30, 0)                                     # the garment follows the mouse
    assert on_screen(cam, (0, 0, 10))[0] > 0
    cam.reset(0, 0)
    cam.turn(0, 30)
    assert on_screen(cam, (0, 0, 10))[1] < 0
    cam.reset(180, 0)
    assert on_screen(cam, (10, 0, 0))[0] < 0
    cam.reset(90, 0)
    assert on_screen(cam, (0, 0, 10))[0] < 0            # from the wearer's left the front is on the left
    cam.reset(0, 0)
    before = on_screen(cam, (10, 0, 0))[0]
    cam.closer(2)
    assert on_screen(cam, (10, 0, 0))[0] == pytest.approx(2 * before, rel=0.01)
    for _ in range(50):
        cam.closer(3)
        cam.turn(0, 500)
    assert cam.zoom <= 14 and cam.pitch <= 89
    # Everything fits in windows of any shape.
    cam.reset(30, 20)
    for w, h in ((600, 600), (300, 900), (1200, 400)):
        for p in ((45, 0, 0), (-45, 0, 0), (0, 45, 0), (0, -45, 0)):
            assert max(map(abs, on_screen(cam, p, w, h))) <= 1.0


@pytest.fixture
def win(tmp_path):
    app = QApplication.instance() or QApplication([])
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path))
    w = mainwindow.MainWindow()
    w.show()
    app.processEvents()
    yield w
    w.doc.undo.setClean()
    w.close()
    app.processEvents()


def settle(p):
    for _ in range(400):
        QTest.qWait(5)
        if p.drape is not None and p.drape.done and not p.later.isActive():
            return
    raise AssertionError("did not settle")


def until(ok):
    for _ in range(1000):
        if ok():
            return
        QTest.qWait(5)
    raise AssertionError("did not happen")


def test_window_follows_the_design(win):
    sent = []
    win.show_preview()
    p = win.preview
    p.view.show_picture = lambda pixels: sent.append(pixels)        # no graphics card needed
    settle(p)
    drape, pictures = p.drape, len(sent)
    assert pictures == 1 and p.data[:, :3].any()
    # A drawing changes only the picture; the shape stays as it is.
    win.doc.design.panels["front"].layers.append(VectorLayer(shapes=[Shape("rect", [(-5, 5), (5, 15)], NONE, 1)]))
    win.doc.commit("Square")
    until(lambda: len(sent) == pictures + 1)
    assert p.drape is drape and (sent[-1] != sent[0]).any()
    win.doc.design.neckband_colour = 2
    win.doc.commit("Neckband")
    until(lambda: len(sent) == pictures + 2)
    # Another outline is sewn again, also while the last one is still settling.
    for garment, neckline in (("cardigan", "v"), ("jumper", "round")):
        win.doc.design.garment.garment, win.doc.design.garment.neckline = garment, neckline
        win.doc.commit("Garment", outline=True)
        until(lambda: p.drape is not drape)
        assert ("band" in p.drape.sewn.grids) == (garment == "cardigan")
        drape = p.drape
    settle(p)
    win.doc.undo.undo()
    until(lambda: "band" in p.drape.sewn.grids)
    settle(p)
    # Closed: no work. Opened again: up to date.
    p.close()
    drape = p.drape
    win.doc.undo.undo()
    QTest.qWait(120)
    assert p.drape is drape and not p.settle.isActive()
    win.show_preview()
    assert win.preview is p
    until(lambda: "band" not in p.drape.sewn.grids)


def test_garment_that_cannot_be_sewn(win, capfd):
    win.show_preview()
    p, g = win.preview, win.doc.design.garment
    settle(p)
    win.ghosts.setChecked(True)
    g.size, g.neckline, g.neck_width_adjust_cm = "A", "round", 15
    for deep in range(8, 21):
        g.neck_depth_adjust_cm = deep
        win.doc.commit("Deeper", outline=True)
        win.canvas.repaint()
        QTest.qWait(20)
    until(lambda: p.stack.currentWidget() is p.note)
    assert "neck" in p.note.text()
    win.doc.design.neckband_colour = 1                  # another change does not bring the error back
    win.doc.commit("Colour")
    QTest.qWait(80)
    win.doc.design.garment.neck_depth_adjust_cm = 0
    win.doc.commit("Less deep", outline=True)
    until(lambda: p.drape is not None)
    settle(p)
    assert p.stack.currentWidget() is p.view
    assert "Traceback" not in capfd.readouterr().err


def test_new_picture_waits_for_its_shape(win):
    win.show_preview()
    p, calls = win.preview, []
    settle(p)
    p.view.show_picture = lambda pixels: calls.append("picture")
    p.view.show_shape = lambda *a: calls.append("shape")
    win.doc.design.garment.size = "A"
    win.doc.commit("Size", outline=True)
    p.refresh()
    assert not calls
    settle(p)
    assert calls[:2] == ["picture", "shape"] and calls.count("picture") == 1


def test_turning_and_zooming(win):
    win.show_preview()
    v, cam = win.preview.view, win.preview.view.camera
    yaw = cam.yaw
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, QPoint(100, 100))
    QTest.mouseMove(v, QPoint(200, 100))
    v.mouseMoveEvent(move(QPointF(200, 100), Qt.LeftButton))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, QPoint(200, 100))
    assert cam.yaw != yaw and cam.shift == QPointF(0, 0)
    QTest.mousePress(v, Qt.RightButton, Qt.NoModifier, QPoint(100, 100))
    v.mouseMoveEvent(move(QPointF(150, 100), Qt.RightButton))
    QTest.mouseRelease(v, Qt.RightButton, Qt.NoModifier, QPoint(150, 100))
    assert cam.shift.x() > 0
    zoom = cam.zoom
    v.wheelEvent(QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 240), Qt.NoButton, Qt.NoModifier,
                             Qt.NoScrollPhase, False))
    assert cam.zoom > zoom
    back = next(b for b in win.preview.findChildren(QPushButton) if b.text() == "Back")
    back.click()
    assert (cam.yaw, cam.zoom) == (180, 1)
    QTest.keyClick(v, Qt.Key_Plus)
    assert cam.zoom > 1


def move(at, button):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QMouseEvent
    return QMouseEvent(QEvent.MouseMove, at, at, Qt.NoButton, button, Qt.NoModifier)


def test_message_without_opengl(win):
    win.show_preview()
    p = win.preview
    p.view._give_up(RuntimeError("no such version"))
    assert p.stack.currentWidget() is p.note and "OpenGL" in p.note.text() and "no such version" in p.note.text()
    win.doc.commit("Nothing")
    QTest.qWait(80)
