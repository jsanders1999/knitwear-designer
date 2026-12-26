"""The 3D preview: the panels sewn together, to turn around and look at from all sides.

``knitwear.garment`` works out the shape; this file only draws it. The shape is worked out again
when an outline changes. While drawing, only the picture on it is replaced.
"""
from __future__ import annotations

import math
import traceback

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QMatrix4x4, QSurfaceFormat, QVector3D
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture,
                              QOpenGLVertexArrayObject)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from ..design.ghosts import REACH, nearest_stitch
from ..garment.drape import Drape
from ..garment.sewing import NotSewable, Sewn, sew
from ..yarn.estimate import band_sizes

BLOCK = 32                  # size of the plain square with the neckband colour in the picture
FLOATS = 11                 # per corner: position 3, normal 3, picture 2, stitch and row 2, rib 1
FIRST_SHOWN = 12            # steps before the garment is presentable
VIEWS = (("Front", 0, 8), ("Back", 180, 8), ("Left side", 90, 8), ("Right side", -90, 8), ("Above", 0, 55))

VERTEX = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 place;
layout(location = 3) in vec2 stitch;
layout(location = 4) in float rib;
uniform mat4 view, projection;
out vec3 n; out vec2 uv; out vec2 st; out float ribbed; out vec3 eye;
void main() {
    vec4 p = view * vec4(pos, 1.0);
    n = mat3(view) * normal; uv = place; st = stitch; ribbed = rib; eye = -p.xyz;
    gl_Position = projection * p;
}"""

FRAGMENT = """#version 330 core
in vec3 n; in vec2 uv; in vec2 st; in float ribbed; in vec3 eye;
uniform sampler2D picture;
out vec4 colour;
void main() {
    vec2 size = vec2(textureSize(picture, 0));
    vec2 wide = fwidth(st);
    float near = 1.0 - smoothstep(0.12, 0.34, max(wide.x, wide.y));     // 1 when stitches are large on screen
    vec3 far_colour = texture(picture, uv / size).rgb;
    // Every knit stitch is a V: its legs lean outwards and rise.
    float across = fract(st.x), leg = abs(across - 0.5);
    float lift = 0.45 - 0.9 * leg;
    vec2 cell = floor(vec2(uv.x, uv.y + lift * (1.0 - ribbed))) + 0.5;
    vec3 base = mix(far_colour, textureLod(picture, cell / size, 0.0).rgb, near);
    float up = fract(st.y + lift);
    float groove = smoothstep(0.0, 0.16, leg) * smoothstep(0.0, 0.14, 0.5 - leg);
    float loops = 1.0 - 0.30 * (1.0 - groove) - 0.16 * smoothstep(0.30, 0.5, abs(up - 0.5));
    base *= mix(0.93, loops, near);
    float column = 0.5 + 0.5 * cos(3.14159265 * st.x - 1.5707963);      // one knit, one purl
    float soft = 1.0 - smoothstep(0.25, 0.7, wide.x);
    base *= mix(1.0, mix(0.86, 0.62 + 0.42 * column, soft), ribbed);

    vec3 e = normalize(eye), m = normalize(n);
    bool inside = !gl_FrontFacing;
    if (inside) m = -m;
    float key = max(dot(m, normalize(vec3(-0.45, 0.65, 0.75))), 0.0);
    float fill = max(dot(m, normalize(vec3(0.7, 0.1, 0.5))), 0.0);
    float edge = pow(1.0 - max(dot(m, e), 0.0), 3.0);                    // the haze of wool
    vec3 lit = base * (0.42 + 0.56 * key + 0.16 * fill) + 0.07 * edge;
    colour = vec4(inside ? lit * 0.5 : lit, 1.0);
}"""


class Picture:
    """All panels side by side in one image, with their colours continued a little past the edges."""

    def __init__(self, shapes, names):
        self.names = names
        self.maps = {n: nearest_stitch(shapes[n].mask) for n in names}
        self.left, x = {}, BLOCK
        for n in names:
            self.left[n], x = x, x + self.maps[n].shape[1]
        self.size = max([BLOCK] + [m.shape[0] for m in self.maps.values()]), x

    def place(self, name: str, col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel position of a position in stitches and rows."""
        if name not in self.left:
            return np.full(col.shape, BLOCK / 2), np.full(col.shape, BLOCK / 2)
        return col + self.left[name] + REACH, row + REACH

    def image(self, design, rasters) -> np.ndarray:
        """[row, column, RGBA], row 0 at the cast-on."""
        lut = np.full((max([c.id for c in design.colours], default=0) + 2, 4), 255, np.uint8)
        for c in design.colours:
            q = QColor(c.hex)
            lut[c.id + 1, :3] = q.red(), q.green(), q.blue()
        out = np.empty((*self.size, 4), np.uint8)
        out[:] = lut[min(design.neckband_colour + 1, len(lut) - 1)]
        for n in self.names:
            m, x = self.maps[n], self.left[n]
            cells = rasters[n].ravel()
            plain = design.panels[n].base_colour
            out[:m.shape[0], x:x + m.shape[1]] = lut[np.clip(np.where(m >= 0, cells[m], plain) + 1, 0, len(lut) - 1)]
        return out


def corners(sewn: Sewn, picture: Picture, rib_welt: bool) -> tuple[np.ndarray, np.ndarray]:
    """(particle of every triangle corner, the rows of the vertex buffer without shape)."""
    ids, data = [], []
    for name, g in sewn.grids.items():
        px, py = picture.place(name, g.col, g.row)
        rib = np.zeros(g.solid.shape)
        if name in ("band", "neckband"):
            rib[:] = 1
        elif rib_welt:
            rib[:] = (g.y[1:, :-1] < 1e-6)
        q = [np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:], np.s_[1:, :-1]]
        order = [q[k] for k in (0, 1, 2, 0, 2, 3)]
        ids.append(np.stack([g.ids[k] for k in order], axis=-1)[g.solid].ravel())
        rows = np.stack([np.stack([px[k], py[k], g.col[k], g.row[k], rib], axis=-1) for k in order], axis=-2)
        data.append(rows[g.solid].reshape(-1, 5))
    ids, tail = np.concatenate(ids), np.concatenate(data)
    out = np.zeros((len(ids), FLOATS), np.float32)
    out[:, 6:] = tail
    return ids, out


class Camera:
    """Looks at the garment from ``yaw`` (0 = front, 90 = the wearer's left) and ``pitch`` degrees up."""
    FIELD = 28.0

    def __init__(self):
        self.reset()

    def reset(self, yaw=0.0, pitch=8.0):
        self.yaw, self.pitch, self.zoom, self.shift = yaw, pitch, 1.0, QPointF(0, 0)

    def turn(self, dx: float, dy: float):
        self.yaw = (self.yaw - 0.45 * dx + 180) % 360 - 180
        self.pitch = min(89.0, max(-89.0, self.pitch + 0.45 * dy))

    def closer(self, factor: float):
        self.zoom = min(14.0, max(0.35, self.zoom * factor))

    def matrices(self, centre, radius: float, w: int, h: int) -> tuple[QMatrix4x4, QMatrix4x4]:
        aspect = max(w, 1) / max(h, 1)
        distance = 1.04 * radius / math.sin(math.radians(self.FIELD / 2)) / min(1.0, aspect)
        projection = QMatrix4x4()
        # Zooming narrows the view instead of moving closer, so it never ends up inside the garment.
        top = math.tan(math.radians(self.FIELD / 2)) / self.zoom
        near, far = max(distance - 2 * radius, 1.0), distance + 2 * radius
        projection.frustum(-top * aspect * near, top * aspect * near, -top * near, top * near, near, far)
        view = QMatrix4x4()
        view.translate(self.shift.x(), self.shift.y(), -distance)
        view.rotate(self.pitch, 1, 0, 0)
        view.rotate(-self.yaw, 0, 1, 0)
        view.translate(QVector3D(*[-float(v) for v in centre]))
        return view, projection

    def cm_per_pixel(self, radius: float, w: int, h: int) -> float:
        return 2 * 1.04 * radius / (max(min(w, h), 1) * self.zoom)


class GarmentView(QOpenGLWidget):
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        f = QSurfaceFormat()
        f.setVersion(3, 3)
        f.setProfile(QSurfaceFormat.CoreProfile)
        f.setDepthBufferSize(24)
        f.setSamples(4)
        self.setFormat(f)
        self.setMinimumSize(320, 320)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("Drag to turn, scroll to zoom, drag with the right button to move")
        self.camera = Camera()
        self.centre, self.radius = np.zeros(3), 60.0
        self.program = self.buffer = self.vao = self.texture = None
        self.data = self.pixels = None              # what has to be sent to the graphics card
        self.count = 0
        self._last = None
        self.broken = False

    def show_shape(self, data: np.ndarray, pos: np.ndarray, refit: bool):
        self.data = data
        if refit:
            low, high = pos.min(axis=0), pos.max(axis=0)
            self.centre, self.radius = (low + high) / 2, float(np.linalg.norm(high - low)) / 2 * 0.78
        self.update()

    def show_picture(self, pixels: np.ndarray):
        self.pixels = pixels
        self.update()

    # ---- drawing ------------------------------------------------------------------------------
    # An error that leaves one of these two functions crashes the whole program inside Qt.
    def initializeGL(self):
        try:
            self._prepare()
        except Exception as e:
            self._give_up(e)

    def paintGL(self):
        try:
            self._draw()
        except Exception as e:
            self._give_up(e)

    def _give_up(self, why):
        self.broken = True
        self.failed.emit(str(why))

    def _prepare(self):
        self._free()
        self.context().aboutToBeDestroyed.connect(self._free)      # once per context
        p = QOpenGLShaderProgram()
        if not (p.addShaderFromSourceCode(QOpenGLShader.Vertex, VERTEX)
                and p.addShaderFromSourceCode(QOpenGLShader.Fragment, FRAGMENT) and p.link()):
            raise RuntimeError(p.log().strip())
        self.program = p
        self.buffer = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.vao = QOpenGLVertexArrayObject()
        self.vao.create()
        self.vao.bind()
        self.buffer.create()
        self.buffer.bind()
        at = 0
        for k, n in enumerate((3, 3, 2, 2, 1)):
            p.enableAttributeArray(k)
            p.setAttributeBuffer(k, 0x1406, at * 4, n, FLOATS * 4)
            at += n
        self.buffer.release()
        self.vao.release()

    def release(self):
        if self.isValid():
            self._free()

    def _free(self):
        if self.program is None:
            return
        self.makeCurrent()
        for thing in (self.texture, self.buffer, self.vao):
            if thing is not None:
                thing.destroy()
        self.program.removeAllShaders()
        self.program = self.buffer = self.vao = self.texture = None
        self.doneCurrent()

    def _draw(self):
        gl = self.context().functions()
        back = self.palette().window().color()
        gl.glClearColor(back.redF(), back.greenF(), back.blueF(), 1.0)
        gl.glClear(0x4000 | 0x0100)
        if self.program is None or self.broken:
            return
        if self.data is not None:
            raw = self.data.tobytes()
            self.buffer.bind()
            self.buffer.allocate(raw, len(raw))
            self.buffer.release()
            self.count, self.data = len(self.data), None
        if self.pixels is not None:
            if self.texture is not None:
                self.texture.destroy()
            h, w = self.pixels.shape[:2]
            self.texture = QOpenGLTexture(QImage(self.pixels.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888))
            self.texture.setMinMagFilters(QOpenGLTexture.LinearMipMapLinear, QOpenGLTexture.Linear)
            self.texture.setWrapMode(QOpenGLTexture.ClampToEdge)
            self.pixels = None
        if not self.count or self.texture is None:
            return
        gl.glEnable(0x0B71)                         # depth test
        gl.glDisable(0x0B44)                        # both sides of the fabric
        view, projection = self.camera.matrices(self.centre, self.radius, self.width(), self.height())
        self.program.bind()
        self.program.setUniformValue("view", view)
        self.program.setUniformValue("projection", projection)
        self.program.setUniformValue1i("picture", 0)
        self.texture.bind(0)
        self.vao.bind()
        gl.glDrawArrays(0x0004, 0, self.count)
        self.vao.release()
        self.texture.release()
        self.program.release()

    # ---- looking around -------------------------------------------------------------------------
    def look(self, yaw: float, pitch: float):
        self.camera.reset(yaw, pitch)
        self.update()

    def mousePressEvent(self, e):
        self._last = e.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._last is None:
            return
        d, self._last = e.position() - self._last, e.position()
        if e.buttons() & Qt.LeftButton and not e.modifiers() & Qt.ShiftModifier:
            self.camera.turn(d.x(), d.y())
        else:
            k = self.camera.cm_per_pixel(self.radius, self.width(), self.height())
            self.camera.shift += QPointF(d.x() * k, -d.y() * k)
        self.update()

    def mouseReleaseEvent(self, e):
        if not e.buttons():
            self._last = None
            self.setCursor(Qt.OpenHandCursor)

    def wheelEvent(self, e):
        self.camera.closer(1.0015 ** e.angleDelta().y())
        self.update()
        e.accept()

    def keyPressEvent(self, e):
        step = {Qt.Key_Left: (-20, 0), Qt.Key_Right: (20, 0), Qt.Key_Up: (0, -20), Qt.Key_Down: (0, 20)}.get(e.key())
        if step:
            self.camera.turn(*step)
        elif e.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self.camera.closer(1.2)
        elif e.key() == Qt.Key_Minus:
            self.camera.closer(1 / 1.2)
        else:
            return super().keyPressEvent(e)
        self.update()


class PreviewWindow(QWidget):
    """Stays open next to the chart and follows every change."""

    def __init__(self, doc, parent=None):
        super().__init__(parent, Qt.Window)
        self.doc = doc
        self.setWindowTitle("3D preview")
        self.resize(760, 780)
        self.view = GarmentView()
        self.note = QLabel()
        self.note.setAlignment(Qt.AlignCenter)
        self.note.setWordWrap(True)
        self.note.setMargin(30)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.view)
        self.stack.addWidget(self.note)
        row = QHBoxLayout()
        for text, yaw, pitch in VIEWS:
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, y=yaw, p=pitch: self.view.look(y, p))
            row.addWidget(b)
        row.addStretch()
        help_ = QLabel("Drag to turn · scroll to zoom · right-drag to move")
        help_.setStyleSheet("color: palette(placeholder-text)")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(self.stack, 1)
        lay.addLayout(row)
        lay.addWidget(help_)
        self.drape = self.picture = self._pixels = None
        self._shapes = self._sizes = self._shown = None
        self.view.failed.connect(self._fail)
        self.settle = QTimer(self, interval=0)
        self.settle.timeout.connect(self._settle)
        self.later = QTimer(self, singleShot=True, interval=60)
        self.later.timeout.connect(self.refresh)
        doc.changed.connect(self._changed)
        doc.previewed.connect(self._changed)

    def _changed(self):
        if self.isVisible() and not self.later.isActive():
            self.later.start()

    def showEvent(self, e):
        super().showEvent(e)
        self.later.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.settle.stop()

    def _fail(self, why: str):
        self.settle.stop()
        self._tell("The 3D preview needs OpenGL 3.3, which this computer or its graphics driver does not "
                   f"offer. Everything else works without it.\n\n{why}")

    def _tell(self, text: str):
        self.note.setText(text)
        self.stack.setCurrentWidget(self.note)

    def shut_down(self):
        """The program ends: give back the graphics memory while that is still possible."""
        self.close()
        self.settle.stop()
        self.later.stop()
        self.view.release()

    # ---- content --------------------------------------------------------------------------------
    def refresh(self):
        """Bring the preview up to date with the design."""
        if not self.isVisible():
            return
        d, shapes = self.doc.design, self.doc.shapes
        sizes = *band_sizes(d), d.garment.welt, d.template().construction
        if shapes is not self._shapes and not self._same_outline(shapes) or sizes != self._sizes:
            self._shapes, self._sizes, self._shown = shapes, sizes, None
            self.settle.stop()
            try:
                self._sew(shapes, sizes)
            except Exception as e:
                self.drape = None
                if not isinstance(e, NotSewable):
                    traceback.print_exc()
                self._tell("This garment cannot be shown in 3D." + (f"\n\n{e}" if isinstance(e, NotSewable) else ""))
        self._shapes = shapes
        if self.drape is None:
            return
        if not self.view.broken:
            self.stack.setCurrentWidget(self.view)
        rasters = [self.doc.raster(n) for n in self.picture.names]
        look = [(c.id, c.hex) for c in d.colours], d.neckband_colour, [d.panels[n].base_colour for n in self.picture.names]
        if self._shown is None or self._shown[0] != look or any(a is not b for a, b in zip(self._shown[1], rasters)):
            self._shown = look, rasters
            self._pixels = self.picture.image(d, dict(zip(self.picture.names, rasters)))
            if self.drape.steps >= FIRST_SHOWN:             # otherwise together with the new shape
                self._show_picture()
        if not self.drape.done:
            self.settle.start()

    def _sew(self, shapes, sizes):
        band, neckband, welt, construction = sizes
        sewn = sew(shapes, construction, band, neckband, folded_hem=welt == "hem")
        drape, picture = Drape(sewn, welt == "rib"), Picture(shapes, list(shapes))
        self.ids, self.data = corners(sewn, picture, welt == "rib")
        self.drape, self.picture = drape, picture

    def _show_picture(self):
        if self._pixels is not None:
            self.view.show_picture(self._pixels)
            self._pixels = None

    def _same_outline(self, shapes) -> bool:
        old = self._shapes
        return old is not None and old.keys() == shapes.keys() and all(
            np.array_equal(s.mask, old[n].mask) and s.gauge == old[n].gauge and s.markers == old[n].markers
            for n, s in shapes.items())

    def _settle(self):
        self.drape.step(3)
        if self.drape.steps >= FIRST_SHOWN:
            self._show_picture()
            pos, normal = self.drape.pos, self.drape.normals()
            self.data[:, 0:3] = pos[self.ids]
            self.data[:, 3:6] = normal[self.ids]
            self.view.show_shape(self.data.copy(), pos, True)
        if self.drape.done:
            self.settle.stop()
