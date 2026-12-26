# Architecture

The core (`garment`, `templates`, `design`, `yarn`, `storage`) never imports Qt. `ui` may import
everything. Python 3.10, numpy, Pillow, PySide6-Essentials; nothing else.

Read `garment/shape.py` (PanelShape and its two coordinate systems) and `design/model.py` (the
document) first. In every array row 0 is the **bottom** (cast-on) row, and `NONE` (-1) means no
stitch or transparent. Colour arrays are int16 arrays of colour **ids** (`Colour.id`), not palette
positions.

## Template JSON (`knitwear/templates/data/<id>.json`)

One file per booklet; `singer_4ply_raglan.json` is the reference. Rules:

* Per-size values are lists of ten (A-J); a value that is the same for all sizes may be one number;
  a dash in the booklet is `null`. Write numbers exactly as printed.
* `pieces`: `{jumper,cardigan}_back`, `cardigan_front` (`"half": true`), and
  `{jumper,cardigan}_{long,short}_sleeve` (leave a sleeve out if the booklet has none).
  * `cast_on`, `welt` {hem, rib}, `body_rows` (rows above the welt to the armhole).
  * `increase` {first, every, times, stitches_after}: first = rows knitted before the first
    increase, then one stitch each end every `every` rows.
  * `armhole`: steps in order. `cast_off` {stitches} (at each side, "beginning of next 2 rows");
    `decrease` {every: 1|2|4, times}; `straight_to` {row} ("knit straight to xxx rows");
    `expect_stitches` {stitches} ("there are now xxx stitches", a check);
    `shoulder` {stitches, times}: each time is one cast-off at each side (2 rows), so
    "at beginning of next 6 rows cast off 8" is stitches 8, times 3.
  * `total_rows` ("there are now xxx rows", raglan and sleeve caps) and `remaining`.
  * `same_as`: take armhole, total_rows and remaining from another piece.
  * Raglan `cardigan_front` has neither total_rows nor remaining.
* `necks`: `{jumper,cardigan}_{round,v}` {start_row, centre, every, times}. `centre` is the number
  of stitches cast off at the centre (1 for the single decrease of a V neck); for a cardigan it is
  cast off at the neck edge of one front. `start_row` is the armhole row count at that point (2 for
  a V neck). Jumper fronts have no piece: they are the back minus the neck opening.
* `neckbands` (ribber version): lists of {stitches, rows}. jumper_round, jumper_polo, jumper_v,
  cardigan_v (front band), cardigan_round (two front bands and the neckband).
* `corrections`: every printed value that was changed because it is a misprint, with the reason.
* `templates.loader.check()` verifies all of this against the booklet's own arithmetic.

## Module contracts

```python
# design/raster.py
def rasterise(panel: PanelDesign, shape: PanelShape, design: Design) -> np.ndarray
    # int16, shape.mask.shape; NONE outside the mask. Paints base colour, then visible layers
    # bottom to top, then the welt colour (if not NONE) over all welt rows.
def rasterise_shape(s: Shape, shape: PanelShape) -> tuple[np.ndarray, np.ndarray]
    # boolean (fill_mask, stroke_mask) on the full grid, ignoring shape.mask
def layer_cells(layer: Layer, shape: PanelShape, design: Design) -> np.ndarray
    # int16 full grid, NONE where the layer is transparent; ignores shape.mask and visibility
def hit_test(layer: VectorLayer, shape: PanelShape, x: float, y: float, tol_cm: float) -> int | None
    # index of the topmost shape at that point
def flood_region(colours: np.ndarray, row: int, col: int) -> np.ndarray
    # boolean 4-connected region of equal colour

# design/transform.py
def translate_shape(s: Shape, dx: float, dy: float) -> Shape
def mirror_layers(layers: list[Layer], between_stitches=False) -> list[Layer]
    # deep copies mirrored about the garment centre line, new ids; stitch index i -> -i, or
    # -1 - i when the centre line lies between stitches (cardigan fronts)
def mirror_in_panel(layers, shape) -> list[Layer]        # about the middle of the panel
def scale_artwork(p: PanelDesign, sx: float, sy: float) -> None      # shapes and images, in place

# design/images.py
def quantise(image_bytes: bytes, w: int, h: int, colours: list[Colour], dither: bool,
             keep_lines=False, cut_background=False) -> np.ndarray
    # int16 (h, w), row 0 at the bottom; nearest colour in CIELAB after area-averaged resize;
    # mostly transparent cells become NONE. keep_lines: a line that covers a quarter of a stitch
    # colours it. cut_background: the edge colour becomes NONE as far as it touches the edge.
def quantise_cached(...)               # the same, a shared read-only array
def suggest_colours(image_bytes: bytes, n: int) -> list[str]         # hex, most used first
def image_size(image_bytes: bytes) -> tuple[int, int]
def load_image(path) -> bytes          # validates; raises ValueError with a readable message

# design/fairisle.py
def allowed_widths(repeat: int = 24) -> list[int]                    # divisors > 1
def resize_motif(motif, cols, rows) -> np.ndarray                    # tiles or crops
def fill_motif(motif, row, col, colour) -> None                      # in place, across the repeat joins
def background(motif, row, base) -> int                              # colour that erasing puts back
def layer_problems(layer, shape, colours: np.ndarray, machine, above=()) -> list[str]
    # stitches that other artwork changes (they are not on the card),
    # more than 2 colours in a row, floats over machine.max_float (counted on the real panel,
    # including the repeat joins), width not a divisor of machine.repeat, blank rows ignored
def seam_problems(panels, shapes) -> list[str]   # front and back edges compared stitch by stitch
def punchcard(layer: FairIsleLayer, machine, min_rows: int = 36) -> tuple[np.ndarray, list[dict]]
    # bool (rows, repeat) True = punched (contrast colour), whole motif repeats, row 0 at the
    # bottom; and per card row {"main": id, "contrast": id}. Column 1 works needle L1 (and L25,
    # R24, ...); PanelShape.needle_zero hangs every panel so that one card fits all of them

# yarn/estimate.py
@dataclass
class Usage: colour_id; stitches; grams: float | None; rib_stitches; fairisle_stitches
def estimate(design: Design, shapes, rasters: dict[str, np.ndarray]) -> list[Usage]
    # per colour over all panels plus neckbands. grams = stitches / stitches_per_gram of the
    # colour's yarn (rib_swatch for welt and neckbands if weighed, fairisle_swatch for rows inside
    # a visible fair isle layer if weighed, otherwise the plain swatch), times (1 + waste).
    # None if the yarn has no weighed swatch.
def neckbands(design) -> list[tuple[int, int]]   # (stitches, rows), adapted to gauge and adjustments
def neckband_stitches(design) -> int

# garment/seams.py
def seams(shapes, construction: str, band_cm=0.0) -> list[Seam]
    # which edges are sewn together. Two Edges with the same `at` value meet there.
# garment/sewing.py
def sew(shapes, construction, band_cm, neckband_cm) -> Sewn
    # one mesh: a Grid per panel, points on a seam are the same particle
# garment/drape.py
class Drape: step(n), done, pos, normals()       # lets the mesh settle over a Body
# design/ghosts.py
def ghost_map(name, shapes, seams, depth_cm) -> GhostMap
    # which stitch of which attached piece lies where around a panel; .colours(rasters, band) paints it

# garment/instructions.py
def write_instructions(shape: PanelShape) -> list[str]
    # row-by-row shaping derived only from shape.mask, grouped ("Rows 185-290: decrease 1 stitch
    # each end every 2nd row, 53 times"); rows counted from 1 at the cast-on

# storage/project.py
def save(design: Design, path) -> None           # atomic; .zip as described below
def load(path) -> Design                         # ProjectError with a readable message

# storage/export.py
def chart_image(design, panel, shape, colours: np.ndarray, *, cell=10, mirror=False, grid=True) -> PIL.Image
def export_png(...); def export_pdf(design, shapes, rasters, path, *, mirror=False)
def export_punchcard_png(card, path, names=None, title="", start_row=None)
```

## Design file (`.zip`)

An ordinary zip with `design.json` (`{"format": 1, ...}`), `layers/<layer id>.png` for stitch layers and fair
isle motifs (16-bit greyscale, value = colour id + 1, 0 = transparent, top row of the picture = top
of the knitting) and `images/<key>.png`, `.jpg` and so on with the
original imported files that a layer still uses. `design.json` gives the name of every member. Early
versions called the same file `.knit` and left out the extension of the images; those still open.

## Seams, ghosts and the 3D preview

Seen from the right side the pieces follow each other from left to right around the body: front,
left sleeve, back, right sleeve, front. So the right edge of the front meets the left edge of the
back and nothing is ever mirrored. `seams()` is the only place that knows this; `sewing.py` uses the
same edges.

- **Ghosts**: every point near an edge is traced across the nearest seam, to the same place along the
  seam and the same distance inwards. The result (panel and stitch for every ghost cell) depends only
  on the outlines, so the chart keeps it and only looks up colours while drawing.
- **Mesh**: a panel is a grid of levels and columns. The levels on the front follow from the hem, the
  welt, the armhole and the neck; the other pieces take over the same levels through the seams, so
  points match one to one. A garment is a closed surface with exactly four openings, which the tests
  check for every booklet, garment and size.
- **Draping**: position based dynamics in numpy, about two seconds, started again only when an outline
  changes. Distances between stitches are kept within a few percent. The body is derived from the
  garment, and the wearer keeps the shoulder line on top.
- **Drawing**: `ui/preview.py`, OpenGL 3.3 core. All panels are in one picture with one pixel per
  stitch. An exception that leaves `initializeGL` or `paintGL` crashes the program inside Qt, so both
  catch everything and show a message. OpenGL does not draw with `QT_QPA_PLATFORM=offscreen`: the
  tests cover everything up to the drawing itself, which has to be looked at on a real screen.

## Undo and memory

`Design.snapshot(previous)` copies the design but shares every part that is equal to `previous`, so
an undo step costs about as much memory as the change itself. Snapshots must never be edited;
`Document` restores a full copy. A `FairIsleLayer` with `height` 0 runs up to the top of the panel.

## Interface conventions

- `UiState.selection` is a list of `(layer id, shape index)`, or `(layer id, None)` for an image.
  `Select.items()` resolves it and skips entries that are gone; `Select.selected()` gives the one
  object if exactly one is selected (only then there are corner handles).
- Messages and questions go through `ui/ask.py`, never through `QMessageBox.question` and the like.
  Qt on GNOME/Wayland makes windows with a fixed size 20 pixels too small, which cuts off buttons.
- `ImageDialog` works on a copy of the `ImageLayer`; `apply()` copies size and colours back.
