# knitwear-designer
A vibe coded knitwear designer, meant for designing fairisle and intarsia garments to knit on the knitting machine

It runs locally in Python. Garment shapes come from the Singer Classic Series booklets, the drawing
grid has the proportions of your own test swatch, and every colour is counted to estimate yarn.

## Install and start

Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m knitwear
```

## How to use it

1. **Garment**: choose a pattern (2, 3, 4 or 8 ply raglan; 4 or 5 ply set-in), size, neckline, sleeve
   and welt. "Rounded" is the neckline drawn in the size I spreadsheet, scaled to the other sizes;
   *Edit curve* changes it.
2. **Yarn and swatches**: enter the width, height, stitches, rows and weight of a rested swatch. It
   sets the gauge and the stitches per gram. A rib and a fair isle swatch are optional.
3. **Gauge from / Keep**: with *Booklet stitch counts* the swatch changes the finished size; with
   *Booklet size in cm* stitches, rows and shapings are recalculated from the swatch.
4. **Draw**. Shapes stay editable (Select tool): click one, or drag a box around several to move,
   recolour, copy or delete them together. Shift-click adds or removes one, and Shift-drag starts a
   box on top of a large image. While drawing, Shift gives circles, squares and 45 degree lines.
   Wheel zooms, space or the middle button moves the chart, Ctrl+0 fits it.
5. **Fair isle**: Layers > Add > Fair isle. Edit one repeat, in the panel or with the Stitches tool on
   the chart, and every copy follows. Widths are limited to divisors of the 24-stitch punchcard. The
   Checks tab warns about long floats, more than two colours in a row, artwork that the card does not
   knit and seams that do not match. To change one stitch only, add a Stitches layer first.
6. **Images**: File > Import image, then choose the size and the yarn colours. The image starts as wide
   as the panel, and the preview shows it on the panel. You can still move and resize it afterwards. For
   logos and drawings there are options to keep thin lines and to leave out the background.
7. **Match the seams**: tick *Attached pieces* above the chart (key A) to see the pieces that are sewn
   to this one, faded, against its edges: the back at the side seams, the sleeves at the armholes, and
   a sleeve against itself. Choose how many centimetres are shown. Point at a faded stitch to read its
   piece, row and needle at the bottom of the window. At straight and raglan seams the picture is
   exact; around a curved armhole it is right at the seam and gets distorted farther away.
8. **3D preview** (button above the chart, or Ctrl+3): the pieces sewn together on a simple body. Drag
   to turn, scroll to zoom, drag with the right button to move. The window can stay open while you
   draw; it follows every change. It gives an impression of the garment, not of the fit: the body is
   derived from the size of the garment. It needs a graphics driver with OpenGL 3.3.
9. **Save** as an ordinary `.zip` file (older `.knit` designs still open); export charts with shaping instructions (PDF), a panel (PNG) or a
   punchcard. Charts can show the purl side, which is what you see on the machine.

## For developers

`docs/ARCHITECTURE.md` describes the modules, the template format and the file format.
Run the tests with `.venv/bin/python -m pytest`.
