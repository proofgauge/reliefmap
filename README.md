# reliefmap

Procedural **shaded-relief topographic maps** in the Swiss cartographic tradition: multi-directional Imhof-style hillshading, hypsometric elevation tints, bathymetry, crisp major/minor contours and map furniture. Pure CPU Python (NumPy + Pillow, ffmpeg for GIF/MP4).

![reliefmap demo: rotating sun-azimuth hillshade sweep over the Swiss Alps](docs/demo.gif)

![Cartographic proof sheet of the six presets](docs/proof-sheet.png)

## Features

- **Procedural DEMs**: domain-warped ridged multifractals, multiple-flow-direction stream-power incision, thermal (talus) relaxation and priority-flood depression filling.
- **Custom heightfields**: bring your own `.npy`, ESRI ASCII grid (`.asc`) or GeoTIFF (`.tif`) DEM.
- **Swiss hillshading**: four-light multi-directional hillshade blended with the key north-west light, warm sunlit slopes, cool violet-blue shadows and multi-scale ambient occlusion.
- **Hypsometric cartography**: per-preset elevation ramps, slope-based rock shading, snow lines, depth-graded bathymetry, shoreline and bathymetric contours.
- **Contours**: anti-aliased, screen-space-width minor contours with heavier major contours (every 5th), cartographically generalised.
- **Map furniture**: neatline, title cartouche, north arrow and elevation legend.
- **Animation**: seamless rotating sun-azimuth sweep or flyover pan, exported as GIF or MP4.
- **`reliefmap studio`**: local dark-mode web UI (stdlib `http.server`).

## Presets

| Preset | Description |
| --- | --- |
| `swiss-alps` | Imhof-style alpine relief: snow caps, emerald valleys, warm lit slopes and cool violet shadows |
| `fuji-volcano` | Symmetrical stratovolcano cone with radial gullies (osawa), summit crater and wooded foothills |
| `grand-canyon` | Terraced red-rock plateau incised by a meandering gorge and branching side canyons |
| `fjord-archipelago` | Glacial coastal fjords cutting a mountain coast, skerry archipelago and deep bathymetric contours |
| `caldera-lake` | Volcanic ring island surrounding a deep turquoise crater lake with a central resurgent cone |
| `mars-olympus` | Rust-ochre Martian shield volcano with nested summit calderas, basal scarp and cratered plain |

## Quickstart

```bash
pip install .

reliefmap render -p swiss-alps -o alps.png --resolution 1600x1120
reliefmap render -p grand-canyon -o canyon.gif --resolution 640x448 --duration 4 --fps 12
reliefmap render --dem my_dem.tif -p fjord-archipelago -o custom.png
reliefmap render -p swiss-alps -o docs/demo.gif --resolution 480x336 --duration 4 --fps 10
reliefmap sheet -o docs/proof-sheet.png
reliefmap studio --open
```

## Using your own elevations

A preset selects the colours and shading style for your grid. A custom map is
titled **Custom DEM**. Built-in landscapes are synthetic and do not represent a
survey of the named location. The bundled Studio uses the built-in landscapes.

From the repository root, try [the synthetic ridge](docs/ridge.asc).
The first row is the north edge. One missing sample will be filled with the
median of the other 47 values.

```sh
reliefmap render --dem docs/ridge.asc -o ridge.png --resolution 800x600 --json
```

The report includes `"dem": {"rows": 6, "columns": 8, "range_m": [400.0, 4100.0], "filled_samples": 1}`.
The range covers the source grid, including during a flyover. If the fill count is
large, repair the grid before drawing conclusions. Median filling produces a
visual placeholder and cannot recover unobserved terrain.

- Provide a north-up, real-valued 2D grid of at least 2×2 samples in metres.
  The first column is west. Use the grid's original aspect ratio to avoid stretching.
  Resizing uses bilinear interpolation. A thumbnail below 280 px wide or 108 px
  high keeps just the border to avoid overlapping labels.
- NumPy arrays preserve all finite depths, including −9,999 m. Mark missing samples
  with NaN or a mask. A raw array uses its actual values even when they are very low.
- ESRI ASCII grids accept `NODATA_value` (default −9999). A single grayscale TIFF
  band uses the GDAL_NODATA tag when present. Colour images are rejected.
  Masked and nonfinite samples follow the same median rule in all formats.
- Convert geographic coordinates, rotated grids, units and vertical datums
  upstream. This renderer reads pixel samples, fits them to the canvas and uses
  artistic vertical relief. It does not reproject, retain geographic metadata or
  calculate survey-grade slopes. Choose a suitable preset for the sea level.
- Compass azimuth is clockwise from north. On a slope rising at 45° to the north,
  a single light at 45° above the southern horizon gives intensity 1. From the
  north it gives 0. Presets combine multiple lights to keep shadows readable.
- PNG, GIF and MP4 renders replace existing files only after success. Rendering
  to the input DEM itself or one of its filesystem aliases is rejected. Allow
  space for the intermediate PNG frames beside the destination during animation.

### Export a transparent elevation overlay

```sh
reliefmap render --dem docs/ridge.asc --transparent-nodata --no-furniture \
  --resolution 800x600 --json -o overlay.png
```

The missing sample on row 5, column 7 produces exactly 10,000 transparent
pixels. The report keeps the original sample count and adds
`transparent_pixels`. Python callers can pass `transparent_nodata=True` to
`render_to_file`, `render_still` or `MapScene.still`. The default stays RGB.

This PNG option keeps valid zero and negative elevations opaque. A binary
nearest-neighbour mask preserves cell boundaries. Elevations near a gap
use bilinear interpolation renormalized over valid neighbours. The median
still fills unsupported interiors for shading, so adjacent shadows can
remain artificial. Very small holes may disappear when downsampling.
The final mask clips any labels over missing samples. Use `--no-furniture`
for overlays. GIF and MP4 exports do not accept this option.

Run `python -m pip install -e '.[dev]'` and `python -m pytest -W error` for the full
test suite. Install FFmpeg on PATH to exercise the GIF and MP4 cases.

## CLI reference

```text
reliefmap render   render a still map (PNG) or a sun-sweep / flyover animation (GIF/MP4)
  -p, --preset NAME          swiss-alps | fuji-volcano | grand-canyon | fjord-archipelago | caldera-lake | mars-olympus
  --dem PATH                 custom heightfield (.npy, .asc, .tif)
  -o, --output PATH          output path (.png, .gif or .mp4)
  -f, --format FMT           override format from extension
  --seed N                   terrain seed
  --sun-azimuth DEG          direction the sun shines from (default 315, north-west)
  --sun-altitude DEG         sun altitude above the horizon
  --contour-interval M       minor contour interval in metres
  --exaggeration X           vertical exaggeration multiplier
  --no-contours              hide contour lines
  --no-furniture             hide neatline, title, north arrow and legend
  --animation sun|flyover    animation style for GIF/MP4
  --sweep DEG                sun rotation over the loop (default 360)
  --duration S --fps N       loop length and frame rate
  --resolution WxH           e.g. 1920x1344
  --progress --json          progress on stderr / JSON report

reliefmap sheet    6-preset cartographic proof sheet (-o, --cell-width, --seed)
reliefmap studio   local web UI (--host, --port, --open)
reliefmap dem      export a preset heightfield as .npy (-p, -o, --seed, --resolution)
reliefmap list     list presets
```

## Python API

```python
import numpy as np
from reliefmap import MapScene, RenderOptions, generate_dem, render_still, render_to_file

# still map as uint8 RGB
img = render_still("fuji-volcano", width=1280, height=896, sun_azimuth=300, exaggeration=1.2)

# raw DEM in metres
dem = generate_dem("caldera-lake", 800, 560, seed=4)
np.save("caldera.npy", dem)

# sun-azimuth sweep
render_to_file("sweep.mp4", "swiss-alps", width=960, height=672, duration=6, fps=15, animation="sun")

# reuse one DEM for many light directions
scene = MapScene("mars-olympus", width=960, height=672, options=RenderOptions(furniture=False))
frames = list(scene.animation(24, "sun"))
```

## reliefmap studio

```bash
reliefmap studio --port 8765 --open
```

Open <http://127.0.0.1:8765/>: pick a terrain, drag the sun azimuth / altitude, contour interval and exaggeration sliders, toggle contours and furniture, preview live, and export PNG, GIF (sun sweep or flyover) or MP4.

Studio keeps up to twelve prepared terrains in memory, keyed by preset, seed and
preview dimensions. Changing light, contours or labels reuses that terrain.
While one preview is rendering, newer input replaces the pending request. An
older result cannot overwrite a newer view. Use **Preview failed — retry** to
repeat a failed render with the current controls. Export captures the selected
preset and uses that name even if you switch maps before the file is ready.

Run `python -m pytest -q tests/test_preview_cache.py` to check terrain reuse
and rendering parity. The browser check below also exercises a delayed request,
a burst of slider input, retry and a preset change during export.

## License

MIT © 2026 proofgauge

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `reliefmap studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```
