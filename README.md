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
  band uses the GDAL_NODATA tag when present. For example, an unsigned 32-bit
  band with a marker of `4294967295` treats that sample as missing. A signed
  elevation of −1 m remains valid unless explicitly marked. Colour images are
  rejected. Masked and nonfinite samples follow the same median rule in all formats.
- Convert geographic coordinates, rotated grids, units and vertical datums
  upstream. This renderer reads pixel samples, fits them to the canvas and uses
  artistic vertical relief. It does not reproject, retain geographic metadata or
  calculate survey-grade slopes. Choose a suitable preset for the sea level.
- Compass azimuth is clockwise from north. On a slope rising at 45° to the north,
  a single light at 45° above the southern horizon gives intensity 1. From the
  north it gives 0. Presets combine multiple lights to keep shadows readable.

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

## Saving maps and checking playback

```sh
reliefmap dem -o ridge.npy --resolution 64x48
reliefmap render --dem ridge.npy -o sun.gif --resolution 128x96 --fps 3 --duration 0.67 --json
reliefmap render --dem ridge.npy -o sun.mp4 --resolution 129x97 --fps 4 --duration 0.4 --json
```

Use an explicit `.npy` suffix for `dem`. Export keeps the exact name, including
an uppercase `.NPY`. The minimum raw grid is 2×2, and a rendered map needs
at least 16×16 pixels. Both accept up to 7680×4320. A proof sheet needs a
writable image suffix such as `.png` and can contain at most 33,177,600 pixels.

`render`, `sheet` and `dem` write to a temporary directory beside the destination.
A successful export replaces an existing regular file. If writing or encoding
fails, the previous file stays intact. The output file itself cannot be a
symlink. Rendering rejects paths that refer to the source DEM, including
hard links and paths such as `new/../ridge.npy`. Leave enough free space for
the intermediate PNG frames. When using `-f`, match any recognized render
extension and avoid DEM extensions. With no `-o`, `-f gif` writes `relief.gif`.

`--json` and `render_to_file` return `requested_resolution` and the exported
`resolution`. H.264 output pads an odd width or height by one pixel on the
right or bottom. The MP4 above is 130×98. Animations use the nearest whole
frame count with a minimum of two. Compare `requested_duration` and
`requested_fps` with the playback `duration` in seconds and the average `fps`.
The MP4 contains two frames and plays for 0.5 s. `seconds` measures the time
spent rendering.

GIF stores delays in 10 ms ticks. The renderer rounds cumulative frame
times, including the final loop boundary. The two frames above last 330 ms
and 340 ms. Each GIF frame must fit in 1 to 65,535 ticks, so the accepted
rate is 100/65,535 through 100 fps. Some viewers slow very short delays.
Use MP4 for more precise playback.

Run `python -m pip install -e '.[dev]'` and `python -m pytest -W error` for the full
test suite. Install FFmpeg and ffprobe on PATH to exercise the GIF and MP4 cases.

## CLI reference

```text
reliefmap render   render a still map (PNG) or a sun-sweep / flyover animation (GIF/MP4)
  -p, --preset NAME          swiss-alps | fuji-volcano | grand-canyon | fjord-archipelago | caldera-lake | mars-olympus
  --dem PATH                 custom heightfield (.npy, .asc, .tif)
  -o, --output PATH          output path (.png, .gif or .mp4)
  -f, --format FMT           choose a format matching any recognized extension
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

Studio accepts animations up to 1280 pixels per side, 0.5 to 20 seconds
and 1 to 30 fps. Choose PNG for the 1920×1344 option. For larger animations
use the CLI. Studio rejects unsupported animation sizes and timing to avoid
distorting the map or changing the requested playback.

On a first render, drainage uses a padded border and groups independent
cells while retaining the elevation and neighbour order. Swiss terrain
also uses separate horizontal and vertical coordinates for the initial
noise pass. Run `python -m pytest -q tests/test_terrain_routing.py` to
compare finite grids against direct calculations. A grid with no rows or
columns now returns an empty copy from `fill_depressions`.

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
