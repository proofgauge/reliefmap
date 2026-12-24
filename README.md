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
reliefmap sheet -o docs/proof-sheet.png
reliefmap studio --open
```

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

## License

MIT © 2026 proofgauge
