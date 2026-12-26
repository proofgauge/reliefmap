"""Still and animated map rendering plus PNG/GIF/MP4 export."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from reliefmap.elevation import read_grid
from reliefmap.presets import ReliefPreset, get_preset
from reliefmap.render import (
    RenderOptions,
    add_furniture,
    generate_dem,
    masked_terrain,
    prepare_terrain,
    resample,
    shade_dem,
    to_uint8,
)

FORMATS = ("png", "gif", "mp4")
ANIMATIONS = ("sun", "flyover")


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _require_ffmpeg() -> None:
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg was not found on PATH; install ffmpeg for GIF/MP4 export")


def infer_format(output: str | Path, fmt: str | None = None) -> str:
    if fmt:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
        return fmt
    ext = Path(output).suffix.lower()
    if ext == ".png":
        return "png"
    if ext == ".gif":
        return "gif"
    if ext in (".mp4", ".m4v", ".mov"):
        return "mp4"
    raise ValueError(f"cannot infer format from {output!r}; pass --format png|gif|mp4")


def check_size(width: int, height: int) -> None:
    if width < 16 or height < 16 or width > 7680 or height > 4320:
        raise ValueError("resolution must be between 16x16 and 7680x4320")


def resolve_dem(dem: str | Path | np.ndarray | None) -> np.ndarray | None:
    """Resolve an optional DEM using the same validation as the renderer."""
    return None if dem is None else read_grid(dem).values


class MapScene:
    """A prepared DEM that can be shaded repeatedly (e.g. for a sun-azimuth sweep)."""

    def __init__(
        self,
        preset: str | ReliefPreset = "swiss-alps",
        *,
        width: int = 960,
        height: int = 672,
        options: RenderOptions | None = None,
    ) -> None:
        check_size(width, height)
        self.preset = get_preset(preset)
        self.width = width
        self.height = height
        self.options = options or RenderOptions()
        self.dem, self.display_preset, self.grid = prepare_terrain(
            self.preset, width, height, self.options
        )

    def frame(self, options: RenderOptions | None = None) -> np.ndarray:
        # The scene owns the prepared terrain even when a frame overrides its lighting.
        opt = self.options if options is None else replace(options, dem=self.options.dem)
        img = shade_dem(self.dem, self.display_preset, replace(opt, dem=None))
        if opt.furniture:
            img = add_furniture(img, self.display_preset, opt)
        return to_uint8(img)

    def still(self, *, transparent_nodata: bool = False) -> np.ndarray:
        """Return RGB, or RGBA with the original invalid sample footprint hidden."""
        if not transparent_nodata:
            return self.frame(self.options)
        if self.grid is None:
            raise ValueError("Transparent NoData requires a custom DEM")
        terrain, visible = masked_terrain(self.grid, self.width, self.height)
        img = shade_dem(terrain, self.display_preset, self.options)
        if self.options.furniture:
            img = add_furniture(img, self.display_preset, self.options)
        rgba = np.empty((self.height, self.width, 4), dtype=np.uint8)
        rgba[..., :3] = to_uint8(img)
        rgba[..., 3] = 255
        rgba[~visible] = 0
        return rgba

    def animation(self, frames: int, kind: str = "sun", sweep: float = 360.0) -> Iterator[np.ndarray]:
        """Yield frames of a seamless loop: rotating sun azimuth or a slow flyover pan."""
        if kind not in ANIMATIONS:
            raise ValueError(f"unknown animation {kind!r}; choose from {', '.join(ANIMATIONS)}")
        if frames < 1:
            raise ValueError("frames must be >= 1")
        base_az = self.preset.sun_azimuth if self.options.sun_azimuth is None else self.options.sun_azimuth
        if kind == "sun":
            for i in range(frames):
                az = (base_az + sweep * i / frames) % 360.0
                yield self.frame(replace(self.options, sun_azimuth=az))
            return
        # flyover: pan a window across a larger DEM while the sun swings gently
        big_w = int(self.width * 1.5)
        big_h = int(self.height * 1.5)
        if self.grid is not None:
            big = resample(self.grid.values, big_w, big_h)
        else:
            big = generate_dem(self.preset, big_w, big_h, self.options.seed)
        for i in range(frames):
            ph = 2 * np.pi * i / frames
            ox = int(round((big_w - self.width) * (0.5 + 0.5 * np.cos(ph))))
            oy = int(round((big_h - self.height) * (0.5 + 0.5 * np.sin(ph))))
            crop = big[oy : oy + self.height, ox : ox + self.width]
            az = (base_az + 40.0 * np.sin(ph)) % 360.0
            img = shade_dem(crop, self.display_preset, replace(self.options, sun_azimuth=az, dem=None))
            if self.options.furniture:
                img = add_furniture(img, self.display_preset, self.options)
            yield to_uint8(img)


def render_still(
    preset: str | ReliefPreset = "swiss-alps",
    *,
    width: int = 960,
    height: int = 672,
    dem: str | Path | np.ndarray | None = None,
    transparent_nodata: bool = False,
    **opts,
) -> np.ndarray:
    options = RenderOptions(dem=dem, **opts)
    return MapScene(preset, width=width, height=height, options=options).still(transparent_nodata=transparent_nodata)


def _encode_mp4(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", "-f", "mp4", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _encode_gif(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    vf = ("split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];"
          "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle")
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
           "-vf", vf, "-loop", "0", "-f", "gif", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)


def render_to_file(
    output: str | Path,
    preset: str | ReliefPreset = "swiss-alps",
    *,
    fmt: str | None = None,
    width: int = 960,
    height: int = 672,
    duration: float = 4.0,
    fps: float = 12.0,
    animation: str = "sun",
    sweep: float = 360.0,
    dem: str | Path | np.ndarray | None = None,
    progress: Callable[[int, int], None] | None = None,
    transparent_nodata: bool = False,
    **opts,
) -> dict:
    """Render a still (PNG) or animation (GIF/MP4) to ``output`` and return a report dict."""
    out = Path(output)
    kind = infer_format(out, fmt)
    if transparent_nodata and (kind != "png" or dem is None):
        raise ValueError("Transparent NoData requires a custom DEM and PNG output")
    if isinstance(dem, (str, Path)) and out.exists() and out.samefile(dem):
        raise ValueError("output must not overwrite the input DEM")
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    options = RenderOptions(dem=dem, **opts)
    scene = MapScene(preset, width=width, height=height, options=options)
    # Publish only a complete render. Keep the staged file on the destination filesystem.
    with tempfile.TemporaryDirectory(prefix=".reliefmap-", dir=out.parent) as tmp:
        seq = Path(tmp)
        staged = seq / f"output.{kind}"
        if kind == "png":
            pixels = scene.still(transparent_nodata=transparent_nodata)
            Image.fromarray(pixels).save(staged, optimize=True)
            frames = 1
        else:
            _require_ffmpeg()
            if not np.isfinite([duration, fps, sweep, duration * fps]).all():
                raise ValueError("duration, fps and sweep must be finite")
            if duration <= 0 or fps <= 0:
                raise ValueError("duration and fps must be positive")
            n = max(2, int(round(duration * fps)))
            frames = 0
            for i, frame in enumerate(scene.animation(n, animation, sweep)):
                Image.fromarray(frame).save(seq / f"frame_{i:05d}.png", compress_level=1)
                frames += 1
                if progress is not None:
                    progress(frames, n)
            encode = _encode_mp4 if kind == "mp4" else _encode_gif
            try:
                encode(seq, staged, fps)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"ffmpeg failed to encode {kind} (exit {error.returncode})") from error
        if not staged.stat().st_size:
            raise RuntimeError("render produced an empty file")
        staged.replace(out)
    name = preset if isinstance(preset, str) else preset.name
    if options.dem is not None and isinstance(dem, (str, Path)):
        name = f"{name} (DEM {Path(dem).name})"
    report = {
        "preset": name,
        "output": str(out),
        "format": kind,
        "frames": frames,
        "resolution": f"{width}x{height}",
        "seconds": round(time.perf_counter() - started, 3),
    }
    if transparent_nodata:
        report["transparent_pixels"] = int(np.count_nonzero(pixels[..., 3] == 0))
    if scene.grid is not None:
        report["dem"] = {
            "rows": scene.grid.values.shape[0],
            "columns": scene.grid.values.shape[1],
            "range_m": list(scene.grid.bounds),
            "filled_samples": scene.grid.filled,
        }
    return report
