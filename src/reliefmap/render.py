"""Cartographic renderer: Swiss hillshading, hypsometric tints, bathymetry, contours and map furniture."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reliefmap.presets import ReliefPreset, get_preset
from reliefmap.shading import (
    ambient_occlusion,
    color_ramp,
    contour_lines,
    hex_rgb,
    horn_gradients,
    multidirectional_hillshade,
    slope_angle,
)
from reliefmap.terrain import gaussian_blur

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
)
_FONT_BOLD = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in (_FONT_BOLD if bold else ()) + tuple(_FONT_CANDIDATES):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - very old Pillow
        return ImageFont.load_default()


@dataclass
class RenderOptions:
    seed: int | None = None
    sun_azimuth: float | None = None
    sun_altitude: float | None = None
    contour_interval: float | None = None
    exaggeration: float | None = None
    show_contours: bool = True
    furniture: bool = True
    dem: np.ndarray | None = None


def load_dem(path: str | Path) -> np.ndarray:
    """Load a heightfield from .npy, ESRI ASCII grid (.asc/.txt) or GeoTIFF (.tif/.tiff)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"DEM not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p)
    elif suffix in (".asc", ".txt", ".grd"):
        arr = _read_ascii_grid(p)
    elif suffix in (".tif", ".tiff"):
        arr = np.asarray(Image.open(p), dtype=np.float64)
    else:
        raise ValueError(f"unsupported DEM format {suffix!r}; use .npy, .asc or .tif")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2 or min(arr.shape) < 2:
        raise ValueError("DEM must be a 2-D array of at least 2x2 samples")
    bad = ~np.isfinite(arr) | (arr <= -9999)
    if bad.all():
        raise ValueError("DEM contains no valid elevation samples")
    if bad.any():
        arr = np.where(bad, np.nanmedian(arr[~bad]), arr)
    return arr


def _read_ascii_grid(p: Path) -> np.ndarray:
    header: dict[str, float] = {}
    with p.open() as fh:
        lines = fh.read().splitlines()
    idx = 0
    while idx < len(lines):
        parts = lines[idx].split()
        if len(parts) == 2 and not _is_number(parts[0]):
            header[parts[0].lower()] = float(parts[1])
            idx += 1
        else:
            break
    if "ncols" not in header or "nrows" not in header:
        raise ValueError("ASCII grid header must define ncols and nrows")
    ncols, nrows = int(header["ncols"]), int(header["nrows"])
    values = np.fromstring(" ".join(lines[idx:]), sep=" ")
    if values.size != ncols * nrows:
        raise ValueError(f"ASCII grid expected {ncols * nrows} values, found {values.size}")
    arr = values.reshape(nrows, ncols)
    nodata = header.get("nodata_value")
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    return arr


def _is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def resample(dem: np.ndarray, width: int, height: int) -> np.ndarray:
    img = Image.fromarray(dem.astype(np.float32), mode="F")
    return np.asarray(img.resize((width, height), Image.BICUBIC), dtype=np.float64)


def generate_dem(preset: str | ReliefPreset, width: int, height: int, seed: int | None = None) -> np.ndarray:
    p = get_preset(preset)
    return p.generator(width, height, p.seed if seed is None else int(seed))


def _mix(a: np.ndarray, b: np.ndarray | tuple[float, float, float], t: np.ndarray | float) -> np.ndarray:
    t = np.asarray(t)
    if t.ndim == a.ndim - 1:
        t = t[..., None]
    return a * (1.0 - t) + np.asarray(b) * t


def render_map(
    preset: str | ReliefPreset = "swiss-alps",
    width: int = 960,
    height: int = 672,
    options: RenderOptions | None = None,
    **overrides,
) -> np.ndarray:
    """Render one shaded-relief topographic map as a float RGB array in [0, 1]."""
    opt = options or RenderOptions()
    if overrides:
        opt = replace(opt, **overrides)
    p = get_preset(preset)
    if opt.dem is not None:
        dem = resample(np.asarray(opt.dem, dtype=np.float64), width, height)
        lo, hi = np.percentile(dem, 0.5), np.percentile(dem, 99.8)
        if hi - lo < 1e-9:
            hi = lo + 1.0
        p = replace(p, elevation_range=(float(dem.min()), float(dem.max())))
    else:
        dem = generate_dem(p, width, height, opt.seed)
    return shade_dem(dem, p, opt)


def shade_dem(dem: np.ndarray, p: ReliefPreset, opt: RenderOptions | None = None) -> np.ndarray:
    opt = opt or RenderOptions()
    h_px, w_px = dem.shape
    az = p.sun_azimuth if opt.sun_azimuth is None else float(opt.sun_azimuth)
    alt = p.sun_altitude if opt.sun_altitude is None else float(opt.sun_altitude)
    exag = p.exaggeration if opt.exaggeration is None else float(opt.exaggeration)
    interval = p.contour_interval if opt.contour_interval is None else float(opt.contour_interval)
    if interval <= 0:
        raise ValueError("contour interval must be positive")
    if exag <= 0:
        raise ValueError("exaggeration must be positive")

    lo, hi = p.elevation_range
    span = max(hi - lo, 1e-6)
    relief_px = p.relief_fraction * h_px * exag
    z = dem * (relief_px / span)  # elevation expressed in pixels of vertical relief
    zs = gaussian_blur(z, 0.7)
    dzdx, dzdy = horn_gradients(zs)

    hs = multidirectional_hillshade(dzdx, dzdy, az, alt, mix=p.multidirectional)
    hs_key = multidirectional_hillshade(dzdx, dzdy, az, alt, mix=0.25)
    ao = ambient_occlusion(z, relief_px)
    slope = np.degrees(slope_angle(dzdx, dzdy))

    sea = p.sea_level
    land_mask = dem >= sea
    base = color_ramp(dem, p.land_ramp)
    water = color_ramp(dem, p.sea_ramp)
    base = np.where(land_mask[..., None], base, water)

    # rock on steep slopes
    rock = np.clip((slope - p.rock_slope) / 16.0, 0.0, 1.0) * p.rock_strength
    rock = np.where(land_mask, rock, rock * 0.35)
    base = _mix(base, hex_rgb(p.rock_color), rock)

    # snow and glaciers on high, gentle ground
    if p.snow_line is not None:
        snow = np.clip((dem - p.snow_line) / (0.10 * span), 0.0, 1.0)
        snow *= np.clip(1.0 - (slope - 30.0) / 22.0, 0.15, 1.0)
        snow *= land_mask
        base = _mix(base, hex_rgb(p.snow_color), snow * 0.92)

    # Swiss light model: hillshade modulates luminance, warm light / cool shadow tints
    flat = np.sin(np.radians(alt))
    tone = np.clip(hs / max(flat, 0.2), 0.0, 1.6)
    lum = 0.50 + 0.50 * np.clip(tone, 0.0, 1.25) ** 0.9
    lum = np.clip(lum, 0.42, 1.12)
    out = base * lum[..., None]
    shadow = np.clip((flat - hs_key) / max(flat, 0.2), 0.0, 1.0) ** 1.1
    lit = np.clip((hs_key - flat) / max(1.0 - flat, 0.2), 0.0, 1.0)
    out = _mix(out, hex_rgb(p.shadow_tint), shadow * p.tint_strength * 0.42)
    out = _mix(out, hex_rgb(p.lit_tint), lit * p.tint_strength * 0.28)
    out = out * (1.0 - p.ao_strength * 0.45 * ao[..., None])

    # water: gentler relief, depth shading
    water_lum = 0.86 + 0.14 * np.clip(tone, 0, 1.2)
    water_col = water * water_lum[..., None]
    water_col = water_col * (1.0 - 0.18 * ao[..., None])
    out = np.where(land_mask[..., None], out, water_col)

    if opt.show_contours:
        fade = None
        if p.flat_contour_fade > 0:
            fade = np.clip(slope / p.flat_contour_fade, 0.0, 1.0)
        # cartographic generalisation: contours follow a lightly smoothed DEM
        dem_c = gaussian_blur(dem, max(2.2, h_px / 260.0))
        minor, major = contour_lines(dem_c, interval, p.major_every, slope_fade=fade)
        c_minor = np.where(land_mask[..., None], hex_rgb(p.contour_color), hex_rgb(p.bathy_contour_color))
        c_major = np.where(land_mask[..., None], hex_rgb(p.contour_major_color), hex_rgb(p.bathy_contour_color))
        out = _mix(out, c_minor, minor * p.contour_opacity * np.where(land_mask, 1.0, 0.55))
        out = _mix(out, c_major, major * min(1.0, p.contour_opacity + 0.3) * np.where(land_mask, 1.0, 0.7))

    # shoreline
    if (land_mask.any()) and (~land_mask).any():
        shore = _shoreline(dem, sea)
        out = _mix(out, hex_rgb("#1f4f73"), shore * 0.85)
    return np.clip(out, 0.0, 1.0)


def _shoreline(dem: np.ndarray, sea: float) -> np.ndarray:
    gy, gx = np.gradient(dem)
    grad = np.maximum(np.hypot(gx, gy), 1e-9)
    d = np.abs(dem - sea) / grad
    return np.clip(1.1 - d, 0.0, 1.0) * (d < 1.1)


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def add_furniture(img: np.ndarray, p: ReliefPreset, opt: RenderOptions | None = None) -> np.ndarray:
    """Add a neatline, north arrow, scale-free title strip and elevation legend."""
    opt = opt or RenderOptions()
    rgb = Image.fromarray(to_uint8(img))
    h, w = img.shape[:2]
    draw = ImageDraw.Draw(rgb, "RGBA")
    ink = (38, 32, 26, 235)
    m = max(3, int(round(min(w, h) * 0.012)))
    draw.rectangle([m, m, w - 1 - m, h - 1 - m], outline=ink, width=max(1, m // 4))
    draw.rectangle([m + 3, m + 3, w - 4 - m, h - 4 - m], outline=(38, 32, 26, 120), width=1)

    s = max(10, int(round(h * 0.030)))
    font = load_font(s, bold=True)
    small = load_font(max(8, int(s * 0.62)))
    pad = m + max(6, int(h * 0.018))

    # title cartouche bottom-left
    title = p.title.upper()
    tb = draw.textbbox((0, 0), title, font=font)
    sub = "SHADED RELIEF  ·  SWISS HILLSHADE"
    sb = draw.textbbox((0, 0), sub, font=small)
    bw = max(tb[2] - tb[0], sb[2] - sb[0]) + s * 1.4
    bh = s * 2.5
    x0, y1 = pad, h - pad
    draw.rectangle([x0, y1 - bh, x0 + bw, y1], fill=(247, 242, 232, 225), outline=ink, width=1)
    draw.text((x0 + s * 0.7, y1 - bh + s * 0.35), title, font=font, fill=ink)
    draw.text((x0 + s * 0.7, y1 - s * 0.95), sub, font=small, fill=(70, 58, 46, 230))

    # north arrow top-right
    nx, ny = w - pad - s * 0.9, pad + s * 0.6
    L = s * 1.6
    draw.polygon([(nx, ny - L * 0.55), (nx - L * 0.28, ny + L * 0.45), (nx, ny + L * 0.2)], fill=ink)
    draw.polygon([(nx, ny - L * 0.55), (nx + L * 0.28, ny + L * 0.45), (nx, ny + L * 0.2)],
                 fill=(247, 242, 232, 235), outline=ink)
    nb = draw.textbbox((0, 0), "N", font=small)
    draw.text((nx - (nb[2] - nb[0]) / 2, ny - L * 0.55 - s * 0.8), "N", font=small, fill=ink)

    # elevation legend bottom-right
    lo, hi = p.elevation_range
    sea = p.sea_level
    lw, lh = s * 7.0, s * 0.55
    lx1, ly1 = w - pad, h - pad
    lx0 = lx1 - lw - s * 1.0
    ly0 = ly1 - lh - s * 1.9
    draw.rectangle([lx0 - s * 0.5, ly0 - s * 0.4, lx1, ly1], fill=(247, 242, 232, 225), outline=ink, width=1)
    steps = 64
    for i in range(steps):
        e = lo + (hi - lo) * (i + 0.5) / steps
        col = color_ramp(np.array([e]), p.sea_ramp if e < sea else p.land_ramp)[0]
        xa = lx0 + lw * i / steps
        xb = lx0 + lw * (i + 1) / steps
        draw.rectangle([xa, ly0 + s * 0.9, xb + 0.5, ly0 + s * 0.9 + lh], fill=tuple(int(c * 255) for c in col))
    draw.rectangle([lx0, ly0 + s * 0.9, lx0 + lw, ly0 + s * 0.9 + lh], outline=ink, width=1)
    for e, label in ((lo, f"{lo:,.0f}"), (hi, f"{hi:,.0f} {p.unit}")):
        t = (e - lo) / max(hi - lo, 1e-9)
        tx = lx0 + lw * t
        draw.line([tx, ly0 + s * 0.9 + lh, tx, ly0 + s * 1.1 + lh], fill=ink)
        bb = draw.textbbox((0, 0), label, font=small)
        tw = bb[2] - bb[0]
        tx = min(max(tx - tw / 2, lx0 - s * 0.3), lx1 - tw - s * 0.2)
        draw.text((tx, ly0), label, font=small, fill=ink)
    return np.asarray(rgb, dtype=np.float64) / 255.0


def render_image(
    preset: str | ReliefPreset = "swiss-alps",
    width: int = 960,
    height: int = 672,
    options: RenderOptions | None = None,
    **overrides,
) -> Image.Image:
    opt = options or RenderOptions()
    if overrides:
        opt = replace(opt, **overrides)
    img = render_map(preset, width, height, opt)
    if opt.furniture:
        img = add_furniture(img, _effective_preset(preset, opt), opt)
    return Image.fromarray(to_uint8(img))


def _effective_preset(preset: str | ReliefPreset, opt: RenderOptions) -> ReliefPreset:
    p = get_preset(preset)
    if opt.dem is not None:
        dem = np.asarray(opt.dem, dtype=np.float64)
        return replace(p, elevation_range=(float(np.nanmin(dem)), float(np.nanmax(dem))))
    return p
