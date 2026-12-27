"""Cartographic renderer: Swiss hillshading, hypsometric tints, bathymetry, contours and map furniture."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reliefmap.elevation import ElevationGrid, read_grid
from reliefmap.elevation import load_dem as load_dem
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
    dem: str | Path | np.ndarray | None = None


def resample(dem: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear interpolation cannot invent new peaks or ocean trenches."""
    if dem.shape == (height, width):
        return dem
    lo, hi = float(dem.min()), float(dem.max())
    if hi == lo:
        return np.full((height, width), lo, dtype=np.float64)
    # Work in relative heights to preserve small variations on high plateaux.
    img = Image.fromarray(((dem - lo) / (hi - lo)).astype(np.float32))
    scaled = np.asarray(img.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float64)
    return np.clip(lo + scaled * (hi - lo), lo, hi)


def masked_terrain(grid: ElevationGrid, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample valid heights separately from their binary coverage mask."""
    if grid.missing is None:
        return resample(grid.values, width, height), np.ones((height, width), dtype=bool)
    size = (width, height)
    weights = Image.fromarray((~grid.missing).astype(np.float32))
    visible = np.asarray(weights.resize(size, Image.Resampling.NEAREST), dtype=bool)
    lo, hi = grid.bounds
    if hi == lo:
        return np.full((height, width), lo), visible
    # Interpolate weighted heights, then renormalize. A placeholder median
    # must not pull a valid coastline up toward an inland plateau.
    relative = (grid.values - lo) / (hi - lo)
    relative[grid.missing] = 0
    weighted = Image.fromarray(relative.astype(np.float32))
    numerator = np.asarray(weighted.resize(size, Image.Resampling.BILINEAR), dtype=float)
    support = np.asarray(weights.resize(size, Image.Resampling.BILINEAR), dtype=float)
    ratio = np.divide(numerator, support, out=np.zeros_like(numerator), where=support > 0)
    # Interior voids need a finite value for shading even though the final
    # alpha channel suppresses their entire footprint.
    ratio[support == 0] = (grid.values[grid.missing][0] - lo) / (hi - lo)
    return np.clip(lo + (hi - lo) * ratio, lo, hi), visible


def prepare_terrain(
    p: ReliefPreset, width: int, height: int, opt: RenderOptions
) -> tuple[np.ndarray, ReliefPreset, ElevationGrid | None]:
    """Use the same input elevation range for lighting, legends and every animation frame."""
    if opt.dem is None:
        return generate_dem(p, width, height, opt.seed), p, None
    grid = read_grid(opt.dem)
    style = replace(p, title="Custom DEM", elevation_range=grid.bounds)
    return resample(grid.values, width, height), style, grid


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
    dem, p, _ = prepare_terrain(get_preset(preset), width, height, opt)
    return shade_dem(dem, p, opt)


def shade_dem(dem: np.ndarray, p: ReliefPreset, opt: RenderOptions | None = None) -> np.ndarray:
    opt = opt or RenderOptions()
    h_px, w_px = dem.shape
    az = p.sun_azimuth if opt.sun_azimuth is None else float(opt.sun_azimuth)
    alt = p.sun_altitude if opt.sun_altitude is None else float(opt.sun_altitude)
    exag = p.exaggeration if opt.exaggeration is None else float(opt.exaggeration)
    interval = p.contour_interval if opt.contour_interval is None else float(opt.contour_interval)
    if not np.isfinite([az, alt, exag, interval]).all():
        raise ValueError("lighting and relief parameters must be finite")
    if interval <= 0:
        raise ValueError("contour interval must be positive")
    if exag <= 0:
        raise ValueError("exaggeration must be positive")

    lo, hi = p.elevation_range
    span = max(hi - lo, 1e-6)
    relief_px = p.relief_fraction * h_px * exag
    z = (dem - lo) * (relief_px / span)  # relative relief in pixels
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
    grad = np.hypot(gx, gy)
    d = np.abs(dem - sea) / np.maximum(grad, 1e-9)
    return np.clip(1.1 - d, 0.0, 1.0) * (grad > 1e-9)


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

    # Tiny previews have room for the neatline only. Size labels to both dimensions.
    if w < 280 or h < 108:
        return np.asarray(rgb, dtype=np.float64) / 255.0
    s = max(10, int(round(min(h * 0.030, w / 32))))
    font = load_font(s, bold=True)
    small = load_font(max(8, int(s * 0.62)))
    pad = m + max(6, int(min(w, h) * 0.018))

    # title cartouche bottom-left
    title = p.title.upper()
    tb = draw.textbbox((0, 0), title, font=font)
    sub = "ELEVATION  ·  METRES" if opt.dem is not None else "PROCEDURAL TERRAIN"
    sb = draw.textbbox((0, 0), sub, font=small)
    bw = max(tb[2] - tb[0], sb[2] - sb[0]) + s * 1.4
    bh = s * 2.5
    x0, y1 = pad, h - pad
    draw.rectangle([x0, y1 - bh, x0 + bw, y1], fill=(247, 242, 232, 225), outline=ink, width=1)
    draw.text((x0 + s * 0.7, y1 - bh + s * 0.35), title, font=font, fill=ink)
    draw.text((x0 + s * 0.7, y1 - s * 0.95), sub, font=small, fill=(70, 58, 46, 230))

    # north arrow top-right
    nx, ny = w - pad - s * 0.9, pad + s * 1.75
    L = s * 1.6
    draw.polygon([(nx, ny - L * 0.55), (nx - L * 0.28, ny + L * 0.45), (nx, ny + L * 0.2)], fill=ink)
    draw.polygon([(nx, ny - L * 0.55), (nx + L * 0.28, ny + L * 0.45), (nx, ny + L * 0.2)],
                 fill=(247, 242, 232, 235), outline=ink)
    nb = draw.textbbox((0, 0), "N", font=small)
    draw.text((nx - (nb[2] - nb[0]) / 2, ny - L * 0.55 - s * 0.8), "N", font=small, fill=ink)

    # elevation legend bottom-right
    lo, hi = p.elevation_range
    sea = p.sea_level

    def height_text(value: float) -> str:
        if value.is_integer():
            return f"{value:,.0f}"
        return f"{value:,.3f}".rstrip("0").rstrip(".")

    low, high = height_text(float(lo)), height_text(float(hi))
    labels = [(lo, low), (hi, f"{high} {p.unit}")] if low != high else [(lo, f"{low} {p.unit}")]
    required = sum(draw.textlength(text, font=small) for _, text in labels) + 2 * s
    lw, lh = max(s * 7.0, required), s * 0.55
    if x0 + bw + 2 * s + lw > w - pad:
        return np.asarray(rgb, dtype=np.float64) / 255.0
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
    for e, label in labels:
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
    dem, style, _ = prepare_terrain(get_preset(preset), width, height, opt)
    img = shade_dem(dem, style, opt)
    if opt.furniture:
        img = add_furniture(img, style, opt)
    return Image.fromarray(to_uint8(img))
