"""Hillshading, ambient occlusion, hypsometric tints, bathymetry and contour lines."""

from __future__ import annotations

import numpy as np

from reliefmap.terrain import gaussian_blur


def hex_rgb(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def horn_gradients(h: np.ndarray, cellsize: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Horn's 3x3 gradient. Returns (dz/dx east, dz/dy north) with rows running north->south."""
    p = np.pad(h, 1, mode="edge")
    z1, z2, z3 = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    z4, z6 = p[1:-1, :-2], p[1:-1, 2:]
    z7, z8, z9 = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dzdx = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8.0 * cellsize)
    dzdy = ((z1 + 2 * z2 + z3) - (z7 + 2 * z8 + z9)) / (8.0 * cellsize)
    return dzdx, dzdy


def hillshade(
    dzdx: np.ndarray,
    dzdy: np.ndarray,
    azimuth: float = 315.0,
    altitude: float = 45.0,
) -> np.ndarray:
    """Lambertian hillshade in [0, 1]; azimuth is the compass direction the sun shines from."""
    # In east, north, up coordinates the upward surface normal is (-dx, -dy, 1).
    # Compass azimuth increases clockwise from north.
    az = np.radians(azimuth)
    alt = np.radians(altitude)
    along_light = dzdx * np.sin(az) + dzdy * np.cos(az)
    hs = (np.sin(alt) - np.cos(alt) * along_light) / np.hypot(1.0, np.hypot(dzdx, dzdy))
    return np.clip(hs, 0.0, 1.0)


def multidirectional_weights(azimuth: float) -> list[tuple[float, float]]:
    """Four light directions centred on the key azimuth (Mark 1992 style weighting)."""
    offsets = [(-67.5, 0.16), (-22.5, 0.42), (22.5, 0.30), (67.5, 0.12)]
    return [((azimuth + off) % 360.0, w) for off, w in offsets]


def multidirectional_hillshade(
    dzdx: np.ndarray,
    dzdy: np.ndarray,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    mix: float = 0.65,
) -> np.ndarray:
    single = hillshade(dzdx, dzdy, azimuth, altitude)
    multi = np.zeros_like(single)
    for az, w in multidirectional_weights(azimuth):
        multi += w * hillshade(dzdx, dzdy, az, altitude)
    return mix * multi + (1.0 - mix) * single


def ambient_occlusion(h: np.ndarray, relief_px: float, radii: tuple[float, ...] = (2.0, 5.0, 12.0, 28.0)) -> np.ndarray:
    """Cheap multi-scale horizon occlusion: valleys darker than their blurred surroundings."""
    occ = np.zeros_like(h, dtype=np.float64)
    scale = max(relief_px, 1e-6)
    for r in radii:
        blurred = gaussian_blur(h, r)
        diff = (blurred - h) / scale
        occ += np.clip(diff * (40.0 / r) ** 0.35, 0.0, 1.5)
    occ /= len(radii)
    return np.clip(occ, 0.0, 1.0)


def slope_angle(dzdx: np.ndarray, dzdy: np.ndarray) -> np.ndarray:
    return np.arctan(np.hypot(dzdx, dzdy))


def color_ramp(values: np.ndarray, stops: list[tuple[float, str]]) -> np.ndarray:
    """Piecewise-linear interpolation through (position, hex) stops; positions ascending."""
    pos = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.array([hex_rgb(s[1]) for s in stops], dtype=np.float64)
    out = np.empty(values.shape + (3,), dtype=np.float64)
    for c in range(3):
        out[..., c] = np.interp(values, pos, cols[:, c])
    return out


def contour_lines(
    h: np.ndarray,
    interval: float,
    major_every: int = 5,
    minor_width: float = 0.75,
    major_width: float = 1.45,
    softness: float = 0.8,
    slope_fade: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Anti-aliased contour coverage masks (minor, major) using screen-space distance."""
    gy, gx = np.gradient(h)
    grad = np.hypot(gx, gy)
    # A level plateau at an exact contour height contains no crossing.
    sloping = grad > 1e-9
    grad = np.maximum(grad, 1e-9)

    def coverage(step: float, width: float) -> np.ndarray:
        f = h / step
        d = np.abs(f - np.round(f)) * step / grad  # distance to nearest contour in pixels
        return np.clip((width * 0.5 + softness * 0.5 - d) / softness, 0.0, 1.0) * sloping

    major = coverage(interval * major_every, major_width)
    minor = coverage(interval, minor_width) * (1.0 - major)
    if slope_fade is not None:
        minor = minor * slope_fade
        major = major * slope_fade
    return minor, major


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
