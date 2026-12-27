"""Deterministic vectorized gradient noise and fractal terrain bases (pure NumPy)."""

from __future__ import annotations

import numpy as np

_PERM_CACHE: dict[int, np.ndarray] = {}


def _perm(seed: int) -> np.ndarray:
    seed = int(seed) & 0xFFFFFFFF
    table = _PERM_CACHE.get(seed)
    if table is None:
        rng = np.random.default_rng(seed)
        p = rng.permutation(256).astype(np.int64)
        table = np.concatenate([p, p])
        if len(_PERM_CACHE) > 256:
            _PERM_CACHE.clear()
        _PERM_CACHE[seed] = table
    return table


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def perlin(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Classic 2D Perlin gradient noise, roughly in [-0.75, 0.75]."""
    p = _perm(seed)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    xf = x - xi
    yf = y - yi
    xi &= 255
    yi &= 255
    u = _fade(xf)
    v = _fade(yf)

    # The second permutation has just 512 entries. Their gradient
    # directions depend on the seed, independently of the output size.
    angles = (p & 7) * (np.pi / 4.0)
    cosines, sines = np.cos(angles), np.sin(angles)

    def grad(index: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        return cosines[index] * dx + sines[index] * dy

    aa = p[xi] + yi
    ab = aa + 1
    ba = p[xi + 1] + yi
    bb = ba + 1
    x1 = grad(aa, xf, yf) * (1 - u) + grad(ba, xf - 1, yf) * u
    x2 = grad(ab, xf, yf - 1) * (1 - u) + grad(bb, xf - 1, yf - 1) * u
    return x1 * (1 - v) + x2 * v


def fbm(
    x: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    octaves: int = 6,
    lacunarity: float = 2.03,
    gain: float = 0.5,
) -> np.ndarray:
    total = np.zeros(np.broadcast(x, y).shape, dtype=np.float64)
    amp = 1.0
    norm = 0.0
    freq = 1.0
    for o in range(octaves):
        total += amp * perlin(x * freq + 17.3 * o, y * freq - 9.1 * o, seed + 131 * o)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def ridged_multifractal(
    x: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    octaves: int = 8,
    lacunarity: float = 2.07,
    gain: float = 2.0,
    offset: float = 1.0,
    sharpness: float = 1.0,
) -> np.ndarray:
    """Musgrave ridged multifractal: sharp crests, weighted fine detail on ridges."""
    signal = offset - np.abs(perlin(x, y, seed))
    signal = np.clip(signal, 0.0, None) ** (1.0 + sharpness)
    result = signal.copy()
    weight = signal.copy()
    amp = 0.5
    freq = lacunarity
    for o in range(1, octaves):
        weight = np.clip(weight * gain, 0.0, 1.0)
        signal = offset - np.abs(perlin(x * freq + 5.7 * o, y * freq + 3.3 * o, seed + 97 * o))
        signal = np.clip(signal, 0.0, None) ** (1.0 + sharpness)
        signal *= weight
        result += signal * amp
        freq *= lacunarity
        amp *= 0.5
    return result


def normalize01(a: np.ndarray, lo_pct: float = 0.0, hi_pct: float = 100.0) -> np.ndarray:
    lo = np.percentile(a, lo_pct)
    hi = np.percentile(a, hi_pct)
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 if e1 != e0 else 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
