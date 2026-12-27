"""Procedural DEM generation: eroded alpine relief, volcanoes, canyons, fjords and craters."""

from __future__ import annotations

import numpy as np

from reliefmap.noise import fbm, normalize01, perlin, ridged_multifractal, smoothstep


def grid(width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (u, v, aspect) where u spans the width in units of the image height."""
    aspect = width / height
    v = (np.arange(height) + 0.5) / height
    u = (np.arange(width) + 0.5) / height
    uu, vv = np.meshgrid(u, v)
    return uu, vv, aspect, uu / aspect


def box_blur(a: np.ndarray, radius: int) -> np.ndarray:
    if radius < 1:
        return a.copy()
    k = 2 * radius + 1
    pad = np.pad(a, ((radius, radius), (0, 0)), mode="edge")
    c = np.cumsum(pad, axis=0)
    c = np.vstack([np.zeros((1, a.shape[1])), c])
    out = (c[k:] - c[:-k]) / k
    pad = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
    c = np.cumsum(pad, axis=1)
    c = np.hstack([np.zeros((out.shape[0], 1)), c])
    return (c[:, k:] - c[:, :-k]) / k


def gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return a.copy()
    radius = max(1, int(round(sigma * 1.6)))
    passes = 3
    # Irwin-Hall approximation: three box blurs
    box_sigma = np.sqrt(max(sigma * sigma / passes, 0.01))
    r = max(1, int(round((np.sqrt(12 * box_sigma * box_sigma + 1) - 1) / 2)))
    out = a.astype(np.float64)
    for _ in range(passes):
        out = box_blur(out, r)
    _ = radius
    return out


_NB = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def _shift(a: np.ndarray, dy: int, dx: int, fill: float) -> np.ndarray:
    """Value of neighbour at offset (dy, dx) for each cell."""
    h, w = a.shape
    out = np.full_like(a, fill)
    ys_src = slice(max(dy, 0), h + min(dy, 0))
    ys_dst = slice(max(-dy, 0), h + min(-dy, 0))
    xs_src = slice(max(dx, 0), w + min(dx, 0))
    xs_dst = slice(max(-dx, 0), w + min(-dx, 0))
    out[ys_dst, xs_dst] = a[ys_src, xs_src]
    return out


def flow_accumulation(h: np.ndarray, rain: np.ndarray | None = None) -> np.ndarray:
    """D8 steepest-descent drainage area, processed from high to low elevation."""
    h = np.asarray(h, dtype=np.float64)
    n = h.size
    acc = np.ones(n) if rain is None else rain.astype(np.float64).ravel().copy()
    flat = h.ravel()
    order = np.argsort(-flat, kind="stable")
    recv = np.full(n, -1, dtype=np.int64)
    w = h.shape[1]
    rows, cols = np.divmod(np.arange(n), w)
    best = np.zeros(n)
    for dy, dx in _NB:
        rr = rows + dy
        cc = cols + dx
        valid = (rr >= 0) & (rr < h.shape[0]) & (cc >= 0) & (cc < w)
        idx = np.where(valid, rr * w + cc, 0)
        dist = np.hypot(dy, dx)
        drop = np.where(valid, (flat - flat[idx]) / dist, -np.inf)
        better = drop > best
        best = np.where(better, drop, best)
        recv = np.where(better, idx, recv)
    r_ord = recv[order]
    a_ord = acc  # we'll accumulate in index space
    for i in range(n):
        j = order[i]
        r = recv[j]
        if r >= 0:
            a_ord[r] += a_ord[j]
    _ = r_ord
    return a_ord.reshape(h.shape)


def thermal_erosion(h: np.ndarray, iterations: int = 12, talus: float = 0.9, rate: float = 0.35) -> np.ndarray:
    """Talus relaxation: material slides from cells steeper than the talus angle."""
    h = h.astype(np.float64).copy()
    for _ in range(iterations):
        total_excess = np.zeros_like(h)
        diffs = []
        for dy, dx in _NB:
            nb = _shift(h, dy, dx, np.inf)
            d = h - nb
            excess = np.where(d > talus * np.hypot(dy, dx), d - talus * np.hypot(dy, dx), 0.0)
            diffs.append(excess)
            total_excess += excess
        moved = rate * 0.5 * total_excess / len(_NB)
        h -= moved
        for (dy, dx), excess in zip(_NB, diffs, strict=True):
            share = np.where(total_excess > 0, excess / np.maximum(total_excess, 1e-12), 0.0) * moved
            # send share to neighbour: neighbour receives from us => shift opposite
            h += _shift(share, -dy, -dx, 0.0)
    return h


def hydraulic_carve(
    h: np.ndarray,
    strength: float = 0.02,
    iterations: int = 3,
    exponent: float = 0.45,
    smooth_sigma: float = 1.2,
    deposition: float = 0.0,
) -> np.ndarray:
    """Stream-power incision: lower channels in proportion to drainage area^m."""
    h = h.astype(np.float64).copy()
    rng = np.ptp(h) or 1.0
    for _ in range(iterations):
        acc = flow_accumulation(gaussian_blur(h, 0.8))
        a = np.log1p(acc)
        a = a / (a.max() or 1.0)
        gy, gx = np.gradient(h)
        slope = np.hypot(gx, gy) / rng * max(h.shape)
        incision = strength * rng * (a ** exponent) * np.clip(slope, 0.2, 3.0) ** 0.5
        h -= gaussian_blur(incision, smooth_sigma) * 0.5 + incision * 0.5
        if deposition > 0:
            low = a < 0.25
            h += deposition * strength * rng * low * 0.1
        h = thermal_erosion(h, iterations=2, talus=rng / max(h.shape) * 2.2, rate=0.3)
    return h


def alpine(width: int, height: int, seed: int = 1, scale: float = 2.6) -> np.ndarray:
    uu, vv, _, _ = grid(width, height)
    # domain warp for sweeping ranges
    wx = fbm(uu * 1.3 + 3.1, vv * 1.3, seed + 11, octaves=4) * 0.35
    wy = fbm(uu * 1.3, vv * 1.3 + 7.7, seed + 23, octaves=4) * 0.35
    x = uu * scale + wx
    y = vv * scale + wy
    ridges = ridged_multifractal(x, y, seed, octaves=9, sharpness=0.6)
    base = fbm(uu * 1.1, vv * 1.1, seed + 5, octaves=5)
    h = normalize01(ridges) * 0.85 + normalize01(base) * 0.25
    # broad valley corridors
    valley = fbm(uu * 0.7 + 20, vv * 0.7, seed + 41, octaves=3)
    h -= 0.18 * smoothstep(0.0, 0.12, -valley)
    return h


def add_craters(
    h: np.ndarray,
    count: int,
    seed: int,
    rmin: float = 0.01,
    rmax: float = 0.06,
    depth: float = 0.35,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hh, w = h.shape
    uu, vv, _, _ = grid(w, hh)
    out = h.copy()
    for _ in range(count):
        cx = rng.uniform(0, w / hh)
        cy = rng.uniform(0, 1)
        r = rmin * (rmax / rmin) ** rng.uniform(0, 1) ** 2.2
        d = np.hypot(uu - cx, vv - cy) / r
        bowl = -np.clip(1 - d * d, 0, None) ** 1.2
        rim = np.exp(-((d - 1.0) / 0.22) ** 2) * 0.55
        ejecta = np.exp(-np.clip(d - 1.0, 0, None) * 1.4) * 0.12 * (d > 1)
        rough = 1 + 0.15 * perlin(uu / r * 3 + cx * 10, vv / r * 3, seed + 3)
        out += (bowl + rim * rough + ejecta) * r * depth * 6
    return out


def fill_depressions(h: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Priority-flood depression filling (Barnes et al.) so every cell drains to the border."""
    from heapq import heapify, heappop, heappush

    h = np.asarray(h, dtype=np.float64)
    hh, w = h.shape
    if min(hh, w) < 3:
        return h.copy()

    # Retain the float64 grid's promotion rules for NumPy scalar epsilons
    # when reading Python floats from the memoryview.
    epsilon = np.asarray(epsilon, dtype=np.result_type(h.dtype, epsilon)).item()

    # A closed one-cell halo removes the eight bounds checks at each pop.
    # A flat, row-major index keeps precisely the (height, row, column) tie order.
    stride = w + 2
    padded = np.zeros((hh + 2, stride), dtype=np.float64)
    padded[1:-1, 1:-1] = h
    levels = memoryview(padded.ravel())
    visited = np.ones(padded.shape, dtype=np.uint8)
    visited[2:-2, 2:-2] = 0
    closed = memoryview(visited.ravel())
    offsets = tuple(dy * stride + dx for dy, dx in _NB)
    border = [(levels[i], i) for row in (1, hh)
              for i in range(row * stride + 1, row * stride + w + 1)]
    border.extend((levels[i], i) for row in range(2, hh)
                  for i in (row * stride + 1, row * stride + w))
    heapify(border)
    while border:
        height, pos = heappop(border)
        floor = height + epsilon
        for delta in offsets:
            i = pos + delta
            if not closed[i]:
                closed[i] = 1
                value = levels[i]
                if value <= floor:
                    levels[i] = value = floor
                heappush(border, (value, i))
    return padded[1:-1, 1:-1].copy()


def flow_accumulation_mfd(h: np.ndarray, p: float = 1.1) -> np.ndarray:
    """Multiple-flow-direction (Freeman / Quinn) drainage area on a depression-filled DEM."""
    h = np.asarray(h, dtype=np.float64)
    hh, w = h.shape
    n = h.size
    flat = h.ravel()
    rows, cols = np.divmod(np.arange(n), w)
    order = np.argsort(-flat, kind="stable")
    rank = np.empty(n, dtype=np.intp)
    rank[order] = np.arange(n)
    # first[j] gives the earliest downstream rank that can receive from j.
    first = np.full(n, n, dtype=np.intp)
    weights = np.empty((len(_NB), n), dtype=np.result_type(h.dtype, p))
    idxs = np.empty(weights.shape, dtype=np.intp)
    total = np.zeros(n)
    for k, (dy, dx) in enumerate(_NB):
        rr = rows + dy
        cc = cols + dx
        valid = (rr >= 0) & (rr < hh) & (cc >= 0) & (cc < w)
        idx = np.where(valid, rr * w + cc, 0)
        dist = np.hypot(dy, dx)
        drop = np.where(valid, (flat - flat[idx]) / dist, 0.0)
        wgt = np.clip(drop, 0.0, None) ** p
        weights[k] = wgt
        idxs[k] = idx
        total += wgt
        np.minimum(first, rank[idx], out=first, where=wgt > 0)
    weights /= np.maximum(total, 1e-30)
    # Stop each batch just before the first cell any remaining flow can
    # reach. All sources in that batch are independent. Unbuffered add.at
    # still sends contributions in stable elevation and neighbour order.
    limit = np.minimum.accumulate(first[order][::-1])[::-1]
    acc = np.ones(n)
    start = 0
    while start < n:
        # Limit the size of the temporary gathers on very broad, flat basins.
        stop = min(start + 4096, int(limit[start]))
        if stop <= start + 1:
            # Long chains can require a single sender at a time.
            j = order[start]
            amount = acc[j]
            for k in range(len(_NB)):
                if weights[k, j] > 0:
                    acc[idxs[k, j]] += amount * weights[k, j]
            start += 1
            continue
        source = order[start:stop]
        target = idxs[:, source].T
        share = weights[:, source].T
        sent = acc[source, None] * np.where(share > 0, share, 0.0)
        np.add.at(acc, target.ravel(), sent.ravel())
        start = stop
    return acc.reshape(hh, w)
