"""Polyline distance fields and channel skeleton helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def polyline_distance(
    px: np.ndarray, py: np.ndarray, pts: np.ndarray, want_param: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean distance from each point to a polyline (optionally arc-length parameter)."""
    pts = np.asarray(pts, dtype=np.float64)
    best = np.full(px.shape, np.inf)
    best_s = np.zeros(px.shape)
    seg_len = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy + 1e-12
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
        d = np.hypot(px - (ax + t * vx), py - (ay + t * vy))
        closer = d < best
        best = np.where(closer, d, best)
        if want_param:
            best_s = np.where(closer, cum[i] + t * seg_len[i], best_s)
    if want_param:
        total = cum[-1] if cum[-1] > 0 else 1.0
        return best, best_s / total
    return best


def polyline_length(pts: np.ndarray) -> float:
    return float(np.sum(np.hypot(*np.diff(np.asarray(pts), axis=0).T)))


def walk(
    start: tuple[float, float],
    heading: float,
    length: float,
    steps: int,
    wobble: float,
    phase: float,
    stop: Callable[[float, float], bool] | None = None,
) -> np.ndarray:
    """Walk a smoothly meandering path from ``start``."""
    x, y = start
    pts = [(x, y)]
    for s in range(steps):
        a = heading + wobble * np.sin(s * 0.45 + phase) + 0.5 * wobble * np.sin(s * 1.1 + 2.0 * phase)
        x += np.cos(a) * length / steps
        y += np.sin(a) * length / steps
        pts.append((x, y))
        if stop is not None and stop(x, y):
            break
    return np.asarray(pts)
