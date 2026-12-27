"""Reference checks for exact drainage order on small synthetic terrain."""

from heapq import heapify, heappop, heappush

import numpy as np
import pytest

from reliefmap.terrain import fill_depressions, flow_accumulation_mfd

DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def _reference_fill(grid, epsilon):
    """Slow row/column priority flood for checking the padded implementation."""
    height, width = grid.shape
    border = {
        (r, c)
        for r in range(height)
        for c in range(width)
        if r in (0, height - 1) or c in (0, width - 1)
    }
    heap = [(grid[r, c], r, c) for r, c in border]
    heapify(heap)
    visited = set(border)
    result = grid.astype(float)
    while heap:
        level, r, c = heappop(heap)
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and (nr, nc) not in visited:
                visited.add((nr, nc))
                result[nr, nc] = max(level + epsilon, result[nr, nc])
                heappush(heap, (result[nr, nc], nr, nc))
    return result


def _reference_flow(grid, power):
    """Distribute upstream area one sender at a time in stable order."""
    h, w = grid.shape
    pad = np.pad(grid, 1, constant_values=np.inf)
    weights = {}
    total = np.zeros_like(grid)
    for dr, dc in DIRECTIONS:
        neighbour = pad[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
        slope = (grid - neighbour) / np.hypot(dr, dc)
        weight = np.maximum(slope, 0.0) ** power
        weights[dr, dc] = weight
        total += weight
    area = np.ones_like(grid)
    for flat in np.argsort(-grid.ravel(), kind="stable"):
        r, c = divmod(int(flat), w)
        for (dr, dc), weights_at_cell in weights.items():
            if weights_at_cell[r, c] > 0:
                fraction = weights_at_cell[r, c] / max(total[r, c], 1e-30)
                area[r + dr, c + dc] += area[r, c] * fraction
    return area


@pytest.mark.parametrize("kind", ["random", "ties", "chain", "basin", "strided"])
def test_routing_preserves_each_float64_value(kind):
    values = np.random.default_rng(23).standard_normal((15, 21))
    if kind == "ties":
        values = np.rint(values)
    elif kind == "chain":
        values = np.arange(37.0).reshape(1, -1)
    elif kind == "basin":
        values = np.pad(np.zeros((9, 15)), 1, constant_values=2)
    elif kind == "strided":
        values = values.T[::-1, ::2]
    values.setflags(write=False)
    expected = _reference_fill(values, 1e-5)
    actual = fill_depressions(values, 1e-5)
    assert actual.tobytes() == expected.tobytes()
    for grid in (values, actual):
        assert flow_accumulation_mfd(grid, 1.3).tobytes() == _reference_flow(grid, 1.3).tobytes()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_numpy_epsilon_keeps_the_grids_precision(dtype):
    grid = np.pad(np.zeros((5, 5)), 1, constant_values=1)
    eps = dtype(0.001)
    assert fill_depressions(grid, eps).tobytes() == _reference_fill(grid, eps).tobytes()


def test_broadcast_perlin_matches_full_grid_gradients():
    from reliefmap.noise import perlin

    u = np.linspace(-1.13, 2.04, 17)
    v = np.linspace(-2.90, 4.0, 21)
    x, y = np.meshgrid(u, v)
    px = np.floor(x).astype(np.int64)
    py = np.floor(y).astype(np.int64)
    dx, dy = x - px, y - py
    perm = np.tile(np.random.default_rng(7).permutation(256), 2)

    def dot(i, j):
        index = perm[perm[(px & 255) + i] + (py & 255) + j]
        angle = (index & 7) * (np.pi / 4.0)
        return np.cos(angle) * (dx - i) + np.sin(angle) * (dy - j)

    def fade(t):
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    wx, wy = fade(dx), fade(dy)
    lower = dot(0, 0) * (1 - wx) + dot(1, 0) * wx
    upper = dot(0, 1) * (1 - wx) + dot(1, 1) * wx
    expected = lower * (1 - wy) + upper * wy
    actual = perlin(u[None, :], v[:, None], seed=7)
    assert expected.shape == actual.shape
    assert expected.tobytes() == actual.tobytes()
