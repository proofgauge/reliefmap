"""Six curated topographic presets: DEM generators and cartographic styling."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from reliefmap.noise import fbm, normalize01, perlin, ridged_multifractal, smoothstep
from reliefmap.terrain import (
    fill_depressions,
    flow_accumulation_mfd,
    gaussian_blur,
    grid,
    thermal_erosion,
)


@dataclass(frozen=True)
class ReliefPreset:
    name: str
    title: str
    description: str
    generator: Callable[[int, int, int], np.ndarray]
    land_ramp: list[tuple[float, str]]
    sea_ramp: list[tuple[float, str]]
    elevation_range: tuple[float, float]
    sea_level: float = 0.0
    sun_azimuth: float = 315.0
    sun_altitude: float = 42.0
    contour_interval: float = 200.0
    major_every: int = 5
    exaggeration: float = 1.0
    relief_fraction: float = 0.10
    multidirectional: float = 0.6
    ao_strength: float = 0.55
    shade_strength: float = 0.62
    lit_tint: str = "#fff1c4"
    shadow_tint: str = "#6f6aa8"
    tint_strength: float = 0.55
    rock_color: str = "#8d8378"
    rock_slope: float = 34.0
    rock_strength: float = 0.55
    snow_line: float | None = None
    snow_color: str = "#f7f8fb"
    glacier_color: str = "#e6f1f8"
    contour_color: str = "#6b4a2b"
    contour_major_color: str = "#4e3318"
    contour_opacity: float = 0.55
    bathy_contour_color: str = "#2d5f86"
    water_color: str = "#3f86b5"
    flat_contour_fade: float = 0.0
    paper: str = "#f4efe4"
    unit: str = "m"
    seed: int = 7
    labels: dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- DEM generators
# Generators return elevation in metres on a (height, width) grid.


def _carve_drainage(
    h: np.ndarray,
    strength: float,
    iterations: int,
    exponent: float = 0.5,
    sigma: float = 1.6,
    fill: bool = True,
) -> np.ndarray:
    """Iterative stream-power incision driven by multiple-flow-direction drainage area."""
    h = h.astype(np.float64).copy()
    w = h.shape[1]
    for _ in range(iterations):
        routing = fill_depressions(h, 1e-5) if fill else h
        acc = flow_accumulation_mfd(routing, p=1.3)
        a = np.log1p(acc)
        a /= max(a.max(), 1e-9)
        gy, gx = np.gradient(h)
        slope = np.hypot(gx, gy) * w
        inc = strength * (a**exponent) * np.clip(slope, 0.04, 2.0) ** 0.45
        h -= gaussian_blur(inc, sigma)
    return h


def gen_swiss_alps(width: int, height: int, seed: int) -> np.ndarray:
    # Before the domain warp the input axes are separable. Let Perlin
    # broadcast them and compute each lattice coordinate only once.
    uu, vv, _, _ = grid(width, height)
    uu, vv = uu[:1, :], vv[:, :1]
    wx = fbm(uu * 1.1 + 3.0, vv * 1.1, seed + 11, octaves=4) * 0.45
    wy = fbm(uu * 1.1, vv * 1.1 + 7.0, seed + 23, octaves=4) * 0.45
    x = (uu + wx) * 2.2
    y = (vv + wy) * 2.2
    ridges = normalize01(ridged_multifractal(x, y, seed, octaves=6, gain=2.0, sharpness=0.8))
    massif = normalize01(fbm(uu * 0.9, vv * 0.9, seed + 5, octaves=3))
    h = ridges * 0.82 + massif * 0.18
    h = _carve_drainage(h, strength=0.020, iterations=3, sigma=1.2)
    detail = normalize01(ridged_multifractal(uu * 9.0, vv * 9.0, seed + 31, octaves=4, sharpness=0.5)) - 0.5
    h = h + 0.022 * detail * (0.25 + 0.75 * normalize01(h))
    h = thermal_erosion(h, iterations=3, talus=0.9 / width * 3.0, rate=0.25)
    h = normalize01(h)
    return 380.0 + h * 4020.0


PRESETS: dict[str, ReliefPreset] = {}
PRESET_NAMES: tuple[str, ...] = ()


def get_preset(name: str | ReliefPreset) -> ReliefPreset:
    if isinstance(name, ReliefPreset):
        return name
    key = str(name).strip().lower().replace("_", "-")
    if key not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {', '.join(PRESET_NAMES)}")
    return PRESETS[key]


def gen_fuji(width: int, height: int, seed: int) -> np.ndarray:
    uu, vv, asp, _ = grid(width, height)
    cx, cy = asp * 0.52, 0.47
    dx, dy = uu - cx, vv - cy
    th = np.arctan2(dy, dx)
    warp = 1.0 + 0.035 * np.sin(3 * th + 0.8) + 0.025 * np.sin(5 * th + 2.1)
    warp = warp + 0.03 * perlin(np.cos(th) * 2.0 + 3.0, np.sin(th) * 2.0, seed + 2)
    r = np.hypot(dx, dy) / warp
    R = 0.50
    t = r / R
    # concave stratovolcano profile: steep upper cone, long gentle skirt
    prof = np.exp(-2.05 * t**1.18)
    skirt = 0.10 * np.exp(-t * 1.4)
    h = prof + skirt
    h = (h - h.min()) / (h.max() - h.min())
    # radial ridges and gullies (osawa): irregular angular spectrum, gullies deepen downslope
    ax, ay = np.cos(th), np.sin(th)
    g1 = fbm(ax * 4.5 + 10.0, ay * 4.5 + r * 0.35, seed + 5, octaves=3)
    g2 = fbm(ax * 11.0, ay * 11.0 + r * 0.8, seed + 9, octaves=3)
    g3 = ridged_multifractal(ax * 22.0, ay * 22.0 + r * 1.4, seed + 12, octaves=2, sharpness=0.5)
    shape = np.tanh(2.2 * g1) * 0.62 + g2 * 0.28 + (normalize01(g3) - 0.5) * 0.20
    band = smoothstep(0.08, 0.26, t) * (1.0 - smoothstep(1.05, 1.55, t))
    amp = 0.042 * band * (0.45 + 0.55 * smoothstep(0.15, 0.8, t))
    h = h + amp * shape
    # summit crater: raised rim with a shallow bowl
    rc = r / 0.036
    h = h + 0.012 * np.exp(-((rc - 1.0) / 0.35) ** 2) - 0.030 * np.clip(1.0 - rc * rc, 0, None)
    # parasitic cone (Hoei-zan) on the south-east flank with its own crater
    px_, py_ = cx + 0.17, cy + 0.15
    dp = np.hypot(uu - px_, vv - py_)
    h = h + 0.055 * np.exp(-((dp / 0.045) ** 2)) - 0.030 * np.exp(-((dp / 0.020) ** 2))
    # rolling foothills and lava plateaus around the base
    foot = fbm(uu * 3.2, vv * 3.2, seed + 14, octaves=5)
    hills = normalize01(ridged_multifractal(uu * 4.5 + 2.0, vv * 4.5, seed + 17, octaves=4, sharpness=0.5))
    base_zone = smoothstep(0.75, 1.25, t)
    h = h + base_zone * (0.030 * foot + 0.035 * (hills - 0.5))
    # neighbouring lower mountains at the map edges
    edge = smoothstep(0.55, 0.95, np.hypot((uu - cx) / asp * 1.2, vv - cy))
    h = h + 0.05 * edge * (normalize01(ridged_multifractal(uu * 2.6, vv * 2.6, seed + 21, octaves=5)) - 0.4)
    h = _carve_drainage(h, strength=0.004, iterations=2, exponent=0.5, sigma=0.9, fill=False)
    h = normalize01(h)
    return 20.0 + h * 3756.0


def _canyon_main(x: np.ndarray) -> np.ndarray:
    return 0.52 + 0.17 * np.sin(2 * np.pi * (x * 1.15) + 0.4) + 0.06 * np.sin(2 * np.pi * (x * 2.6) + 2.0)


def gen_grand_canyon(width: int, height: int, seed: int) -> np.ndarray:
    from reliefmap.geometry import polyline_distance, walk

    uu, vv, asp, _ = grid(width, height)
    rng = np.random.default_rng(seed)
    xs = np.linspace(-0.05, asp + 0.05, 300)
    main = np.stack([xs, _canyon_main(xs)], axis=1)
    infl = np.zeros_like(uu)

    def add_channel(pts: np.ndarray, w_mouth: float, w_head: float, depth: float, scallop: float) -> None:
        nonlocal infl
        d, s = polyline_distance(uu, vv, pts, want_param=True)
        wdt = w_mouth * (1.0 - s) + w_head * s
        if scallop > 0:
            wdt = wdt * (1.0 + scallop * fbm(uu * 9.0, vv * 9.0, seed + int(pts[0, 0] * 100), octaves=3))
        base = 1.0 - smoothstep(0.06, 1.0, d / np.maximum(wdt, 1e-4))
        dep = depth * (1.0 - 0.45 * smoothstep(0.55, 1.05, s))
        infl = np.maximum(infl, base * dep)

    add_channel(main, 0.17, 0.15, 1.0, 0.22)

    def branch(x0: float, side: int, length: float, w: float, depth: float, k: int) -> None:
        y0 = float(_canyon_main(np.array(x0)))
        drift = rng.uniform(-0.5, 0.5)
        pts = walk((x0, y0), side * np.pi / 2 + drift * 0.5, length, 20, 0.45, k * 1.7,
                   stop=lambda x, y: y < -0.03 or y > 1.03)
        add_channel(pts, w, w * 0.22, depth, 0.3)
        for m in range(2):
            j = int(rng.integers(len(pts) // 3, max(len(pts) // 3 + 1, len(pts) - 3)))
            sx, sy = pts[j]
            dd = float(rng.choice([-1.0, 1.0]))
            sub = walk((sx, sy), side * np.pi / 2 + dd * 0.8, length * rng.uniform(0.3, 0.5), 10,
                       0.3, m + k)
            add_channel(sub, w * 0.55, w * 0.15, depth * 0.85, 0.3)

    for side in (-1, 1):
        n = 5
        for k in range(n):
            x0 = (k + rng.uniform(0.3, 0.7)) / n * asp
            branch(x0, side, rng.uniform(0.25, 0.45), rng.uniform(0.055, 0.085), rng.uniform(0.85, 1.0),
                   k + (0 if side < 0 else 10))

    q = infl * 6.0
    terr = (np.floor(q) + smoothstep(0.25, 0.75, q - np.floor(q))) / 6.0
    prof = 0.4 * infl + 0.6 * terr
    plateau = 0.02 * fbm(uu * 1.5, vv * 1.5, seed + 1, octaves=5)
    plateau += 0.006 * fbm(uu * 7.0, vv * 7.0, seed + 6, octaves=3)
    # isolated mesas and buttes on the plateau
    mesa = normalize01(fbm(uu * 2.2 + 9, vv * 2.2, seed + 12, octaves=3))
    plateau += 0.035 * smoothstep(0.62, 0.70, mesa) * (1.0 - smoothstep(0.2, 0.5, infl))
    h = 1.0 + plateau - 0.62 * prof
    h = normalize01(h, 0.0, 100.0)
    return 700.0 + h * 1900.0


def gen_fjord(width: int, height: int, seed: int) -> np.ndarray:
    from reliefmap.geometry import polyline_distance, walk

    uu, vv, asp, _ = grid(width, height)
    rng = np.random.default_rng(seed + 3)
    # mountainous mainland in the east; skerries and open sea to the west
    coast_x = 0.56 * asp + 0.06 * np.sin(vv * 5.0 + 0.7) + 0.03 * np.sin(vv * 12.0 + 2.0)
    coast_x = coast_x + 0.05 * fbm(np.full_like(vv, 2.0), vv * 3.5, seed + 1, octaves=3)
    inland = uu - coast_x

    massif = normalize01(ridged_multifractal(uu * 3.2 + 1.0, vv * 3.2, seed + 5, octaves=6, sharpness=0.8))
    ridge2 = normalize01(ridged_multifractal(uu * 6.5 + 4, vv * 6.5, seed + 8, octaves=5, sharpness=0.6))
    land = 0.30 + 0.62 * smoothstep(-0.04, 0.42, inland)
    land = land * (0.42 + 0.70 * massif) + 0.10 * (ridge2 - 0.5)
    # drowned shelf: shallow near the coast, deepening offshore, with banks
    shelf = -0.06 - 0.50 * smoothstep(0.0, 0.75, -inland)
    shelf = shelf + 0.07 * fbm(uu * 2.8, vv * 2.8, seed + 9, octaves=4)
    h = np.where(inland >= 0, land, shelf)

    trough = np.zeros_like(h)
    n_fjords = 3
    for k in range(n_fjords):
        y0 = 0.12 + 0.76 * (k + rng.uniform(0.3, 0.7)) / n_fjords
        head = rng.uniform(-0.16, 0.16)
        pts = walk((asp + 0.06, y0), np.pi + head, asp * 0.62, 34, rng.uniform(0.45, 0.7), k * 2.3 + seed)
        d, s = polyline_distance(uu, vv, pts, want_param=True)
        wdt = 0.026 + 0.020 * s + 0.006 * fbm(uu * 6, vv * 6, seed + k, octaves=3)
        tt = np.clip(d / wdt, 0.0, 1.0)
        prof = (1.0 - tt * tt) ** 1.4
        # fade the trough out where it opens into the sea
        offshore_fade = 1.0 - smoothstep(-0.06, 0.10, -inland)
        prof = prof * offshore_fade * (0.9 + 0.1 * s)
        trough = np.maximum(trough, prof)
        for m in range(3):
            j = int(rng.integers(3, 16))
            sx, sy = pts[min(j, len(pts) - 1)]
            dd = float(rng.choice([-1.0, 1.0]))
            sub = walk((sx, sy), np.pi + dd * rng.uniform(0.75, 1.3), rng.uniform(0.14, 0.28), 14, 0.35, m + k * 3,
                       stop=lambda x, y: y < -0.02 or y > 1.02)
            ds, ss = polyline_distance(uu, vv, sub, want_param=True)
            ws = 0.014 + 0.012 * ss
            ts = np.clip(ds / ws, 0.0, 1.0)
            ps = (1.0 - ts * ts) ** 1.4 * (0.6 + 0.35 * ss) * offshore_fade
            trough = np.maximum(trough, ps)

    floor = -0.40 - 0.28 * trough
    h = np.where(trough > 0.001, h * (1.0 - trough) + np.minimum(h, floor) * trough, h)

    # skerry archipelago: clusters of small rocky islands on the shelf
    isl = fbm(uu * 4.2 + 3, vv * 4.2, seed + 17, octaves=5)
    cluster = fbm(uu * 1.6, vv * 1.6, seed + 23, octaves=3)
    offshore = smoothstep(0.06, 0.20, -inland) * (1.0 - 0.5 * smoothstep(0.6, 0.95, -inland))
    island = smoothstep(0.10, 0.15, isl + 0.08 * cluster) * offshore * (1.0 - smoothstep(0.05, 0.3, trough))
    isle_h = 0.04 + 0.20 * normalize01(ridged_multifractal(uu * 9.0, vv * 9.0, seed + 19, octaves=3))
    h = np.where(island > 0.01, h * (1 - island) + np.maximum(h, isle_h) * island, h)

    land_mask = h > 0
    detail = normalize01(ridged_multifractal(uu * 11.0, vv * 11.0, seed + 31, octaves=4, sharpness=0.4)) - 0.5
    h = h + 0.03 * detail * np.clip(h * 1.5, 0, 1)
    carved = _carve_drainage(np.where(land_mask, h, 0.5), 0.005, 3, sigma=1.0, fill=False)
    h = np.where(land_mask, carved, h)
    return h * 1800.0


def gen_caldera(width: int, height: int, seed: int) -> np.ndarray:
    uu, vv, asp, _ = grid(width, height)
    cx, cy = asp * 0.5, 0.5
    dx, dy = uu - cx, vv - cy
    th = np.arctan2(dy, dx)
    wob = 1.0 + 0.06 * np.sin(3 * th + 0.5) + 0.04 * np.sin(5 * th + 2.0) + 0.03 * perlin(np.cos(th) * 2 + 4, np.sin(th) * 2, seed)
    r = np.hypot(dx, dy) / wob
    ring = 0.25
    # ring ridge profile
    ridge = np.exp(-((r - ring) / 0.075) ** 2)
    outer = np.exp(-((r - ring) / 0.16) ** 2)
    h = 0.9 * ridge + 0.25 * outer
    # inner crater lake basin
    inner = smoothstep(ring - 0.02, ring - 0.12, r)
    h = h - 0.75 * inner
    # sea outside island
    shore = ring + 0.17
    sea = smoothstep(shore - 0.02, shore + 0.25, r)
    h = h - 1.1 * sea
    # small central cone (resurgent dome / island in lake)
    cone_c = np.hypot(dx + 0.04, dy - 0.03)
    h = h + 1.05 * np.exp(-((cone_c / 0.052) ** 2)) * (r < ring)
    h = h - 0.10 * np.exp(-((cone_c / 0.016) ** 2)) * (r < ring)
    # radial barrancos on the outer flanks and gullies on the inner caldera wall
    ax, ay = np.cos(th), np.sin(th)
    bar = normalize01(ridged_multifractal(ax * 8.0 + 5.0, ay * 8.0 + r * 2.0, seed + 6, octaves=4, sharpness=0.7))
    outer_zone = smoothstep(ring + 0.03, ring + 0.07, r) * (1.0 - smoothstep(shore - 0.06, shore + 0.02, r))
    inner_zone = smoothstep(ring - 0.13, ring - 0.09, r) * (1.0 - smoothstep(ring - 0.045, ring - 0.02, r))
    h = h + 0.13 * (bar - 0.5) * outer_zone + 0.07 * (bar - 0.5) * inner_zone
    rimvar = fbm(ax * 3.0, ay * 3.0, seed + 9, octaves=3)
    h = h + 0.06 * rimvar * np.exp(-((r - ring) / 0.06) ** 2)
    h = h + 0.015 * fbm(uu * 5, vv * 5, seed + 2, octaves=5)
    h = _carve_drainage(h, 0.006, 3, exponent=0.5, sigma=1.0, fill=False)
    return h * 1600.0


def gen_mars(width: int, height: int, seed: int) -> np.ndarray:
    uu, vv, asp, _ = grid(width, height)
    cx, cy = asp * 0.47, 0.50
    dx, dy = uu - cx, vv - cy
    r = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    R = 0.44
    t = r / R
    # broad shield with a nearly flat summit and a steep basal scarp (Olympus Mons)
    shield = 1.0 / (1.0 + np.exp((t - 0.78) * 11.0))
    shield = shield * (1.0 - 0.10 * smoothstep(0.0, 0.42, t))
    flank = 0.05 * np.exp(-((t - 1.05) / 0.35) ** 2)
    h = shield + flank * 0.0
    # summit caldera complex: nested overlapping collapse craters with flat floors
    cal = np.zeros_like(r)
    for ox, oy, rr, dep in [(0.0, 0.0, 0.075, 1.0), (0.045, 0.025, 0.052, 0.8), (-0.038, 0.03, 0.046, 0.7),
                           (0.012, -0.045, 0.042, 0.6), (-0.045, -0.025, 0.036, 0.5), (0.06, -0.02, 0.03, 0.45)]:
        dd = np.hypot(dx - ox, dy - oy) / rr
        bowl = dep * (1.0 - smoothstep(0.82, 1.0, dd))
        cal = np.maximum(cal, bowl)
    h = h - 0.085 * cal
    # circumferential graben and terraces on the upper flanks
    ring = np.sin(t * 46.0 + 2.0 * fbm(np.cos(th) * 3, np.sin(th) * 3, seed + 2, octaves=2))
    h = h + 0.004 * ring * smoothstep(0.35, 0.5, t) * (1 - smoothstep(0.7, 0.82, t))
    # radial lava flows and leveed channels down the flanks
    ax, ay = np.cos(th), np.sin(th)
    flows = ridged_multifractal(ax * 9.0 + 3.0, ay * 9.0 + r * 1.2, seed + 8, octaves=4, sharpness=0.6)
    flows = normalize01(flows) - 0.5
    h = h + 0.012 * flows * smoothstep(0.25, 0.45, t) * (1 - smoothstep(0.85, 1.05, t))
    # aureole: lobed landslide deposits beyond the basal scarp
    lobe = fbm(ax * 5.0 + r * 3.0, ay * 5.0, seed + 4, octaves=4)
    aureole_zone = smoothstep(0.95, 1.15, t) * (1 - smoothstep(1.6, 2.3, t))
    h = h + aureole_zone * (0.035 * lobe + 0.02)
    # cratered plain
    plain = 0.012 * fbm(uu * 3.0, vv * 3.0, seed + 6, octaves=5)
    h = h + plain
    rng = np.random.default_rng(seed + 12)
    for _ in range(170):
        px_, py_ = rng.uniform(0, asp), rng.uniform(0, 1)
        rr = 0.007 * (7.0 ** rng.uniform(0, 1) ** 2.4)
        dc = np.hypot(uu - px_, vv - py_)
        on_summit = np.hypot(px_ - cx, py_ - cy) < R * 0.86
        if on_summit and rr > 0.02:
            continue
        d = dc / rr
        bowl = -np.clip(1 - d * d, 0, None) ** 1.2
        rim = np.exp(-((d - 1.0) / 0.22) ** 2) * 0.5
        ejecta = np.exp(-np.clip(d - 1.0, 0, None) * 1.6) * 0.10 * (d > 1)
        depth = 0.9 if not on_summit else 0.35
        h = h + (bowl + rim + ejecta) * rr * 2.2 * depth
    h = h - h.min()
    return 1200.0 + h / max(h.max(), 1e-9) * 20000.0


def _register() -> None:
    global PRESET_NAMES
    presets = [
        ReliefPreset(
            name="swiss-alps",
            title="Swiss Alps",
            description="Imhof-style alpine relief: snow caps, emerald valleys, warm lit slopes and cool violet shadows",
            generator=gen_swiss_alps,
            land_ramp=[(380, "#6d9a5c"), (900, "#a2bd74"), (1500, "#d4d58c"), (2100, "#e8d08a"),
                       (2700, "#dcb77c"), (3200, "#c9ab8e"), (3600, "#cfc8c0"), (4050, "#eeece8"),
                       (4400, "#fbfbfa")],
            sea_ramp=[(-1000, "#2f6f9c"), (0, "#7fb4d4")],
            elevation_range=(380.0, 4400.0),
            contour_interval=200.0,
            relief_fraction=0.10,
            snow_line=3450.0,
            rock_slope=33.0,
            seed=7,
        ),
        ReliefPreset(
            name="fuji-volcano",
            title="Fuji Volcano",
            description="Symmetrical stratovolcano cone with radial gullies (osawa), summit crater and wooded foothills",
            generator=gen_fuji,
            land_ramp=[(20, "#5f8f55"), (500, "#86a965"), (1100, "#b9be79"), (1700, "#cdb27c"),
                       (2300, "#b08a6c"), (2900, "#9d7d6b"), (3300, "#c9bfb8"), (3600, "#f1f0ee"),
                       (3800, "#ffffff")],
            sea_ramp=[(-1000, "#2f6f9c"), (0, "#7fb4d4")],
            elevation_range=(20.0, 3776.0),
            contour_interval=200.0,
            relief_fraction=0.14,
            snow_line=3200.0,
            rock_slope=30.0,
            seed=3,
        ),
        ReliefPreset(
            name="grand-canyon",
            title="Grand Canyon",
            description="Terraced red-rock plateau incised by a meandering gorge and branching side canyons",
            generator=gen_grand_canyon,
            land_ramp=[(700, "#8e4a33"), (1000, "#b0603d"), (1300, "#c8814f"), (1600, "#d9a066"),
                       (1900, "#c98d5c"), (2150, "#dcae7a"), (2350, "#e3c394"), (2600, "#ead3ad")],
            sea_ramp=[(-1000, "#2f6f9c"), (0, "#7fb4d4")],
            elevation_range=(700.0, 2600.0),
            contour_interval=100.0,
            relief_fraction=0.09,
            rock_color="#8a4b36",
            rock_slope=38.0,
            contour_color="#6a3320",
            contour_major_color="#4a2012",
            lit_tint="#ffe7b8",
            shadow_tint="#6b5580",
            seed=3,
        ),
        ReliefPreset(
            name="fjord-archipelago",
            title="Fjord Archipelago",
            description="Glacial coastal fjords cutting a mountain coast, skerry archipelago and deep bathymetric contours",
            generator=gen_fjord,
            land_ramp=[(1, "#8fae6e"), (250, "#b3c483"), (600, "#d5cf93"), (950, "#cdb48a"),
                       (1300, "#c2b0a0"), (1600, "#dedbd6"), (1800, "#f6f6f5")],
            sea_ramp=[(-1800, "#15395c"), (-1100, "#1f4f78"), (-600, "#2f6a94"), (-250, "#4c88ad"),
                      (-60, "#74a9c5"), (0, "#9cc6da")],
            elevation_range=(-1800.0, 1800.0),
            sea_level=0.0,
            contour_interval=100.0,
            relief_fraction=0.07,
            snow_line=1450.0,
            rock_slope=36.0,
            seed=5,
        ),
        ReliefPreset(
            name="caldera-lake",
            title="Caldera Lake",
            description="Volcanic ring island surrounding a deep turquoise crater lake with a central resurgent cone",
            generator=gen_caldera,
            land_ramp=[(1, "#7fa064"), (200, "#a6bb75"), (450, "#cdcb8a"), (700, "#d3b784"),
                       (950, "#c3a48c"), (1200, "#d6cfc8"), (1500, "#f4f3f1")],
            sea_ramp=[(-1600, "#0f4c6e"), (-900, "#16688a"), (-450, "#2287a3"), (-150, "#45a8bb"),
                      (0, "#79c6cf")],
            elevation_range=(-1600.0, 1600.0),
            sea_level=0.0,
            contour_interval=100.0,
            relief_fraction=0.08,
            snow_line=1250.0,
            rock_slope=34.0,
            seed=9,
        ),
        ReliefPreset(
            name="mars-olympus",
            title="Mars Olympus",
            description="Rust-ochre Martian shield volcano with nested summit calderas, basal scarp and cratered plain",
            generator=gen_mars,
            land_ramp=[(1200, "#6e3b2a"), (4500, "#8c4c31"), (8500, "#ab6440"), (12500, "#c4804f"),
                       (16500, "#d59a66"), (20000, "#e3b583"), (22400, "#efd0a6")],
            sea_ramp=[(-1000, "#2f6f9c"), (0, "#7fb4d4")],
            elevation_range=(1200.0, 22400.0),
            contour_interval=1000.0,
            relief_fraction=0.15,
            rock_slope=30.0,
            rock_color="#6a3a2c",
            rock_strength=0.35,
            lit_tint="#ffe0b0",
            shadow_tint="#5a3f66",
            contour_color="#5e2f1e",
            contour_major_color="#3e1c10",
            paper="#efe6d6",
            seed=4,
        ),
    ]
    PRESETS.clear()
    for p in presets:
        PRESETS[p.name] = p
    PRESET_NAMES = tuple(PRESETS)


_register()
