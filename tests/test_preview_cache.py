"""Check that the Studio reuses only terrain, never an earlier lighting result."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from reliefmap import export, studio
from reliefmap.export import MapScene
from reliefmap.presets import PRESETS


@pytest.fixture
def surfaces(monkeypatch):
    calls = []

    def generate(preset, width, height, options):
        calls.append((preset.name, options.seed, width, height))
        y, x = np.mgrid[0:height, 0:width]
        return 800 + x * 4.0 + 100 * np.sin(y * 0.15), preset, None

    monkeypatch.setattr(export, "prepare_terrain", generate)
    monkeypatch.setattr(studio, "PREVIEW_W", 180)
    monkeypatch.setattr(studio, "PREVIEW_H", 126)
    studio._cached_scene.cache_clear()
    yield calls
    studio._cached_scene.cache_clear()


def test_one_surface_per_terrain_and_resolution(surfaces):
    base = {"preset": "swiss-alps", "azimuth": "200", "furniture": "0"}
    default = str(PRESETS["swiss-alps"].seed)
    a = studio.render_preview_png(base)
    b = studio.render_preview_png(dict(base, azimuth="100", seed=default))
    assert a != b
    assert studio.render_preview_png(base) == a
    assert len(surfaces) == 1
    studio.render_preview_png(dict(base, seed="82"))
    studio.render_preview_png(dict(base, preset="caldera-lake"))
    studio.render_preview_png(dict(base, small="1"))
    assert len(surfaces) == 4
    assert surfaces[-1][-2:] == (450, 315)


def test_each_preview_matches_direct_render(surfaces):
    for query in (
        {"seed": "9", "azimuth": "200"},
        {"seed": "9", "altitude": "37", "exaggeration": "2", "contours": "0"},
        {"seed": "9", "azimuth": "42", "contour": "75", "furniture": "0"},
    ):
        preset, opt, _ = studio.parse_request(query)
        expected = MapScene(preset, width=180, height=126, options=opt).still()
        with Image.open(io.BytesIO(studio.render_preview_png(query))) as im:
            np.testing.assert_array_equal(np.asarray(im), expected)
    assert len(surfaces) == 4


def test_read_only_and_lru_eviction(surfaces):
    def get(seed):
        return studio._cached_scene("swiss-alps", seed, 32, 32)

    first = get(1)
    assert not first.dem.flags.writeable
    second = get(2)
    for seed in range(3, 13):
        get(seed)
    assert get(1) is first
    get(13)
    assert get(1) is first
    assert get(2) is not second
    assert studio._cached_scene.cache_info().currsize == 12


@pytest.mark.parametrize(
    "field", ["azimuth", "altitude", "exaggeration", "contour", "duration", "fps", "seed"]
)
@pytest.mark.parametrize("bad", ["inf", "-inf", "NaN"])
def test_non_finite_values_are_rejected_at_parse_time(field, bad):
    with pytest.raises(ValueError, match=field):
        studio.parse_request({field: [bad]})


def test_integer_seeds_keep_all_digits():
    seed = 2**53 + 1
    assert studio.parse_request({"seed": [str(seed)]})[1].seed == seed
    assert studio.parse_request({"seed": "42.0"})[1].seed == 42
    assert studio.parse_request({"seed": ""})[1].seed is None
    with pytest.raises(ValueError, match="seed"):
        studio.parse_request({"seed": "8.25"})
