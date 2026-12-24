import numpy as np
import pytest
from PIL import Image

from reliefmap import (
    PRESET_NAMES,
    RenderOptions,
    generate_dem,
    get_preset,
    load_dem,
    render_image,
    render_still,
)
from reliefmap.export import MapScene
from reliefmap.noise import fbm, perlin, ridged_multifractal
from reliefmap.shading import (
    color_ramp,
    contour_lines,
    hillshade,
    horn_gradients,
    multidirectional_hillshade,
)
from reliefmap.terrain import fill_depressions, flow_accumulation_mfd, gaussian_blur

W, H = 160, 112


def test_six_presets():
    assert PRESET_NAMES == (
        "swiss-alps", "fuji-volcano", "grand-canyon", "fjord-archipelago", "caldera-lake", "mars-olympus",
    )


def test_unknown_preset():
    with pytest.raises(ValueError):
        get_preset("atlantis")


def test_preset_alias_underscore():
    assert get_preset("swiss_alps").name == "swiss-alps"


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_dem_shape_finite_deterministic(name):
    a = generate_dem(name, W, H, 3)
    b = generate_dem(name, W, H, 3)
    assert a.shape == (H, W)
    assert np.isfinite(a).all()
    assert np.array_equal(a, b)
    assert a.max() > a.min()


def test_seed_changes_terrain():
    assert not np.array_equal(generate_dem("swiss-alps", W, H, 1), generate_dem("swiss-alps", W, H, 2))


def test_water_presets_have_sea_and_land():
    for name in ("fjord-archipelago", "caldera-lake"):
        dem = generate_dem(name, W, H)
        assert (dem < 0).mean() > 0.2
        assert (dem > 0).mean() > 0.05


def test_dry_presets_above_sea_level():
    for name in ("swiss-alps", "fuji-volcano", "grand-canyon", "mars-olympus"):
        assert generate_dem(name, W, H).min() > 0


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_render_still_uint8(name):
    img = render_still(name, width=W, height=H)
    assert img.shape == (H, W, 3)
    assert img.dtype == np.uint8
    assert img.std() > 5


def test_render_image_without_furniture():
    img = render_image("grand-canyon", W, H, furniture=False)
    assert img.size == (W, H) and img.mode == "RGB"


def test_sun_azimuth_changes_shading():
    a = render_still("swiss-alps", width=W, height=H, sun_azimuth=315)
    b = render_still("swiss-alps", width=W, height=H, sun_azimuth=135)
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 2


def test_no_contours_changes_output():
    a = render_still("fuji-volcano", width=W, height=H)
    b = render_still("fuji-volcano", width=W, height=H, show_contours=False)
    assert not np.array_equal(a, b)


def test_invalid_interval_and_exaggeration():
    with pytest.raises(ValueError):
        render_still("swiss-alps", width=W, height=H, contour_interval=0)
    with pytest.raises(ValueError):
        render_still("swiss-alps", width=W, height=H, exaggeration=-1)


def test_custom_npy_dem(tmp_path):
    dem = generate_dem("mars-olympus", 64, 48)
    path = tmp_path / "dem.npy"
    np.save(path, dem)
    loaded = load_dem(path)
    assert loaded.shape == (48, 64)
    img = render_still("mars-olympus", width=W, height=H, dem=path)
    assert img.shape == (H, W, 3)


def test_ascii_grid_dem(tmp_path):
    path = tmp_path / "dem.asc"
    rows = ["ncols 5", "nrows 4", "xllcorner 0", "yllcorner 0", "cellsize 1", "NODATA_value -9999"]
    rows += [" ".join(str(i + j) for i in range(5)) for j in range(4)]
    rows[-1] = "-9999 3 4 5 6"
    path.write_text("\n".join(rows))
    dem = load_dem(path)
    assert dem.shape == (4, 5)
    assert np.isfinite(dem).all()


def test_geotiff_dem(tmp_path):
    path = tmp_path / "dem.tif"
    Image.fromarray(generate_dem("swiss-alps", 40, 30).astype(np.float32), mode="F").save(path)
    assert load_dem(path).shape == (30, 40)


def test_load_dem_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dem(tmp_path / "missing.npy")
    bad = tmp_path / "x.xyz"
    bad.write_text("1")
    with pytest.raises(ValueError):
        load_dem(bad)


def test_noise_ranges():
    y, x = np.mgrid[0:32, 0:32] / 8.0
    assert np.abs(perlin(x, y, 1)).max() <= 1.5
    assert np.isfinite(fbm(x, y, 2)).all()
    assert ridged_multifractal(x, y, 3).min() >= 0


def test_terrain_helpers():
    h = np.random.default_rng(0).random((20, 24))
    assert gaussian_blur(h, 1.5).shape == h.shape
    filled = fill_depressions(h)
    assert (filled >= h - 1e-9).all()
    acc = flow_accumulation_mfd(filled)
    assert acc.min() >= 1.0


def test_hillshade_flat_surface():
    flat = np.zeros((10, 10))
    dx, dy = horn_gradients(flat)
    hs = hillshade(dx, dy, 315, 45)
    assert np.allclose(hs, np.sin(np.radians(45)))
    md = multidirectional_hillshade(dx, dy)
    assert np.allclose(md, np.sin(np.radians(45)))


def test_color_ramp_endpoints():
    cols = color_ramp(np.array([-5.0, 0.0, 10.0, 20.0]), [(0, "#000000"), (10, "#ffffff")])
    assert np.allclose(cols[0], 0) and np.allclose(cols[1], 0)
    assert np.allclose(cols[2], 1) and np.allclose(cols[3], 1)


def test_contour_lines_on_ramp():
    ramp = np.tile(np.linspace(0, 100, 200), (20, 1))
    minor, major = contour_lines(ramp, 10.0, major_every=5)
    assert minor.shape == ramp.shape
    assert minor.max() > 0.8 and major.max() > 0.8
    assert ((minor > 0.5) & (major > 0.5)).sum() == 0


def test_sun_animation_loops():
    scene = MapScene("caldera-lake", width=96, height=68, options=RenderOptions(furniture=False))
    frames = list(scene.animation(4, "sun"))
    assert len(frames) == 4
    assert not np.array_equal(frames[0], frames[1])
    with pytest.raises(ValueError):
        list(scene.animation(2, "spin"))


def test_flyover_animation():
    scene = MapScene("fjord-archipelago", width=96, height=68)
    frames = list(scene.animation(3, "flyover"))
    assert len(frames) == 3 and frames[0].shape == (68, 96, 3)
