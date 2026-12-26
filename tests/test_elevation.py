"""Ground truth for compass lighting, input grids, matched render paths and safe exports."""

import json
import subprocess

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from reliefmap import (
    PRESET_NAMES,
    MapScene,
    RenderOptions,
    load_dem,
    render_image,
    render_map,
    render_still,
    render_to_file,
)
from reliefmap.cli import main
from reliefmap.shading import hillshade, horn_gradients


@pytest.mark.parametrize("azimuth", range(0, 360, 45))
def test_plane_faces_the_compass_light(azimuth):
    # The downhill direction of a 45-degree plane points toward the light.
    rows, cols = np.indices((9, 11))
    az = np.radians(azimuth)
    heights = rows * np.cos(az) - cols * np.sin(az)
    gradients = horn_gradients(heights)
    for angle, expected in [(0, 1), (90, 0.5), (180, 0)]:
        actual = hillshade(*gradients, azimuth + angle, 45)
        np.testing.assert_allclose(actual[1:-1, 1:-1], expected, atol=1e-13)


def test_physical_depths_are_not_missing_in_numpy(tmp_path):
    src = tmp_path / "ocean.npy"
    a = np.array([[-11000, -9999, -200], [0, np.nan, np.inf]])
    np.save(src, a)
    np.testing.assert_array_equal(load_dem(src), [[-11000, -9999, -200], [0, -5099.5, -5099.5]])


def test_masked_input_preserves_caller_and_snapshot():
    a = np.ma.array([[100, -1], [200, 300]], mask=[[0, 1], [0, 0]])
    scene = MapScene(width=32, height=32, options=RenderOptions(dem=a))
    np.testing.assert_array_equal(scene.grid.values, [[100, 200], [200, 300]])
    assert scene.grid.filled == 1
    assert a.mask[0, 1] and a.data[0, 1] == -1
    before = next(scene.animation(2, "flyover"))
    a[:] = 10
    np.testing.assert_array_equal(next(scene.animation(2, "flyover")), before)


def test_ascii_grid_north_first_and_explicit_marker(tmp_path):
    path = tmp_path / "bay.ASC"
    path.write_text(
        "\ufeff\n NCOLS 3\nNROWS 2\ncellsize 30\nNoData_value 500\n\n-11000 -9999\n1 4 5 500\n",
        encoding="utf-8",
    )
    np.testing.assert_array_equal(load_dem(path), [[-11000, -9999, 1], [4, 5, 1]])


def test_ascii_default_marker_and_exact_sample_count(tmp_path):
    path = tmp_path / "x.asc"
    path.write_text("ncols 2\nnrows 2\n-9999 -10000 100 200\n")
    np.testing.assert_array_equal(load_dem(path), [[100, -10000], [100, 200]])


@pytest.mark.parametrize(
    "body",
    [
        "ncols 2.1\nnrows 2\n1 2 3 4",
        "ncols 2\nnrows 2\n1 2 3 4 extra",
        "ncols 2\nnrows 2\n1 2 3",
        "ncols 2\nnrows 2\n1 2 3 4 5",
        "ncols 2\nnrows 2\nnrows 2\n1 2 3 4",
        "ncols 2\nnrows inf\n1 2 3 4",
        "ncols 2\nnrows 2\ncellsize 0\n1 2 3 4",
        "ncols 2\nnrows 2\n",
        "ncols 2\nnrows 2\n-9999 -9999 nan inf",
    ],
)
def test_reject_ambiguous_ascii(tmp_path, body):
    path = tmp_path / "x.asc"
    path.write_text(body)
    with pytest.raises(ValueError):
        load_dem(path)


@pytest.mark.parametrize(
    ("dtype", "tag"), [(np.uint16, "65535"), (np.float32, "-9999.1"), (np.int32, "-12345")]
)
def test_tiff_gdal_nodata(tmp_path, dtype, tag):
    src = tmp_path / "x.tiff"
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[42113] = tag
    Image.fromarray(np.array([[0, 10], [20, float(tag)]], dtype=dtype)).save(src, tiffinfo=tags)
    np.testing.assert_array_equal(load_dem(src), [[0, 10], [20, 10]])


def test_untagged_tiff_keeps_deep_ocean(tmp_path):
    src = tmp_path / "x.tif"
    Image.fromarray(np.array([[0, 10], [-11000, -9999]], dtype=np.float32)).save(src)
    np.testing.assert_array_equal(load_dem(src), [[0, 10], [-11000, -9999]])


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "P"])
def test_color_tiff_is_not_one_elevation_band(tmp_path, mode):
    src = tmp_path / "x.tif"
    Image.new(mode, (3, 3)).save(src)
    with pytest.raises(ValueError, match="single numeric"):
        load_dem(src)


@pytest.mark.parametrize("tag,value", [(274, 4), (42113, "bad")])
def test_reject_invalid_tiff_metadata(tmp_path, tag, value):
    src = tmp_path / "x.tif"
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[tag] = value
    Image.new("L", (3, 3)).save(src, tiffinfo=tags)
    with pytest.raises(ValueError):
        load_dem(src)


@pytest.mark.parametrize(
    "grid",
    [
        np.zeros((4, 5, 3)),
        np.zeros(4),
        np.zeros((1, 3)),
        np.zeros((3, 4), complex),
        np.full((3, 4), np.nan),
        np.full((3, 4), "text"),
        np.ma.masked_all((2, 3)),
    ],
)
def test_reject_invalid_grids_in_python_api(grid):
    with pytest.raises(ValueError):
        render_image(width=48, height=32, dem=grid)
    with pytest.raises(ValueError):
        render_still(width=48, height=32, dem=grid)


@pytest.mark.parametrize("preset", PRESET_NAMES)
def test_custom_dem_matches_cli_image_array_and_animation(preset, tmp_path):
    a = np.array([[0, 0, 0], [100, 200, np.nan], [100, 100, 100]])
    src = tmp_path / "dem.npy"
    np.save(src, a)
    scene = MapScene(preset, width=96, height=64, options=RenderOptions(dem=src))
    assert scene.display_preset.title == "Custom DEM"
    assert scene.display_preset.elevation_range == (0, 200)
    assert 0 <= scene.dem.min() < scene.dem.max() <= 200
    expected = scene.still()
    np.testing.assert_array_equal(next(scene.animation(3)), expected)
    np.testing.assert_array_equal(render_image(preset, 96, 64, dem=a), expected)
    np.testing.assert_array_equal(render_still(preset, width=96, height=64, dem=src), expected)
    raw = render_map(preset, 96, 64, dem=src)
    np.testing.assert_array_equal(
        np.rint(raw * 255).astype(np.uint8),
        render_still(preset, width=96, height=64, dem=a, furniture=False),
    )
    path = tmp_path / "map.png"
    info = render_to_file(path, preset, width=96, height=64, dem=src)
    assert info["dem"] == {"rows": 3, "columns": 3, "range_m": [0, 200], "filled_samples": 1}
    with Image.open(path) as im:
        np.testing.assert_array_equal(im, expected)


def test_flat_field_and_range_in_json(tmp_path, capsys):
    a = np.full((3, 2), -3.25)
    a[0, 0] = np.nan
    src = tmp_path / "dem.npy"
    np.save(src, a)
    assert (
        main(
            [
                "render",
                "--dem",
                str(src),
                "-o",
                str(tmp_path / "map.png"),
                "--resolution",
                "160x112",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["dem"] == {
        "rows": 3,
        "columns": 2,
        "range_m": [-3.25, -3.25],
        "filled_samples": 1,
    }


def test_dem_alias_cannot_be_overwritten(tmp_path):
    src = tmp_path / "dem.npy"
    np.save(src, np.arange(6).reshape(2, 3))
    before = src.read_bytes()
    output = tmp_path / "alias.png"
    output.hardlink_to(src)
    for path in (src, output):
        with pytest.raises(ValueError, match="overwrite"):
            render_to_file(path, fmt="png", width=48, height=32, dem=src)
    assert src.read_bytes() == before


def test_bad_input_does_not_damage_destination(tmp_path, capsys):
    src = tmp_path / "bad.tif"
    src.write_bytes(b"bad TIFF")
    path = tmp_path / "keep.png"
    path.write_bytes(b"prior")
    assert main(["render", "--dem", str(src), "-o", str(path)]) == 2
    assert "reliefmap: error" in capsys.readouterr().err
    assert path.read_bytes() == b"prior"


@pytest.mark.parametrize("kind", ["png", "mp4", "gif"])
def test_partial_export_stays_private(tmp_path, monkeypatch, kind):
    from reliefmap import export

    path = tmp_path / f"keep.{kind}"
    path.write_bytes(b"prior")

    def failing_encode(folder, out, fps):
        out.write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, "ffmpeg")

    def failing_save(image, out, **kw):
        out.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(export, "_require_ffmpeg", lambda: None)
    if kind == "png":
        monkeypatch.setattr(Image.Image, "save", failing_save)
    else:
        monkeypatch.setattr(export, f"_encode_{kind}", failing_encode)
    with pytest.raises((RuntimeError, OSError)):
        render_to_file(path, width=48, height=32, dem=np.ones((2, 2)), duration=1, fps=2)
    assert path.read_bytes() == b"prior"
    assert list(tmp_path.iterdir()) == [path]


def test_labels_distinguish_custom_and_synthetic_grids(monkeypatch):
    from PIL import ImageDraw

    seen = []
    original = ImageDraw.ImageDraw.text

    def track(self, xy, text, *args, **kwargs):
        seen.append(text)
        return original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", track)
    render_image(width=360, height=220, dem=np.full((4, 5), -3.25))
    assert "CUSTOM DEM" in seen and "SWISS ALPS" not in seen
    assert seen.count("-3.25 m") == 1
    seen.clear()
    scene = MapScene(width=360, height=220, options=RenderOptions(dem=np.ones((2, 2))))
    scene.frame(RenderOptions(sun_azimuth=180))
    assert "ELEVATION  ·  METRES" in seen and "PROCEDURAL TERRAIN" not in seen
    seen.clear()
    render_image(width=360, height=220)
    assert "PROCEDURAL TERRAIN" in seen
    seen.clear()
    render_image(width=80, height=64, dem=np.ones((2, 2)))
    assert not seen


@pytest.mark.parametrize("angle", [np.nan, np.inf])
def test_invalid_light_cannot_make_a_blank_map(angle):
    with pytest.raises(ValueError, match="finite"):
        render_still(width=96, height=80, dem=np.ones((2, 2)), sun_azimuth=angle)


@pytest.mark.parametrize("level", [-1000, 0, 200, 1000])
def test_flat_surfaces_are_not_solid_contour_lines(level):
    from reliefmap.shading import contour_lines

    minor, major = contour_lines(np.full((8, 8), level), 200)
    assert not minor.any()
    assert not major.any()


def test_flat_sea_level_has_no_shoreline_away_from_edge():
    from reliefmap.render import _shoreline

    grid = np.zeros((8, 8))
    grid[:, 0] = -1
    shore = _shoreline(grid, 0)
    assert shore[:, 1].min() > 0.95
    assert not shore[:, 2:].any()


def test_readme_grid():
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "docs" / "ridge.asc"
    scene = MapScene(width=160, height=120, options=RenderOptions(dem=source))
    assert scene.grid.values.shape == (6, 8)
    assert scene.grid.bounds == (400, 4100)
    assert scene.grid.filled == 1
    assert scene.grid.values[4, 6] == np.median(np.delete(scene.grid.values, 38))
