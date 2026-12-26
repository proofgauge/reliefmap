"""A missing sample and a legitimate median height must remain distinguishable."""

import json

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from reliefmap import MapScene, RenderOptions, render_still, render_to_file
from reliefmap.cli import main
from reliefmap.elevation import read_grid
from reliefmap.render import masked_terrain


@pytest.mark.parametrize("kind", ["npy", "asc", "tif"])
def test_cli_preserves_missing_footprint_across_formats(tmp_path, capsys, kind):
    src = tmp_path / f"grid.{kind}"
    out = tmp_path / "test.png"
    heights = np.array([[0, 10, -500], [-9999, 10, 40]], dtype=np.float32)
    if kind == "npy":
        heights[0, 2] = np.nan
        np.save(src, heights)
    elif kind == "asc":
        src.write_text("ncols 3\nnrows 2\nNODATA_value -500\n0 10 -500\n-9999 10 40\n")
    else:
        tags = TiffImagePlugin.ImageFileDirectory_v2()
        tags[42113] = "-500"
        Image.fromarray(heights).save(src, tiffinfo=tags)
    assert main(["render", "--dem", str(src), "--transparent-nodata", "--resolution", "48x32",
                 "--no-furniture", "-o", str(out), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["transparent_pixels"] == 256
    assert report["dem"]["range_m"] == [-9999, 40]
    with Image.open(out) as image:
        assert image.mode == "RGBA"
        rgba = np.asarray(image)
    expected = np.full((32, 48), 255)
    expected[:16, 32:] = 0
    np.testing.assert_array_equal(rgba[..., 3], expected)
    assert not rgba[:16, 32:].any()
    rendered = render_still(dem=src, width=48, height=32, transparent_nodata=True, furniture=False)
    np.testing.assert_array_equal(rgba, rendered)


def test_invalid_samples_cannot_shift_an_adjacent_valid_height():
    dem = read_grid(np.array([[0.0, np.nan, 1000.0], [0.0, np.nan, 1000.0]]))
    assert dem.values[0, 1] == 500
    heights, visible = masked_terrain(dem, 60, 40)
    np.testing.assert_allclose(heights[:, :20], 0)
    np.testing.assert_allclose(heights[:, 40:], 1000)
    assert visible.sum() == 1600


def test_scene_owns_the_mask_and_opaque_output_is_unchanged():
    a = np.ma.array([[1, 1], [1, 1]], mask=[[0, 1], [0, 0]])
    scene = MapScene(width=32, height=32, options=RenderOptions(dem=a))
    a.mask[:] = False
    assert scene.still().shape == (32, 32, 3)
    assert not scene.still(transparent_nodata=True)[:16, 16:, :].any()
    clear = render_still(dem=a, width=32, height=32, transparent_nodata=True)
    assert np.all(clear[..., 3] == 255)
    np.testing.assert_array_equal(clear[..., :3], scene.still())


@pytest.mark.parametrize("fmt", ["gif", "mp4", "png"])
def test_invalid_transparency_request_keeps_existing_file(tmp_path, fmt):
    path = tmp_path / f"prior.{fmt}"
    path.write_bytes(b"prior")
    with pytest.raises(ValueError, match="custom DEM and PNG"):
        render_to_file(path, dem=None if fmt == "png" else np.eye(3), transparent_nodata=True)
    assert path.read_bytes() == b"prior"
