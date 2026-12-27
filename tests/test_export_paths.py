"""Save only the requested file and only after the encoder finishes."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reliefmap import MapScene, render_to_file, sheet
from reliefmap.cli import main


def link(path, target, *, hard=False):
    try:
        if hard:
            path.hardlink_to(target)
        else:
            path.symlink_to(target)
    except (NotImplementedError, OSError) as error:
        pytest.skip(f"links unavailable on this filesystem: {error}")


@pytest.mark.parametrize("alias", ["source", "hardlink", "symlink"])
def test_missing_parent_then_backtrack_cannot_hide_a_dem(tmp_path, alias):
    source = tmp_path / "ridge.npy"
    np.save(source, np.arange(4).reshape(2, 2))
    original = source.read_bytes()
    target = source
    if alias != "source":
        target = tmp_path / "map.png"
        link(target, source, hard=alias == "hardlink")
    output = tmp_path / "missing" / ".." / target.name
    with pytest.raises(ValueError, match="overwrite"):
        render_to_file(output, fmt="png", dem=source, width=16, height=16)
    assert source.read_bytes() == original
    assert target.samefile(source)
    assert not (tmp_path / "missing").exists()


def test_recheck_destination_before_publishing(tmp_path, monkeypatch):
    source = tmp_path / "ridge.npy"
    np.save(source, np.arange(4).reshape(2, 2))
    output = tmp_path / "map.png"
    original = source.read_bytes()

    def create_alias(*args, **kwargs):
        link(output, source, hard=True)
        return np.zeros((16, 16, 3), dtype=np.uint8)

    monkeypatch.setattr(MapScene, "still", create_alias)
    with pytest.raises(ValueError, match="overwrite"):
        render_to_file(output, dem=source, width=16, height=16)
    assert source.read_bytes() == original
    assert output.samefile(source)
    assert set(tmp_path.iterdir()) == {source, output}


def test_cli_does_not_replace_unrelated_file_under_an_implicit_extension(tmp_path, capsys):
    existing = tmp_path / "ridge.npy"
    existing.write_bytes(b"prior DEM")
    for name in ("ridge", "ridge.txt"):
        assert main(["dem", "-o", str(tmp_path / name), "--resolution", "16x16"]) == 2
        assert ".npy" in capsys.readouterr().err
    assert existing.read_bytes() == b"prior DEM"
    assert list(tmp_path.iterdir()) == [existing]


def test_numpy_output_name_round_trips_even_with_uppercase_suffix(tmp_path, capsys):
    target = tmp_path / "subdir" / "ridge.NPY"
    assert main(["dem", "-o", str(target), "--resolution", "24x16"]) == 0
    assert str(target) in capsys.readouterr().out
    assert list(target.parent.iterdir()) == [target]
    heights = np.load(target, allow_pickle=False)
    assert heights.dtype == np.float32
    assert heights.shape == (16, 24)
    assert np.isfinite(heights).all()
    assert (
        main(
            [
                "render",
                "--dem",
                str(target),
                "--resolution",
                "24x16",
                "-o",
                str(tmp_path / "map.png"),
            ]
        )
        == 0
    )


@pytest.mark.parametrize("suffix", ["gif", "npy"])
def test_explicit_format_cannot_disguise_a_render(tmp_path, suffix):
    path = tmp_path / f"previous.{suffix}"
    path.write_bytes(b"prior")
    assert main(["render", "-f", "png", "-o", str(path), "--resolution", "16x16"]) == 2
    assert path.read_bytes() == b"prior"


@pytest.fixture
def quick_sheet(monkeypatch):
    # Isolate proof sheet layout and saving from the six terrain generators.
    class FlatScene:
        def __init__(self, name, *, width, height, options):
            self.size = (height, width, 3)

        def still(self):
            return np.zeros(self.size, dtype=np.uint8)

    monkeypatch.setattr(sheet, "MapScene", FlatScene)


@pytest.mark.parametrize("command,ext", [("dem", "npy"), ("sheet", "png"), ("render", "png")])
@pytest.mark.parametrize("dangling", [False, True])
def test_output_symlink_cannot_redirect_a_write(tmp_path, quick_sheet, command, ext, dangling):
    target = tmp_path / "data"
    if not dangling:
        target.write_bytes(b"prior")
    output = tmp_path / f"out.{ext}"
    link(output, target)
    args = ["--cell-width", "160"] if command == "sheet" else ["--resolution", "16x16"]
    assert main([command, "-o", str(output), *args]) == 2
    assert output.is_symlink()
    if dangling:
        assert not target.exists()
    else:
        assert target.read_bytes() == b"prior"


@pytest.mark.parametrize("command", ["dem", "sheet"])
def test_partial_write_never_replaces_previous_file(tmp_path, monkeypatch, quick_sheet, command):
    def partial_save(destination, *args, **kwargs):
        if hasattr(destination, "write"):
            destination.write(b"partial")
        else:
            Path(destination).write_bytes(b"partial")
        raise OSError("disk full")

    if command == "dem":
        destination = tmp_path / "prior.npy"
        args = ["--resolution", "16x16"]
        monkeypatch.setattr(np, "save", partial_save)
    else:
        destination = tmp_path / "prior.png"
        args = ["--cell-width", "160"]
        monkeypatch.setattr(Image.Image, "save", lambda image, *a, **kw: partial_save(*a, **kw))

    destination.write_bytes(b"prior")
    assert main([command, "-o", str(destination), *args]) == 2
    assert destination.read_bytes() == b"prior"
    assert list(tmp_path.iterdir()) == [destination]


def test_sheet_rejects_unknown_format_before_drawing(tmp_path, monkeypatch):
    def should_not_render(*args, **kwargs):
        pytest.fail("attempted to render the sheet")

    monkeypatch.setattr(sheet, "MapScene", should_not_render)
    assert main(["sheet", "-o", str(tmp_path / "invalid.noformat"), "--cell-width", "160"]) == 2
    assert not list(tmp_path.iterdir())


def test_mapped_numpy_input_remains_protected(tmp_path):
    source = tmp_path / "ridge.npy"
    np.save(source, np.eye(2))
    output = tmp_path / "alias.png"
    link(output, source, hard=True)
    with pytest.raises(ValueError, match="overwrite"):
        render_to_file(output, dem=np.load(source, mmap_mode="r"), width=16, height=16)
    assert source.samefile(output)


def test_missing_input_cannot_create_output_directory(tmp_path):
    output = tmp_path / "missing" / "map.png"
    assert main(["render", "--dem", str(tmp_path / "missing.npy"), "-o", str(output)]) == 2
    assert not output.parent.exists()


def test_dem_dimensions_allow_small_grids_and_reject_invalid_shapes(tmp_path):
    output = tmp_path / "small.npy"
    assert main(["dem", "--resolution", "2x2", "-o", str(output)]) == 0
    assert np.load(output).shape == (2, 2)
    previous = output.read_bytes()
    assert main(["dem", "--resolution", "2x1", "-o", str(output)]) == 2
    assert output.read_bytes() == previous
