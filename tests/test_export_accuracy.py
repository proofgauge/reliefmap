"""Compare tiny, synthetic exports against their source samples and timing."""

import json
import shutil
import struct
import subprocess

import numpy as np
import pytest
from PIL import Image, ImageSequence

from reliefmap import export, render_to_file, studio
from reliefmap.cli import main
from reliefmap.elevation import read_grid


def unsigned_grid(path, *, marker, sample_format=True):
    # Pillow writes its own I-mode TIFFs as signed. Build a separate little-endian
    # grayscale strip so the fixture is unambiguously unsigned on disk.
    text = b"4294967295\0" if marker else b""
    count = 10 + int(marker) + int(sample_format)
    data_start = 8 + 2 + 12 * count + 4
    strip = data_start + len(text) + (len(text) % 2)
    fields = [
        (256, 4, 1, 2),
        (257, 4, 1, 2),
        (258, 3, 1, 32),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, strip),
        (277, 3, 1, 1),
        (278, 4, 1, 2),
        (279, 4, 1, 16),
        (284, 3, 1, 1),
    ]
    if sample_format:
        fields.append((339, 3, 1, 1))
    if marker:
        fields.append((42113, 2, len(text), data_start))
    header = struct.pack("<2sHIH", b"II", 42, 8, count)
    header += b"".join(struct.pack("<HHII", *field) for field in fields)
    header += struct.pack("<I", 0) + text
    path.write_bytes(header.ljust(strip, b"\0") + struct.pack("<4I", 100, 200, 300, 4294967295))


def test_uint32_nodata_survives_the_tiff_decoder(tmp_path, capsys):
    src = tmp_path / "source.tif"
    unsigned_grid(src, marker=True)
    out = tmp_path / "mask.png"
    assert (
        main(
            [
                "render",
                "--dem",
                str(src),
                "-o",
                str(out),
                "--resolution",
                "16x16",
                "--no-furniture",
                "--transparent-nodata",
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["dem"]["range_m"] == [100, 300]
    assert report["dem"]["filled_samples"] == 1
    assert report["transparent_pixels"] == 64
    assert read_grid(src).values[1, 1] == 200
    expected = np.full((16, 16), 255)
    expected[8:, 8:] = 0
    with Image.open(out) as image:
        np.testing.assert_array_equal(np.asarray(image)[..., 3], expected)


@pytest.mark.parametrize("sample_format", [True, False])
def test_unsigned_unmarked_high_values_and_signed_depths(tmp_path, sample_format):
    src = tmp_path / "unmarked.tif"
    unsigned_grid(src, marker=False, sample_format=sample_format)
    assert read_grid(src).bounds == (100, 4294967295)
    signed = tmp_path / "signed.tif"
    Image.fromarray(np.array([[100, 200], [300, -1]], dtype=np.int32)).save(signed)
    assert read_grid(signed).bounds == (-1, 300)


@pytest.mark.parametrize("fps", [120, 0.001])
def test_unrepresentable_gif_delay_fails_before_render(tmp_path, monkeypatch, fps):
    path = tmp_path / "map.gif"
    path.write_bytes(b"previous")

    def unexpected(*args, **kwargs):
        pytest.fail("invalid timing reached terrain generation or FFmpeg")

    monkeypatch.setattr(export, "MapScene", unexpected)
    monkeypatch.setattr(export, "_require_ffmpeg", unexpected)
    with pytest.raises(ValueError, match="GIF"):
        render_to_file(path, duration=0.05, fps=fps)
    assert path.read_bytes() == b"previous"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
@pytest.mark.parametrize(
    "frames, fps, delays",
    [
        (2, 3, [330, 340]),
        (3, 24, [40, 40, 50]),
        (5, 29.97, [30, 40, 30, 30, 40]),
        (2, 100, [10, 10]),
    ],
)
def test_gif_rounds_cumulative_time_including_last_frame(tmp_path, frames, fps, delays):
    path = tmp_path / "100% ready" / "loop.gif"
    report = render_to_file(
        path, width=33, height=25, dem=np.eye(2), duration=frames / fps, fps=fps
    )
    with Image.open(path) as image:
        assert image.size == (33, 25)
        assert [frame.info["duration"] for frame in ImageSequence.Iterator(image)] == delays
    assert report["resolution"] == "33x25"
    assert report["frames"] == frames
    assert report["requested_duration"] == frames / fps
    assert report["requested_fps"] == fps
    assert report["duration"] == sum(delays) / 1000
    assert report["fps"] == pytest.approx(frames / report["duration"])


@pytest.mark.skipif(
    not all(map(shutil.which, ["ffmpeg", "ffprobe"])), reason="FFmpeg and ffprobe required"
)
def test_cli_reports_encoded_mp4_size_and_duration(tmp_path, capsys):
    src = tmp_path / "sample.npy"
    np.save(src, np.eye(2))
    path = tmp_path / "map.mp4"
    assert (
        main(
            [
                "render",
                "--dem",
                str(src),
                "-o",
                str(path),
                "--resolution",
                "33x25",
                "--duration",
                "0.4",
                "--fps",
                "4",
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    assert report["requested_resolution"] == "33x25"
    assert report["resolution"] == f"{stream['width']}x{stream['height']}" == "34x26"
    assert report["frames"] == int(stream["nb_frames"]) == 2
    assert report["requested_duration"] == 0.4
    assert report["duration"] == float(stream["duration"]) == 0.5


@pytest.mark.parametrize("field,value", [("resolution", "1920x1344"), ("fps", 31), ("duration", 0)])
def test_studio_rejects_unsupported_video_settings_without_silent_clamping(
    monkeypatch, field, value
):
    def unexpected(*args, **kwargs):
        pytest.fail("an unsupported Studio request reached the renderer")

    monkeypatch.setattr(studio, "render_to_file", unexpected)
    with pytest.raises(ValueError, match=field):
        studio.export_bytes({"format": "gif", field: value})


def test_default_cli_name_and_summary_use_encoded_format(tmp_path, monkeypatch, capsys):
    def fake_encoder(folder, out, fps):
        out.write_bytes(b"encoded")

    monkeypatch.setattr(export, "_require_ffmpeg", lambda: None)
    monkeypatch.setattr(export, "_encode_gif", fake_encoder)
    monkeypatch.chdir(tmp_path)
    np.save("ridge.npy", np.eye(2))
    args = ["render", "--dem", "ridge.npy", "-f", "gif", "--resolution", "16x16"]
    assert main([*args, "--duration", "0.5", "--fps", "3"]) == 0
    assert (tmp_path / "relief.gif").read_bytes() == b"encoded"
    assert not (tmp_path / "relief.png").exists()
    assert "0.67 s" in capsys.readouterr().out
