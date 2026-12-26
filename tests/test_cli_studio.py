import argparse
import json
import shutil
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

from reliefmap.cli import build_parser, main, parse_resolution
from reliefmap.export import infer_format, render_to_file
from reliefmap.sheet import build_proof_sheet
from reliefmap.studio import (
    create_studio_server,
    export_bytes,
    meta,
    parse_request,
    render_preview_png,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_parse_resolution():
    assert parse_resolution("1920x1344") == (1920, 1344)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_resolution("big")


def test_infer_format():
    assert infer_format("a.png") == "png"
    assert infer_format("a.gif") == "gif"
    assert infer_format("a.mp4") == "mp4"
    assert infer_format("a.bin", "gif") == "gif"
    with pytest.raises(ValueError):
        infer_format("a.txt")
    with pytest.raises(ValueError):
        infer_format("a.png", "avi")


def test_render_to_file_rejects_bad_size(tmp_path):
    with pytest.raises(ValueError):
        render_to_file(tmp_path / "x.png", "swiss-alps", width=4, height=4)


def test_cli_render_png(tmp_path, capsys):
    out = tmp_path / "m.png"
    assert main(["render", "-p", "grand-canyon", "-o", str(out), "--resolution", "160x112", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["frames"] == 1 and report["format"] == "png"
    with Image.open(out) as img:
        assert img.size == (160, 112)


def test_cli_render_with_options(tmp_path):
    out = tmp_path / "m.png"
    rc = main(["render", "-p", "fuji-volcano", "-o", str(out), "--resolution", "160x112", "--seed", "9",
               "--sun-azimuth", "120", "--sun-altitude", "30", "--contour-interval", "100",
               "--exaggeration", "1.5", "--no-furniture"])
    assert rc == 0 and out.exists()


def test_cli_render_custom_dem(tmp_path):
    dem = tmp_path / "d.npy"
    np.save(dem, np.random.default_rng(1).random((30, 40)) * 100)
    out = tmp_path / "m.png"
    assert main(["render", "--dem", str(dem), "-o", str(out), "--resolution", "120x90"]) == 0
    with Image.open(out) as img:
        assert img.size == (120, 90)


def test_cli_errors(tmp_path, capsys):
    assert main(["render", "-p", "nope", "-o", str(tmp_path / "x.png")]) == 2
    assert main(["render", "--dem", str(tmp_path / "missing.npy"), "-o", str(tmp_path / "x.png")]) == 2
    assert main(["render", "--exaggeration", "0", "-o", str(tmp_path / "x.png")]) == 2
    assert "error" in capsys.readouterr().err


@needs_ffmpeg
def test_cli_gif_and_mp4(tmp_path):
    gif = tmp_path / "a.gif"
    mp4 = tmp_path / "a.mp4"
    assert main(["render", "-o", str(gif), "--resolution", "128x90", "--duration", "0.5", "--fps", "6"]) == 0
    assert main(["render", "-p", "fjord-archipelago", "-o", str(mp4), "--resolution", "128x90",
                 "--duration", "0.5", "--fps", "6", "--animation", "flyover"]) == 0
    assert gif.stat().st_size > 0 and mp4.stat().st_size > 0
    with Image.open(gif) as img:
        assert getattr(img, "n_frames", 1) >= 2


def test_cli_dem_export(tmp_path):
    out = tmp_path / "dem.npy"
    assert main(["dem", "-p", "caldera-lake", "-o", str(out), "--resolution", "64x48"]) == 0
    assert np.load(out).shape == (48, 64)


def test_cli_list(capsys):
    assert main(["list"]) == 0
    assert "mars-olympus" in capsys.readouterr().out


def test_cli_sheet(tmp_path):
    out = tmp_path / "sheet.png"
    assert main(["sheet", "-o", str(out), "--cell-width", "160"]) == 0
    with Image.open(out) as img:
        assert img.size[0] > 480


def test_sheet_rejects_tiny_cells(tmp_path):
    with pytest.raises(ValueError):
        build_proof_sheet(tmp_path / "s.png", cell_width=50)


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_studio_meta_and_request():
    m = meta()
    assert len(m["presets"]) == 6
    preset, opt, s = parse_request({"preset": ["mars-olympus"], "azimuth": ["400"], "exaggeration": ["9"],
                                    "contours": ["0"]})
    assert preset == "mars-olympus" and opt.sun_azimuth == 40.0
    assert opt.exaggeration == 6.0 and opt.show_contours is False
    with pytest.raises(ValueError):
        parse_request({"preset": ["nope"]})


def test_studio_preview_png():
    data = render_preview_png({"preset": ["caldera-lake"], "small": ["1"]})
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_studio_export_png():
    data, name, ctype = export_bytes({"preset": "fuji-volcano", "format": "png", "resolution": "160x112"})
    assert data[:4] == b"\x89PNG" and name.endswith(".png") and ctype == "image/png"
    with pytest.raises(ValueError):
        export_bytes({"format": "bmp"})


@needs_ffmpeg
def test_studio_export_gif():
    data, name, ctype = export_bytes({"preset": "swiss-alps", "format": "gif", "resolution": "128x90",
                                      "duration": "0.5", "fps": "6"})
    assert data[:3] == b"GIF" and ctype == "image/gif"


def _read_response(request):
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def test_studio_http_endpoints():
    server = create_studio_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        html = _read_response(base + "/").decode()
        assert "reliefmap studio" in html
        m = json.loads(_read_response(base + "/api/meta"))
        assert len(m["presets"]) == 6
        png = _read_response(base + "/api/frame?preset=swiss-alps&small=1&azimuth=200")
        assert png[:4] == b"\x89PNG"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/frame?preset=nope")
        with e.value as error:
            assert error.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/missing")
        with e.value as error:
            assert error.code == 404
        req = urllib.request.Request(base + "/api/export", data=json.dumps(
            {"preset": "grand-canyon", "format": "png", "resolution": "160x112"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        assert _read_response(req)[:4] == b"\x89PNG"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()
