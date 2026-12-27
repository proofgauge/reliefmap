"""Local dark-mode Web UI for reliefmap (``reliefmap studio``), stdlib http.server only."""

from __future__ import annotations

import io
import json
import math
import tempfile
import threading
import webbrowser
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from reliefmap.export import MapScene, render_to_file
from reliefmap.presets import PRESET_NAMES, PRESETS
from reliefmap.render import RenderOptions

PREVIEW_W, PREVIEW_H = 900, 630

_STUDIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>reliefmap studio — Shaded-Relief Topographic Maps</title>
<style>
:root { color-scheme: dark; }
  :root { --bg:#0b0d10; --panel:#12151a; --card:#181c22; --border:#2a3038; --text:#ece7dd;
          --muted:#9a958a; --accent:#dea868; --accent2:#f3d2a4; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         background:var(--bg); color:var(--text); }
  header { display:flex; justify-content:space-between; align-items:center; padding:16px 26px;
           background:var(--panel); border-bottom:1px solid var(--border); }
  .brand { display:flex; align-items:baseline; gap:12px; }
  h1 { margin:0; font-size:19px; letter-spacing:.22em; font-weight:600; }
  .brand small { color:var(--muted); font-size:12px; letter-spacing:.04em; }
  .badge { font-size:12px; color:var(--accent2); background:#2a2014; padding:5px 12px; border-radius:999px;
           border:1px solid #5e4626; letter-spacing:.04em; }
  main { display:grid; grid-template-columns: 320px 1fr; gap:20px; padding:20px 26px; max-width:1520px; margin:0 auto; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; }
  h2 { margin:0 0 10px; font-size:11px; letter-spacing:.16em; color:var(--muted); text-transform:uppercase; font-weight:600; }
  .plist { display:flex; flex-direction:column; gap:6px; margin-bottom:18px; }
  .pbtn { text-align:left; padding:9px 12px; border-radius:9px; border:1px solid var(--border); background:var(--card);
          color:var(--text); cursor:pointer; font-size:13px; display:flex; gap:10px; align-items:center; }
  .pbtn .n { color:var(--accent); font-variant-numeric: tabular-nums; font-size:11px; width:18px; }
  .pbtn:hover { border-color:#46505c; }
  .pbtn.active { border-color:var(--accent); background:#2a2014; box-shadow: inset 0 0 0 1px #5e4626; }
  .control { margin-bottom:13px; }
  .control label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:5px; }
  .control label strong { color:var(--text); font-weight:600; font-variant-numeric: tabular-nums; }
  select, input[type=number] { width:100%; padding:8px 10px; border-radius:8px; border:1px solid var(--border);
           background:var(--card); color:var(--text); font-size:13px; }
  .row2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  input[type=range] { width:100%; accent-color:var(--accent); }
  .check { display:flex; gap:8px; align-items:center; font-size:13px; color:var(--muted); margin:6px 0 12px; }
  .stage { position:relative; background:#050608; border:1px solid var(--border); border-radius:14px; overflow:hidden; }
  .stage img { display:block; width:100%; aspect-ratio:10/7; object-fit:contain; background:#050608; }
  .hud { position:absolute; left:14px; top:12px; display:flex; gap:8px; }
  .chip { font-size:11px; padding:4px 9px; border-radius:6px; background:rgba(8,9,11,.72); border:1px solid rgba(222,168,104,.4);
          color:var(--accent2); letter-spacing:.06em; }
  .busy { position:absolute; right:14px; top:12px; font-size:11px; color:var(--accent2); opacity:0; transition:opacity .2s;
          background:rgba(8,9,11,.72); padding:4px 9px; border-radius:6px; }
  .busy.on { opacity:1; }
  .btn { padding:9px 16px; border-radius:9px; border:1px solid var(--border); background:var(--card); color:var(--text);
         cursor:pointer; font-size:13px; }
  .btn:hover { border-color:#46505c; }
  .btn.primary { background:linear-gradient(180deg,#9a6a32,#744d22); border-color:#b9854a; color:#fff; font-weight:600; }
  .btn:disabled { opacity:.5; cursor:progress; }
  .export { margin-top:14px; display:grid; grid-template-columns: 1fr 1fr 1fr 1fr auto; gap:12px; align-items:end; }
  .desc { margin:14px 4px 0; color:var(--muted); font-size:13px; }
  .status { margin-top:8px; font-size:12px; color:var(--accent2); min-height:16px; }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } .export { grid-template-columns: 1fr 1fr; } }

@media (max-width: 640px) {
  header, .brand, .hud { flex-wrap: wrap; gap: 8px; }
  header, main { padding: 12px; }
  main { grid-template-columns: minmax(0, 1fr); }
  .export > *, .row2 > *, input, select { min-width: 0; }
  .status { overflow-wrap: anywhere; }
}
@media (max-width: 420px) {
  .export { grid-template-columns: minmax(0, 1fr); }
}
</style>
</head>
<body>
<header>
  <div class="brand"><h1>RELIEFMAP</h1><small>studio · Swiss shaded-relief &amp; contour cartography</small></div>
  <div class="badge">CPU · NumPy · v1.0.0</div>
</header>
<main>
  <aside class="panel">
    <h2>Terrain</h2>
    <div class="plist" id="plist"></div>
    <h2>Cartography</h2>
    <div class="control"><label for="az">Sun azimuth <strong id="azv"></strong></label><input type="range" id="az" min="0" max="360" step="1" value="315"></div>
    <div class="control"><label for="alt">Sun altitude <strong id="altv"></strong></label><input type="range" id="alt" min="10" max="85" step="1" value="42"></div>
    <div class="control"><label for="ci">Contour interval <strong id="civ"></strong></label><input type="range" id="ci" min="0" max="100" step="1" value="50"></div>
    <div class="control"><label for="ex">Vertical exaggeration <strong id="exv"></strong></label><input type="range" id="ex" min="0.3" max="3" step="0.05" value="1"></div>
    <div class="row2">
      <div class="control"><label for="seed">Seed</label><input type="number" id="seed" value="7" step="1"></div>
      <div class="control"><label>&nbsp;</label><button class="btn" id="reseed" style="width:100%">New seed</button></div>
    </div>
    <label class="check"><input type="checkbox" id="contours" checked> Contour lines</label>
    <label class="check"><input type="checkbox" id="furniture" checked> Map furniture (neatline, title, legend)</label>
  </aside>
  <section>
    <div class="stage">
      <img id="view" alt="relief map preview" />
      <div class="hud"><span class="chip" id="chip">SWISS-ALPS</span></div>
      <div class="busy" id="busy">rendering…</div>
    </div>
    <button class="btn" id="retry" hidden>Preview failed — retry</button>
    <p class="desc" id="desc"></p>
    <div class="panel export">
      <div class="control"><label for="fmt">Format</label><select id="fmt"><option>png</option><option>gif</option><option>mp4</option></select></div>
      <div class="control"><label for="res">Resolution</label><select id="res"><option>960x672</option><option selected>1280x896</option><option value="1920x1344">1920x1344 (PNG only)</option><option>640x448</option></select></div>
      <div class="control"><label for="anim">Animation</label><select id="anim"><option value="sun">sun sweep</option><option value="flyover">flyover</option></select></div>
      <div class="control"><label for="dur">GIF / MP4 seconds</label><input type="number" id="dur" value="4" min="1" max="20" step="1"></div>
      <button class="btn primary" id="export" disabled>Export</button>
    </div>
    <div class="status" id="status" role="status"></div>
  </section>
</main>
<script>
const $ = (id) => document.getElementById(id);
let preset = "swiss-alps", meta = null, timer = null, seq = 0;
const defaults = {};
function ciValue() {
  const p = meta.presets.find(p => p.name === preset);
  const t = Number($("ci").value) / 100;
  const mult = Math.pow(4, (t - 0.5) * 2);
  return Math.round(p.contour_interval * mult * 100) / 100;
}
function params(small) {
  const q = new URLSearchParams();
  q.set("preset", preset);
  q.set("azimuth", $("az").value);
  q.set("altitude", $("alt").value);
  q.set("contour", ciValue());
  q.set("exaggeration", $("ex").value);
  q.set("seed", $("seed").value);
  q.set("contours", $("contours").checked ? "1" : "0");
  q.set("furniture", $("furniture").checked ? "1" : "0");
  if (small) q.set("small", "1");
  return q;
}
function labels() {
  $("azv").textContent = $("az").value + "°";
  $("altv").textContent = $("alt").value + "°";
  $("civ").textContent = ciValue();
  $("exv").textContent = Number($("ex").value).toFixed(2) + "×";
}
let rendering = false, pending = null;
function startPreview() {
  if (rendering || !pending) return;
  const job = pending;
  pending = null;
  rendering = true;
  const img = new Image();
  function finish(ok) {
    rendering = false;
    if (!pending) {
      if (ok) {
        img.id = "view";
        img.alt = job.title;
        img.onload = img.onerror = null;
        $("view").replaceWith(img);
      }
      if (!job.small) {
        $("busy").classList.remove("on");
        $("retry").hidden = ok;
      }
    }
    startPreview();
  }
  img.onload = () => finish(true);
  img.onerror = () => finish(false);
  img.src = job.src;
}
function refresh(small) {
  clearTimeout(timer);
  labels();
  $("busy").classList.add("on");
  $("retry").hidden = true;
  pending = {
    small,
    title: preset + " shaded relief",
    src: "/api/frame?" + params(small).toString() + "&_=" + (++seq)
  };
  startPreview();
}
function schedule() {
  refresh(true);
  timer = setTimeout(() => refresh(false), 350);
}
$("retry").onclick = () => refresh(false);
function selectPreset(name) {
  preset = name;
  const p = meta.presets.find(p => p.name === name);
  $("az").value = p.sun_azimuth; $("alt").value = p.sun_altitude; $("ci").value = 50;
  $("ex").value = p.exaggeration; $("seed").value = p.seed;
  $("chip").textContent = name.toUpperCase();
  $("desc").textContent = p.title + " — " + p.description;
  document.querySelectorAll(".pbtn").forEach(b => b.classList.toggle("active", b.dataset.name === name));
  refresh(false);
}
async function boot() {
  const response = await fetch("/api/meta");
  if (!response.ok) throw new Error("Could not load the preset list.");
  meta = await response.json();
  const list = $("plist");
  meta.presets.forEach((p, i) => {
    const b = document.createElement("button");
    b.className = "pbtn"; b.dataset.name = p.name;
    b.innerHTML = '<span class="n">' + String(i + 1).padStart(2, "0") + '</span><span>' + p.title + '</span>';
    b.onclick = () => selectPreset(p.name);
    list.appendChild(b);
  });
  ["az", "alt", "ci", "ex"].forEach(id => $(id).addEventListener("input", schedule));
  ["seed", "contours", "furniture"].forEach(id => $(id).addEventListener("change", () => refresh(false)));
  $("reseed").onclick = () => { $("seed").value = Math.floor(Math.random() * 100000); refresh(false); };
  selectPreset(preset);
  $("export").disabled = false;
}
$("export").onclick = async () => {
  const btn = $("export"); btn.disabled = true;
  $("status").textContent = "rendering export… (CPU render, animations can take a while)";
  const body = Object.fromEntries(params().entries());
  body.format = $("fmt").value; body.resolution = $("res").value; body.duration = $("dur").value;
  body.animation = $("anim").value; body.fps = 12;
  try {
    const res = await fetch("/api/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "reliefmap-" + body.preset + "." + body.format;
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    a.click();
    $("status").textContent = "exported " + a.download;
  } catch (e) {
    $("status").textContent = "export failed: " + e.message;
  }
  btn.disabled = false;
};
boot().catch(() => { $("status").textContent = "Could not load the preset list. Reload to try again."; });
</script>
</body>
</html>
"""


def _one(q: dict, key: str, default: str) -> str:
    v = q.get(key, default)
    return v[0] if isinstance(v, list) else str(v)


def _float(q: dict, key: str) -> float | None:
    v = q.get(key)
    if v is None:
        return None
    v = v[0] if isinstance(v, list) else v
    if v in ("", "null", "None"):
        return None
    value = float(v)
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def _seed(q: dict) -> int | None:
    raw = _one(q, "seed", "").strip()
    if raw in ("", "null", "None"):
        return None
    # Avoid routing integer seeds through a float, which loses bits above 2**53.
    if raw.removeprefix("+").removeprefix("-").isdecimal():
        return int(raw)
    value = _float(q, "seed")
    if value is None or not value.is_integer():
        raise ValueError("seed must be an integer")
    return int(value)


def parse_request(q: dict) -> tuple[str, RenderOptions, dict]:
    """Return (preset, render options, settings) from query/body values."""
    preset = _one(q, "preset", "swiss-alps")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    az = _float(q, "azimuth")
    alt = _float(q, "altitude")
    ci = _float(q, "contour")
    ex = _float(q, "exaggeration")
    options = RenderOptions(
        seed=_seed(q),
        sun_azimuth=None if az is None else az % 360.0,
        sun_altitude=None if alt is None else max(5.0, min(alt, 89.0)),
        contour_interval=None if ci is None else max(ci, 1e-3),
        exaggeration=None if ex is None else max(0.1, min(ex, 6.0)),
        show_contours=_one(q, "contours", "1") != "0",
        furniture=_one(q, "furniture", "1") != "0",
    )
    duration = _float(q, "duration")
    fps = _float(q, "fps")
    settings = {
        "small": _one(q, "small", "0") == "1",
        "duration": 4.0 if duration is None else duration,
        "fps": 12.0 if fps is None else fps,
        "animation": _one(q, "animation", "sun"),
    }
    return preset, options, settings


def meta() -> dict:
    return {
        "presets": [
            {
                "name": n,
                "title": PRESETS[n].title,
                "description": PRESETS[n].description,
                "sun_azimuth": PRESETS[n].sun_azimuth,
                "sun_altitude": PRESETS[n].sun_altitude,
                "contour_interval": PRESETS[n].contour_interval,
                "exaggeration": PRESETS[n].exaggeration,
                "seed": PRESETS[n].seed,
            }
            for n in PRESET_NAMES
        ]
    }


@lru_cache(maxsize=12)
def _cached_scene(preset: str, seed: int, width: int, height: int) -> MapScene:
    """Cache only built-in terrain, independent of lighting and decoration."""
    scene = MapScene(preset, width=width, height=height, options=RenderOptions(seed=seed))
    scene.dem.setflags(write=False)
    return scene


def render_preview_png(q: dict) -> bytes:
    preset, options, s = parse_request(q)
    w, h = (450, 315) if s["small"] else (PREVIEW_W, PREVIEW_H)
    seed = PRESETS[preset].seed if options.seed is None else options.seed
    scene = _cached_scene(preset, seed, w, h)
    buf = io.BytesIO()
    Image.fromarray(scene.frame(options)).save(buf, "PNG")
    return buf.getvalue()


def export_bytes(body: dict) -> tuple[bytes, str, str]:
    """Render an export and return (data, filename, content_type)."""
    fmt = str(body.get("format", "png"))
    if fmt not in ("png", "gif", "mp4"):
        raise ValueError(f"unknown export format {fmt!r}")
    res = str(body.get("resolution", "1280x896")).lower().split("x")
    if len(res) != 2:
        raise ValueError("resolution must look like 1280x896")
    width, height = int(res[0]), int(res[1])
    if fmt != "png" and max(width, height) > 1280:
        raise ValueError("Studio animation resolution cannot exceed 1280 on either side")
    q = {k: str(v) for k, v in body.items()}
    preset, options, s = parse_request(q)
    if fmt != "png":
        if not 0.5 <= s["duration"] <= 20:
            raise ValueError("Studio animation duration must be between 0.5 and 20 seconds")
        if not 1 <= s["fps"] <= 30:
            raise ValueError("Studio animation fps must be between 1 and 30")
    with tempfile.TemporaryDirectory(prefix="reliefmap-studio-") as tmp:
        out = Path(tmp) / f"reliefmap-{preset}.{fmt}"
        render_to_file(out, preset, fmt=fmt, width=width, height=height, duration=s["duration"],
                       fps=s["fps"], animation=s["animation"], seed=options.seed,
                       sun_azimuth=options.sun_azimuth, sun_altitude=options.sun_altitude,
                       contour_interval=options.contour_interval, exaggeration=options.exaggeration,
                       show_contours=options.show_contours, furniture=options.furniture)
        data = out.read_bytes()
    ctype = {"png": "image/png", "gif": "image/gif", "mp4": "video/mp4"}[fmt]
    return data, out.name, ctype


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "reliefmap-studio/1.0"

        def log_message(self, fmt: str, *args: object) -> None:  # quiet by default
            return

        def _send(self, data: bytes, ctype: str, status: int = 200, filename: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    self._send(_STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif url.path == "/api/meta":
                    self._send(json.dumps(meta()).encode(), "application/json")
                elif url.path == "/api/frame":
                    with lock:
                        png = render_preview_png(parse_qs(url.query))
                    self._send(png, "image/png")
                else:
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError) as exc:
                self._send(f"bad request: {exc}".encode(), "text/plain", HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            url = urlparse(self.path)
            if url.path != "/api/export":
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                with lock:
                    data, filename, ctype = export_bytes(body)
                self._send(data, ctype, filename=filename)
            except (ValueError, KeyError, RuntimeError, FileNotFoundError) as exc:
                self._send(f"bad request: {exc}".encode(), "text/plain", HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)


def run_studio(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    server = create_studio_server(host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"reliefmap studio: {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
