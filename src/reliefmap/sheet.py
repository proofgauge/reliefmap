"""Cartographic proof sheet: a 3x2 showcase of the six topographic presets."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from reliefmap._output import staged_output
from reliefmap.export import MapScene, check_size
from reliefmap.presets import PRESET_NAMES, PRESETS
from reliefmap.render import RenderOptions

BG = (22, 24, 28)
PANEL = (30, 33, 38)
LINE = (58, 62, 70)
TEXT = (240, 234, 222)
MUTED = (160, 156, 146)
ACCENT = (222, 170, 104)

_SANS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
_SANS_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
_SERIF = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
]


def font(size: int, kind: str = "sans") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = {"sans": _SANS, "bold": _SANS_BOLD, "serif": _SERIF}[kind]
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def tracked(draw: ImageDraw.ImageDraw, xy, text: str, fnt, fill, spacing: float = 2.0) -> float:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + spacing
    return x


def _wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_w: float) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=fnt) > max_w and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def build_proof_sheet(
    output: str | Path,
    *,
    cell_width: int = 800,
    seed: int | None = None,
    columns: int = 3,
) -> Path:
    """Render every preset and lay the maps out as a labelled grid."""
    if cell_width < 160:
        raise ValueError("cell_width must be at least 160")
    out = Path(output)
    suffix = out.suffix.lower()
    if Image.registered_extensions().get(suffix) not in Image.SAVE:
        raise ValueError("proof sheet needs a writable image extension such as .png")
    with staged_output(out, suffix) as staged:
        canvas = _draw_sheet(cell_width, seed, columns)
        canvas.save(staged, optimize=True)
    return out


def _draw_sheet(cw: int, seed: int | None, columns: int) -> Image.Image:
    ch = round(cw * 0.7)
    check_size(cw, ch)
    cols = max(1, columns)
    names = list(PRESET_NAMES)
    rows = (len(names) + cols - 1) // cols
    pad = round(cw * 0.05)
    gap = round(cw * 0.03)
    cap_h = round(cw * 0.105)
    header_h = round(cw * 0.19)
    footer_h = round(cw * 0.05)
    width = pad * 2 + cols * cw + (cols - 1) * gap
    height = header_h + rows * (ch + cap_h) + (rows - 1) * gap + footer_h

    if width * height > 7680 * 4320:
        raise ValueError("proof sheet exceeds the 7680x4320 pixel budget")
    canvas = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(canvas)
    s = cw / 800.0
    tracked(d, (pad, pad * 0.55), "RELIEFMAP  ·  CARTOGRAPHIC PROOF SHEET  ·  v1.0.0",
            font(round(20 * s), "bold"), ACCENT, 3.0 * s)
    d.text((pad - 2, pad * 0.55 + 30 * s), "Six shaded-relief topographic maps",
           font=font(round(50 * s), "serif"), fill=TEXT)
    sub = ("Swiss multi-directional hillshade  ·  hypsometric tints & bathymetry  ·  "
           "major/minor contours  ·  eroded procedural DEMs")
    d.text((pad, header_h - 34 * s), sub, font=font(round(17 * s)), fill=MUTED)
    d.line([(pad, header_h - 10 * s), (width - pad, header_h - 10 * s)], fill=LINE, width=1)

    f_idx = font(round(14 * s), "bold")
    f_name = font(round(26 * s), "serif")
    f_desc = font(round(14 * s))
    for i, name in enumerate(names):
        r, c = divmod(i, cols)
        x = pad + c * (cw + gap)
        y = header_h + r * (ch + cap_h + gap)
        scene = MapScene(name, width=cw, height=ch, options=RenderOptions(seed=seed))
        canvas.paste(Image.fromarray(scene.still()), (x, y))
        d.rectangle([x, y, x + cw - 1, y + ch - 1], outline=LINE, width=1)
        p = PRESETS[name]
        cy = y + ch + 10 * s
        tracked(d, (x + 2, cy + 8 * s), f"{i + 1:02d}", f_idx, ACCENT, 1.5 * s)
        d.text((x + 34 * s, cy - 2 * s), p.title, font=f_name, fill=TEXT)
        desc = _wrap(d, p.description, f_desc, cw - 40 * s)
        if desc:
            d.text((x + 36 * s, cy + 34 * s), desc[0], font=f_desc, fill=MUTED)

    foot = "proofgauge / reliefmap   ·   CPU-only procedural cartography   ·   MIT"
    d.text((pad, height - footer_h + 4 * s), foot, font=font(round(14 * s)), fill=MUTED)
    return canvas
