"""Command-line interface for reliefmap."""

from __future__ import annotations

import argparse
import json
import sys

from reliefmap import __version__
from reliefmap.presets import PRESET_NAMES, PRESETS, get_preset


def parse_resolution(value: str) -> tuple[int, int]:
    try:
        w, h = value.lower().split("x")
        return int(w), int(h)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"resolution must look like 1280x896, got {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reliefmap",
        description="Procedural shaded-relief topographic maps: Swiss hillshading, hypsometric tints and contours (CPU-only).",
    )
    parser.add_argument("--version", action="version", version=f"reliefmap {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("render", help="render a still map (PNG) or a sun-sweep / flyover animation (GIF/MP4)")
    r.add_argument("-p", "--preset", default="swiss-alps", help=f"one of: {', '.join(PRESET_NAMES)}")
    r.add_argument("--dem", default=None, help="custom heightfield (.npy, ESRI ASCII .asc or GeoTIFF .tif)")
    r.add_argument("-o", "--output", help="output path (default: relief.png or relief.<format>)")
    r.add_argument("-f", "--format", choices=("png", "gif", "mp4"), help="set the output format (must match a recognized extension)")
    r.add_argument("--seed", type=int, default=None, help="terrain seed (default: preset seed)")
    r.add_argument("--sun-azimuth", type=float, default=None, help="direction the sun shines from, degrees clockwise from north")
    r.add_argument("--sun-altitude", type=float, default=None, help="sun altitude above the horizon, degrees")
    r.add_argument("--contour-interval", type=float, default=None, help="minor contour interval in metres")
    r.add_argument("--exaggeration", type=float, default=None, help="vertical exaggeration multiplier (default 1.0)")
    r.add_argument("--transparent-nodata", action="store_true",
                   help="hide missing DEM cells in a transparent PNG overlay")
    r.add_argument("--no-contours", action="store_true", help="hide contour lines")
    r.add_argument("--no-furniture", action="store_true", help="hide neatline, title cartouche, north arrow and legend")
    r.add_argument("--animation", choices=("sun", "flyover"), default="sun", help="animation style for GIF/MP4")
    r.add_argument("--sweep", type=float, default=360.0, help="total sun-azimuth rotation over the loop, degrees")
    r.add_argument("--duration", type=float, default=4.0, help="loop length in seconds")
    r.add_argument("--fps", type=float, default=12.0)
    r.add_argument("--resolution", type=parse_resolution, default=(1280, 896), help="WxH, e.g. 1920x1344")
    r.add_argument("--progress", action="store_true", help="print frame progress to stderr")
    r.add_argument("--json", action="store_true", help="print a JSON report")

    s = sub.add_parser("sheet", help="render the 6-preset cartographic proof sheet")
    s.add_argument("-o", "--output", default="proof-sheet.png")
    s.add_argument("--cell-width", type=int, default=800)
    s.add_argument("--seed", type=int, default=None)

    st = sub.add_parser("studio", help="launch the local dark-mode Web UI")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--open", action="store_true", help="open the browser automatically")

    d = sub.add_parser("dem", help="export a preset's raw heightfield as .npy")
    d.add_argument("-p", "--preset", default="swiss-alps")
    d.add_argument("-o", "--output", default="dem.npy", help="output must have the .npy extension")
    d.add_argument("--seed", type=int, default=None)
    d.add_argument("--resolution", type=parse_resolution, default=(1280, 896))

    sub.add_parser("list", help="list presets")
    return parser


def render_options(args: argparse.Namespace) -> dict:
    if args.contour_interval is not None and args.contour_interval <= 0:
        raise ValueError("--contour-interval must be positive")
    if args.exaggeration is not None and args.exaggeration <= 0:
        raise ValueError("--exaggeration must be positive")
    if args.sun_altitude is not None and not 1.0 <= args.sun_altitude <= 90.0:
        raise ValueError("--sun-altitude must be between 1 and 90 degrees")
    return {
        "seed": args.seed,
        "sun_azimuth": args.sun_azimuth,
        "sun_altitude": args.sun_altitude,
        "contour_interval": args.contour_interval,
        "exaggeration": args.exaggeration,
        "show_contours": not args.no_contours,
        "furniture": not args.no_furniture,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "render":
            from reliefmap.export import render_to_file

            get_preset(args.preset)
            w, h = args.resolution

            def progress(done: int, total: int) -> None:
                print("\r" + f"reliefmap: frame {done}/{total}", end="", file=sys.stderr, flush=True)
                if done == total:
                    print(file=sys.stderr)

            report = render_to_file(
                args.output if args.output is not None else f"relief.{args.format or 'png'}",
                args.preset,
                fmt=args.format,
                width=w,
                height=h,
                duration=args.duration,
                fps=args.fps,
                animation=args.animation,
                sweep=args.sweep,
                dem=args.dem,
                transparent_nodata=args.transparent_nodata,
                progress=progress if args.progress else None,
                **render_options(args),
            )
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                if args.transparent_nodata:
                    print(f"reliefmap: {report['transparent_pixels']} transparent pixels", file=sys.stderr)
                elif "dem" in report and report["dem"]["filled_samples"]:
                    count = report["dem"]["filled_samples"]
                    print(f"reliefmap: filled {count} missing samples with the median", file=sys.stderr)
                plural = "s" if report["frames"] != 1 else ""
                timing = ""
                if "duration" in report:
                    timing = f", {report['duration']:.6g} s at {report['fps']:.6g} fps"
                print(
                    f"reliefmap: {report['preset']} -> {report['output']} "
                    f"({report['format']}, {report['frames']} frame{plural}, {report['resolution']}{timing})"
                )
            return 0
        if args.command == "sheet":
            from reliefmap.sheet import build_proof_sheet

            out = build_proof_sheet(args.output, cell_width=args.cell_width, seed=args.seed)
            print(f"reliefmap: proof sheet -> {out}")
            return 0
        if args.command == "studio":
            from reliefmap.studio import run_studio

            run_studio(host=args.host, port=args.port, open_browser=args.open)
            return 0
        if args.command == "dem":
            from pathlib import Path

            import numpy as np

            from reliefmap._output import staged_output
            from reliefmap.export import check_size
            from reliefmap.render import generate_dem

            p = get_preset(args.preset)
            w, h = args.resolution
            out = Path(args.output)
            if out.suffix.lower() != ".npy":
                raise ValueError("DEM output requires an explicit .npy extension")
            check_size(w, h, minimum=2)
            # A stream keeps NumPy from appending an unexpected second suffix.
            with staged_output(out, ".npy") as staged, staged.open("wb") as stream:
                heights = generate_dem(p, w, h, args.seed).astype(np.float32)
                np.save(stream, heights, allow_pickle=False)
            print(f"reliefmap: DEM {p.name} -> {out} ({w}x{h})")
            return 0
        if args.command == "list":
            for name in PRESET_NAMES:
                p = PRESETS[name]
                print(f"  {name:<18} {p.description}")
            return 0
    except (ValueError, OSError, EOFError, RuntimeError) as exc:
        print(f"reliefmap: error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
