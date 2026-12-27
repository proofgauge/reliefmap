"""Read one north-up elevation band, in metres, without guessing from the terrain."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ElevationGrid:
    values: np.ndarray
    filled: int
    bounds: tuple[float, float]
    missing: np.ndarray | None = None


def read_grid(source: str | Path | np.ndarray) -> ElevationGrid:
    """Apply the same shape, numeric and missing-sample rules to every input."""
    nodata = None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"DEM not found: {path}")
        if not path.is_file():
            raise ValueError(f"DEM input must be a regular file: {path}")
        suffix = path.suffix.lower()
        if suffix == ".npy":
            with path.open("rb") as stream:
                if stream.read(6) != b"\x93NUMPY":
                    raise ValueError("expected a NumPy .npy file")
                stream.seek(0)
                raw = np.load(stream, allow_pickle=False)
        elif suffix in (".asc", ".txt", ".grd"):
            raw, nodata = _read_ascii_grid(path)
        elif suffix in (".tif", ".tiff"):
            raw, nodata = _read_tiff(path)
        else:
            raise ValueError(f"unsupported DEM format {suffix!r}; use .npy, .asc or .tif")
    else:
        raw = np.asanyarray(source)

    if raw.ndim != 2 or min(raw.shape) < 2:
        raise ValueError("DEM must be a 2-D array of at least 2x2 samples")
    if raw.dtype.kind not in "iuf":
        raise ValueError("DEM must contain real numeric elevations")
    # Work on a snapshot so a later edit to the input cannot alter an animation.
    values = np.array(raw, dtype=np.float64, copy=True)
    bad = ~np.isfinite(values)
    if np.ma.isMaskedArray(raw):
        bad |= np.ma.getmaskarray(raw)
    if nodata is not None:
        bad |= values == nodata
    filled = int(bad.sum())
    if filled == values.size:
        raise ValueError("DEM contains no valid elevation samples")
    if filled:
        values[bad] = np.median(values[~bad])
    return ElevationGrid(values, filled, (float(values.min()), float(values.max())), bad if filled else None)


def load_dem(path: str | Path) -> np.ndarray:
    """Read a NumPy, ESRI ASCII or single-band TIFF grid. Return finite float64 metres."""
    return read_grid(path).values


def _read_tiff(path: Path) -> tuple[np.ndarray, float | None]:
    with Image.open(path, formats=["TIFF"]) as image:
        if image.mode not in {"L", "I", "F", "I;16", "I;16B", "I;16L"}:
            raise ValueError("expected a single numeric TIFF band, not a colour image")
        if image.tag_v2.get(274, 1) != 1:
            raise ValueError("convert the TIFF to top-left orientation before rendering")
        if image.tag_v2.get(262, 1) != 1:
            raise ValueError("expected a grayscale TIFF with unmodified sample values")
        tag = image.tag_v2.get(42113)  # GDAL_NODATA
        # Pillow decodes both signed and unsigned 32-bit TIFF samples in
        # signed I mode. Honor SampleFormat (unsigned by default) before
        # comparing a GDAL marker such as UINT32_MAX or computing the range.
        bits = image.tag_v2.get(258)
        sample_format = image.tag_v2.get(339, (1,))
        raw = np.asarray(image)
        if bits in (32, (32,)) and sample_format in (1, (1,)) and raw.dtype.kind == "i":
            raw = raw.astype(np.uint32)
        if tag is None:
            return raw, None
        try:
            nodata = float(tag)
            if raw.dtype.kind == "f":
                # A decimal marker often rounds when stored in a float32 band.
                with np.errstate(over="ignore"):
                    nodata = float(raw.dtype.type(nodata))
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid TIFF GDAL_NODATA value") from exc
    return raw, nodata


def _read_ascii_grid(path: Path) -> tuple[np.ndarray, float]:
    fields = {
        "ncols",
        "nrows",
        "xllcorner",
        "yllcorner",
        "xllcenter",
        "yllcenter",
        "cellsize",
        "nodata_value",
    }
    header: dict[str, float] = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            key = parts[0].lower()
            if key not in fields:
                break
            if len(parts) != 2 or key in header:
                raise ValueError(f"invalid or duplicate ASCII grid field {key}")
            header[key] = float(parts[1])
        else:
            raise ValueError("ASCII grid contains no elevation samples")
        for key in ("ncols", "nrows"):
            if key not in header or not header[key].is_integer() or header[key] < 2:
                raise ValueError(f"ASCII grid {key} must be an integer >= 2")
        cell = header.get("cellsize", 1.0)
        if not np.isfinite(cell) or cell <= 0:
            raise ValueError("ASCII grid cellsize must be positive and finite")
        ncols, nrows = int(header["ncols"]), int(header["nrows"])
        # ESRI rows are defined by ncols. An input line can wrap partway through a row.
        tokens = (token for row in chain((line,), stream) for token in row.split())
        values = np.fromiter(map(float, tokens), dtype=np.float64)
    if values.size != ncols * nrows:
        raise ValueError(f"ASCII grid expected {ncols * nrows} values, found {values.size}")
    return values.reshape(nrows, ncols), header.get("nodata_value", -9999.0)
