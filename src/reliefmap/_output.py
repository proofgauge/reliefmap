"""Publish a single export only after its writer finishes successfully."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def check_output(output: Path, source: Path | None = None) -> None:
    if source is not None and not source.is_file():
        raise FileNotFoundError(f"DEM input must be an existing regular file: {source}")
    # A missing parent can make exists() false even for new/../source.npy.
    # Resolve the parent separately to keep a dangling final symlink visible.
    target = output.parent.resolve() / output.name
    if target.is_symlink():
        raise ValueError(f"refusing to overwrite an output symlink: {output}")
    if target.exists():
        if not target.is_file():
            raise ValueError(f"output must be a regular file: {output}")
        if source is not None and target.samefile(source):
            raise ValueError("output must not overwrite the input DEM")


@contextmanager
def staged_output(output: Path, suffix: str, source: Path | None = None) -> Iterator[Path]:
    """Write beside the destination, including intermediate animation frames."""
    check_output(output, source)
    output.parent.mkdir(parents=True, exist_ok=True)
    check_output(output, source)
    with tempfile.TemporaryDirectory(prefix=".reliefmap-", dir=output.parent) as tmp:
        staged = Path(tmp) / f"output{suffix}"
        yield staged
        if not staged.is_file() or not staged.stat().st_size:
            raise RuntimeError("export produced no data")
        check_output(output, source)
        staged.replace(output)
