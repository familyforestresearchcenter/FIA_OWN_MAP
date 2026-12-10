"""Errors and small raster helpers shared by the gap-size measurement and validation raster stages."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rasterio.windows import Window

from .collapse_forest import NODATA_VALUE
from .logging import LogDefinition, LogDefinitions


class ValidationError(Exception):
    """Base error carrying the log definition and bounded details used by the stage boundary."""

    definition: LogDefinition = LogDefinitions.VALIDATION_STAGE_FAILED

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


class ValidationInputError(ValidationError):
    definition = LogDefinitions.VALIDATION_INPUT_INVALID


class ValidationParameterError(ValidationError):
    definition = LogDefinitions.VALIDATION_PARAMETERS_INVALID


class ValidationOutputExistsError(ValidationError):
    definition = LogDefinitions.VALIDATION_OUTPUT_EXISTS


class ValidationIntegrityError(ValidationError):
    definition = LogDefinitions.VALIDATION_INTEGRITY_FAILED


def display_path(path: Path) -> str:
    """Return a path for logs and manifests that is never absolute: cwd-relative when below cwd, else the file name."""
    path = Path(path)
    try:
        relative = os.path.relpath(path.resolve(), Path.cwd())
    except ValueError:
        return path.name
    if relative.startswith(".."):
        return path.name
    return relative


def parse_window_text(text: str) -> tuple[int, int, int, int]:
    """Parse 'col_off,row_off,width,height'; raises ValueError so argparse reports it as a usage error."""
    parts = [part.strip() for part in text.split(",")]
    try:
        values = tuple(int(part) for part in parts)
    except ValueError as error:
        raise ValueError(f"Window must be four integers col_off,row_off,width,height: {text!r}") from error
    if len(values) != 4:
        raise ValueError(f"Window must be four integers col_off,row_off,width,height: {text!r}")
    return values  # type: ignore[return-value]


def resolve_window(source: Any, window: tuple[int, int, int, int] | None) -> Window:
    """Validate a (col_off, row_off, width, height) window against the raster; None means the full raster."""
    if window is None:
        return Window(0, 0, source.width, source.height)
    col_off, row_off, width, height = (int(value) for value in window)
    if col_off < 0 or row_off < 0 or width <= 0 or height <= 0:
        raise ValidationInputError(f"Window offsets must be >= 0 and sizes > 0: {window}")
    if col_off + width > source.width or row_off + height > source.height:
        raise ValidationInputError(
            f"Window exceeds raster bounds {source.width}x{source.height}: {window}",
            {"window": list(window), "raster_size": [source.width, source.height]},
        )
    return Window(col_off, row_off, width, height)


def window_as_list(window: Window) -> list[int]:
    return [int(window.col_off), int(window.row_off), int(window.width), int(window.height)]


def validate_class_raster(source: Any, path: Path) -> None:
    problems = []
    if source.count != 1:
        problems.append(f"expected 1 band, found {source.count}")
    if source.dtypes[0] != "uint8":
        problems.append(f"expected uint8, found {source.dtypes[0]}")
    if source.nodata != NODATA_VALUE:
        problems.append(f"expected nodata {NODATA_VALUE}, found {source.nodata}")
    if problems:
        raise ValidationInputError(
            f"Raster violates the collapsed raster contract: {'; '.join(problems)}",
            {"input_path": display_path(path), "problems": problems},
        )
