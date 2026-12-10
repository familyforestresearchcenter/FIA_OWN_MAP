"""Radius-limited indicator IDW fill of unknown forest classes.

Donors are known-owner forest of the four predictable classes (1, 2, 4, 5). Federal (3) and Tribal (6) are assumed
fully mapped by the PAD-US and tribal overlays, so they are never donors or predictions and are left unchanged. Targets
are the unknown classes (7, 8) and the synthetic held-out
gap (11). Non Forest, Water, Federal, Tribal and nodata neither donate nor block. Each target takes the donor class with the
largest summed 1/distance**power weight within max_distance_px; a target with no donor in range is left unchanged.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.signal import fftconvolve

from .collapse_forest import NODATA_VALUE, _output_profile
from .logging import EnhancementMetricNames, LogDefinitions, PACKAGE_NAME, StructuredLogger, operation_timer, stage_timer
from .validation_common import (
    ValidationInputError,
    ValidationOutputExistsError,
    ValidationParameterError,
    display_path,
    resolve_window,
    validate_class_raster,
)

DONOR_CLASSES = (1, 2, 4, 5)
TARGET_CLASSES = (7, 8, 11)
STAGE_NAME = "idw_fill"


def idw_fill_block(block: np.ndarray, power: float, max_distance_px: int) -> np.ndarray:
    """Fill target pixels of one block from donors inside it. The caller supplies a halo of max_distance_px."""
    radius = int(max_distance_px)
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    distance = np.hypot(axis[:, None], axis[None, :])
    in_range = (distance > 0) & (distance <= radius)
    kernel = np.zeros_like(distance)
    kernel[in_range] = distance[in_range] ** -power

    donor_any = np.isin(block, DONOR_CLASSES).astype(np.float64)
    # The donor count is an integer, so rounding it gives an exact "has a donor in range" test free of FFT noise.
    has_donor = np.rint(fftconvolve(donor_any, in_range.astype(np.float64), mode="same")) >= 1

    weights = np.stack(
        [np.clip(fftconvolve((block == value).astype(np.float64), kernel, mode="same"), 0.0, None) for value in DONOR_CLASSES]
    )
    # Rounding removes FFT noise so exact ties resolve to the lowest class.
    winner = np.asarray(DONOR_CLASSES, dtype=np.uint8)[np.round(weights, 9).argmax(axis=0)]
    fill = np.isin(block, TARGET_CLASSES) & has_donor
    return np.where(fill, winner, block)


def fill_unknown_forest(
    input_path: Path,
    output_path: Path,
    logger: StructuredLogger,
    *,
    power: float = 2.0,
    max_distance_px: int = 500,
    tile_size: int = 1024,
    window: tuple[int, int, int, int] | None = None,
    overwrite: bool = False,
    workers: int = 1,
) -> dict[str, int]:
    """Write the filled raster and return target, filled and unfilled pixel counts."""
    if power <= 0 or max_distance_px < 1 or tile_size < 1 or workers < 1:
        raise ValidationParameterError(
            "power must be > 0 and max_distance_px, tile_size and workers >= 1",
            {"power": power, "max_distance_px": max_distance_px, "tile_size": tile_size, "workers": workers},
        )
    if not input_path.is_file():
        raise ValidationInputError(f"Input raster not found: {display_path(input_path)}")
    if output_path.resolve() == input_path.resolve():
        raise ValidationInputError("Output path must differ from the input path")
    if output_path.exists() and not overwrite:
        raise ValidationOutputExistsError(f"Output exists, pass overwrite: {display_path(output_path)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(output_path.name + ".partial")
    counts = {"target_pixels": 0, "filled_pixels": 0, "unfilled_pixels": 0, "tiles": 0, "empty_tiles": 0}
    details = {"input": display_path(input_path), "power": power, "max_distance_px": max_distance_px}
    with stage_timer(logger, STAGE_NAME, details=details, default_failure=LogDefinitions.IDW_STAGE_FAILED):
        try:
            with rasterio.open(input_path) as source:
                validate_class_raster(source, input_path)
                area = resolve_window(source, window)
                transform = source.window_transform(area)
                profile = _output_profile(source, int(area.width), int(area.height), transform)
                with operation_timer(logger, STAGE_NAME, "fill_tiles"):
                    cores = [
                        Window(col, row, min(tile_size, area.width - col), min(tile_size, area.height - row))
                        for row in range(0, int(area.height), tile_size)
                        for col in range(0, int(area.width), tile_size)
                    ]
                    with rasterio.open(partial_path, "w", **profile) as destination:
                        if workers == 1:
                            for core in cores:
                                _write_tile(destination, _compute_tile(source, area, core, power, max_distance_px), counts)
                        else:
                            with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(input_path,)) as pool:
                                jobs = ((area, core, power, max_distance_px) for core in cores)
                                for result in pool.map(_worker_tile, jobs):
                                    _write_tile(destination, result, counts)
            partial_path.replace(output_path)
        except Exception:
            partial_path.unlink(missing_ok=True)
            raise
        details.update(counts)
    logger.metric(
        STAGE_NAME, EnhancementMetricNames.TILE_COUNT, counts["tiles"], unit="tiles", source_package=PACKAGE_NAME
    )
    return counts


def _compute_tile(
    source: Any, area: Window, core: Window, power: float, max_distance_px: int
) -> tuple[Window, np.ndarray, int, int]:
    """Return the core window, its filled pixels, the target count and the number of targets filled."""
    halo = max_distance_px
    # The halo reads real pixels outside the window, so donors beyond a window edge still count; off-raster reads are nodata.
    padded = Window(area.col_off + core.col_off - halo, area.row_off + core.row_off - halo, core.width + 2 * halo, core.height + 2 * halo)
    block = source.read(1, window=padded, boundless=True, fill_value=NODATA_VALUE)
    inner = (slice(halo, halo + int(core.height)), slice(halo, halo + int(core.width)))
    targets = int(np.isin(block[inner], TARGET_CLASSES).sum())
    if not targets:
        return core, block[inner], 0, 0
    filled = idw_fill_block(block, power, max_distance_px)[inner]
    return core, filled, targets, int((filled != block[inner]).sum())


_worker_source: Any = None


def _init_worker(input_path: Path) -> None:
    global _worker_source
    _worker_source = rasterio.open(input_path)


def _worker_tile(args: tuple[Window, Window, float, int]) -> tuple[Window, np.ndarray, int, int]:
    return _compute_tile(_worker_source, *args)


def _write_tile(destination: Any, result: tuple[Window, np.ndarray, int, int], counts: dict[str, int]) -> None:
    core, filled, targets, changed = result
    counts["tiles"] += 1
    counts["empty_tiles"] += int(targets == 0)
    counts["target_pixels"] += targets
    counts["filled_pixels"] += changed
    counts["unfilled_pixels"] += targets - changed
    destination.write(filled, 1, window=core)
