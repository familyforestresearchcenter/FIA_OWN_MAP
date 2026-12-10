"""Throwaway validation raster: synthetic clustered gaps cut into known-owner forest, with truth and manifest.

Patches are plain discs (no irregular shapes). Each tile is planned independently from a halo-padded read, so a
tile's patches depend only on (seed, tile row, tile col, source pixels), never on other tiles.

Sampling: for each owner class a tile draws a Poisson number of patch slots whose expected pixel mass equals
`holdout_fraction` x that class's known-forest pixels in the tile core. Slot sizes are drawn by COUNT weight so the
pixel mass per size bin follows the requested pixel share. No slot is discarded because of a quota, so large
patches are not suppressed; the price is that a tile's held-out total is random (one large patch can exceed a small
tile's target) and is unbiased only in aggregate over many tiles.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib.resources import files
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.windows import Window, transform as window_transform
from scipy import ndimage
from scipy.spatial import cKDTree

from .collapse_forest import NODATA_VALUE, _output_profile, load_class_definitions
from .gap_sizes import SizeDistribution, load_size_distribution
from .logging import (
    PACKAGE_NAME,
    EnhancementMetricNames,
    LogDefinitions,
    StructuredLogger,
    operation_timer,
    stage_timer,
)
from .validation_common import (
    ValidationInputError,
    ValidationIntegrityError,
    ValidationOutputExistsError,
    ValidationParameterError,
    display_path,
    resolve_window,
    validate_class_raster,
    window_as_list,
)


STAGE_NAME = "make_validation_raster"
HELD_OUT_VALUE = 11
# Federal (3) and Tribal (6) are excluded: assumed fully covered by the PAD-US and tribal overlays, so never held out.
KNOWN_FOREST_VALUES = (1, 2, 4, 5)
KNOWN_INDEX = list(KNOWN_FOREST_VALUES)
BLOCKING_VALUES = (NODATA_VALUE, 7, 8, HELD_OUT_VALUE)
DEFAULT_TILE_SIZE = 2048
DEFAULT_MAX_PATCH_AREA_PX = 200_000
DEFAULT_BUFFER_PX = 30
DEFAULT_HOLDOUT_FRACTION = 0.01
DEFAULT_PLACEMENT_TRIES = 20
DEFAULT_MIN_FILL_RATIO = 0.8
# Extra separation so patches of neighbouring tiles (each kept 1 px inside its own core) and patches within a
# tile never touch, even diagonally: required centre distance > r1 + r2 + 2.
PATCH_GAP_PX = 2
VERIFY_TARGET_PIXELS = 8_000_000
DICTIONARY_HEADER = ("Class_Value", "Map_Class", "Color")
# Columns of the per-size-bin tally. Rejections are counted per placement try; a slot may retry at new centres.
SAMPLED, ACCEPTED, REJECTED_EDGE, REJECTED_BUFFER, REJECTED_OVERLAP = range(5)
TALLY_COLUMNS = 5

KNOWN_LUT = np.zeros(256, dtype=bool)
KNOWN_LUT[list(KNOWN_FOREST_VALUES)] = True
BLOCKING_LUT = np.zeros(256, dtype=bool)
BLOCKING_LUT[list(BLOCKING_VALUES)] = True


@dataclass(frozen=True, slots=True)
class HoldoutParameters:
    seed: int
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION
    max_patch_area_px: int = DEFAULT_MAX_PATCH_AREA_PX
    buffer_px: int = DEFAULT_BUFFER_PX
    tile_size: int = DEFAULT_TILE_SIZE
    placement_tries: int = DEFAULT_PLACEMENT_TRIES
    min_fill_ratio: float = DEFAULT_MIN_FILL_RATIO

    def validate(self) -> None:
        problems = []
        if self.seed < 0:
            problems.append("seed must be >= 0")
        if not 0 < self.holdout_fraction <= 1:
            problems.append("holdout_fraction must be in (0, 1]")
        if self.max_patch_area_px < 1:
            problems.append("max_patch_area_px must be >= 1")
        if self.buffer_px < 0:
            problems.append("buffer_px must be >= 0")
        if self.tile_size < 1:
            problems.append("tile_size must be >= 1")
        if self.placement_tries < 1:
            problems.append("placement_tries must be >= 1")
        if not 0 <= self.min_fill_ratio <= 1:
            problems.append("min_fill_ratio must be in [0, 1]")
        if problems:
            raise ValidationParameterError("; ".join(problems), {"problems": problems})

    @property
    def halo_px(self) -> int:
        """Halo wide enough that every blocking pixel able to affect a patch in the core is read."""
        return math.ceil(math.sqrt(self.max_patch_area_px / math.pi)) + self.buffer_px + 2


@dataclass(frozen=True, slots=True)
class _Patch:
    """A placed patch in window coordinates."""

    tile_row: int
    tile_col: int
    center_row: int
    center_col: int
    size_bin: int
    target_area_px: int
    radius_px: float
    disc_area_px: int
    held_out_px: int


@dataclass(slots=True)
class _TileTotals:
    """Sums over all tiles."""

    patches: list[_Patch]
    known_counts: np.ndarray
    held_counts: np.ndarray
    tally: np.ndarray
    tile_target_and_held: list[tuple[float, int]]


def write_validation_dictionary(path: Path) -> Path:
    """Write the collapsed classes plus the held-out class (value 11)."""
    resource = Path(str(files("ownership_interpolated_enhancement").joinpath("package_data", "validation_classes.json")))
    extra = json.loads(resource.read_text(encoding="utf-8"))["classes"]
    rows = [(d.value, d.name, d.color) for d in load_class_definitions()]
    rows.extend((int(item["value"]), str(item["name"]), str(item["color"])) for item in extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(DICTIONARY_HEADER)
        writer.writerows(rows)
    return path


def make_validation_raster(
    collapsed_path: Path,
    out_raster: Path,
    out_truth: Path,
    out_manifest: Path,
    logger: StructuredLogger,
    *,
    seed: int,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    window: tuple[int, int, int, int] | None = None,
    size_distribution: SizeDistribution | Path | None = None,
    max_patch_area_px: int = DEFAULT_MAX_PATCH_AREA_PX,
    buffer_px: int = DEFAULT_BUFFER_PX,
    tile_size: int = DEFAULT_TILE_SIZE,
    placement_tries: int = DEFAULT_PLACEMENT_TRIES,
    min_fill_ratio: float = DEFAULT_MIN_FILL_RATIO,
    overwrite: bool = False,
    dictionary_path: Path | None = None,
    progress_every_n_tiles: int = 50,
) -> dict[str, Any]:
    """Create the validation raster, truth raster, and manifest; return the manifest.

    All outputs are written to .partial files, verified (the manifest from its written JSON), and only then moved
    into place. The manifest is evaluator-side: it records where the truth is, so keep it away from interpolators.
    """
    collapsed_path, out_raster, out_truth, out_manifest = (
        Path(p) for p in (collapsed_path, out_raster, out_truth, out_manifest)
    )
    dictionary_path = Path(dictionary_path) if dictionary_path else out_raster.with_name(f"{out_raster.stem}_dictionary.csv")
    params = HoldoutParameters(
        seed=seed,
        holdout_fraction=holdout_fraction,
        max_patch_area_px=max_patch_area_px,
        buffer_px=buffer_px,
        tile_size=tile_size,
        placement_tries=placement_tries,
        min_fill_ratio=min_fill_ratio,
    )
    finals = {"raster": out_raster, "truth": out_truth, "manifest": out_manifest}
    partials = {name: path.with_name(f"{path.name}.partial") for name, path in finals.items()}
    with stage_timer(
        logger,
        STAGE_NAME,
        details={
            "input_path": display_path(collapsed_path),
            "output_path": display_path(out_raster),
            "seed": seed,
            "holdout_fraction": holdout_fraction,
            "window": window,
            "overwrite": overwrite,
        },
        default_failure=LogDefinitions.VALIDATION_STAGE_FAILED,
    ):
        params.validate()
        _check_paths(collapsed_path, [*finals.values(), dictionary_path], overwrite=overwrite)
        distribution = (
            size_distribution if isinstance(size_distribution, SizeDistribution) else load_size_distribution(size_distribution)
        )
        distribution.requested_pixel_shares(params.max_patch_area_px)  # fail early if the cap excludes every bin
        created: list[Path] = []
        try:
            for path in finals.values():
                path.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(collapsed_path) as source:
                validate_class_raster(source, collapsed_path)
                area = resolve_window(source, window)
                out_transform = window_transform(area, source.transform)
                profile = _output_profile(source, int(area.width), int(area.height), out_transform)
                crs = source.crs
                with operation_timer(logger, STAGE_NAME, "write_tiles"):
                    totals = _write_tiles(
                        source, area, profile, partials["raster"], partials["truth"], params, distribution, logger,
                        progress_every_n_tiles,
                    )
            if int(totals.known_counts.sum()) == 0:
                raise ValidationInputError("Window contains no known-owner forest (classes 1, 2, 4, 5) to hold out.")
            manifest = _build_manifest(collapsed_path, area, out_transform, crs, params, distribution, totals)
            partials["manifest"].write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
            written = json.loads(partials["manifest"].read_text(encoding="utf-8"))
            with operation_timer(logger, STAGE_NAME, "verify_outputs"):
                verify_validation_outputs(collapsed_path, partials["raster"], partials["truth"], area, written)
            for name, final_path in finals.items():
                os.replace(partials[name], final_path)
                created.append(final_path)
            with operation_timer(logger, STAGE_NAME, "write_dictionary"):
                created.append(dictionary_path)
                write_validation_dictionary(dictionary_path)
        except Exception:
            removed = [path for path in (*partials.values(), *created) if path.exists()]
            for path in removed:
                path.unlink()
            if removed:
                logger.emit(
                    LogDefinitions.VALIDATION_PARTIAL_OUTPUT_REMOVED,
                    stage_name=STAGE_NAME,
                    source_package=PACKAGE_NAME,
                    details={"removed_paths": [display_path(path) for path in removed]},
                )
            raise
        _log_results(logger, written, params)
    return written


def _check_paths(collapsed_path: Path, outputs: list[Path], *, overwrite: bool) -> None:
    if not collapsed_path.is_file():
        raise ValidationInputError(
            f"Collapsed raster does not exist: {display_path(collapsed_path)}", {"input_path": display_path(collapsed_path)}
        )
    resolved = [path.resolve() for path in outputs]
    if collapsed_path.resolve() in resolved:
        raise ValidationInputError("Output path must differ from the collapsed input raster.")
    if len(set(resolved)) != len(resolved):
        raise ValidationInputError("Output paths must be distinct.")
    if not overwrite:
        existing = [display_path(path) for path in outputs if path.exists()]
        if existing:
            raise ValidationOutputExistsError(
                f"Output already exists; pass overwrite to replace: {existing[0]}", {"existing_paths": existing}
            )


def _read_padded(source: Any, area: Window, row: int, col: int, height: int, width: int, halo: int) -> np.ndarray:
    """Read a core tile plus halo in window coordinates; pixels outside the window are nodata."""
    area_height, area_width = int(area.height), int(area.width)
    block = np.zeros((height + 2 * halo, width + 2 * halo), dtype=np.uint8)
    top, bottom = max(row - halo, 0), min(row + height + halo, area_height)
    left, right = max(col - halo, 0), min(col + width + halo, area_width)
    data = source.read(
        1, window=Window(int(area.col_off) + left, int(area.row_off) + top, right - left, bottom - top)
    )
    block[top - (row - halo) : bottom - (row - halo), left - (col - halo) : right - (col - halo)] = data
    return block


def _place_patches(
    block: np.ndarray,
    halo: int,
    origin: tuple[int, int],
    params: HoldoutParameters,
    distribution: SizeDistribution,
    rng: np.random.Generator,
    tile_index: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, list[_Patch], np.ndarray]:
    """Plan and paint one tile.

    Returns (validation core, truth core, patches in window coordinates, per-size-bin tally). `origin` is the
    core's (row, col) offset in the window.
    """
    height, width = block.shape[0] - 2 * halo, block.shape[1] - 2 * halo
    core = block[halo : halo + height, halo : halo + width]
    out_core, truth_core = core.copy(), np.zeros_like(core)
    patches: list[_Patch] = []
    tally = np.zeros((distribution.bin_count, TALLY_COLUMNS), dtype=np.int64)
    counts = np.bincount(core.ravel(), minlength=256)
    # Per-owner-class slots: expected pixel mass = holdout_fraction x the class's known-forest pixels in the core.
    expected_pixels = params.holdout_fraction * counts[KNOWN_INDEX].astype(np.float64)
    mean_area = distribution.mean_patch_area(params.max_patch_area_px)
    slots_per_class = rng.poisson(expected_pixels / mean_area)
    slot_count = int(slots_per_class.sum())
    if slot_count == 0:
        return out_core, truth_core, patches, tally
    owners = np.repeat(np.arange(len(KNOWN_INDEX)), slots_per_class)
    bins, areas = distribution.sample_patch_sizes(rng, slot_count, params.max_patch_area_px)
    order = np.argsort(-areas, kind="stable")  # place large patches first so they are not crowded out
    blocked = BLOCKING_LUT[block]
    distance = ndimage.distance_transform_edt(~blocked) if blocked.any() else None
    pools = [np.flatnonzero(core == value) for value in KNOWN_FOREST_VALUES]
    centers = np.empty((slot_count, 2), dtype=np.float64)
    radii = np.empty(slot_count, dtype=np.float64)
    for slot in order:
        pool, bin_index, area = pools[owners[slot]], int(bins[slot]), int(areas[slot])
        tally[bin_index, SAMPLED] += 1
        radius_squared = area / math.pi
        radius = math.sqrt(radius_squared)
        extent = math.ceil(radius)
        for _ in range(params.placement_tries):
            row, col = divmod(int(pool[rng.integers(len(pool))]), width)
            if row - extent - 1 < 0 or row + extent + 1 > height - 1 or col - extent - 1 < 0 or col + extent + 1 > width - 1:
                tally[bin_index, REJECTED_EDGE] += 1
                continue
            if distance is not None and distance[halo + row, halo + col] <= radius + params.buffer_px:
                tally[bin_index, REJECTED_BUFFER] += 1
                continue
            placed = len(patches)
            if placed:
                squared = (centers[:placed, 0] - row) ** 2 + (centers[:placed, 1] - col) ** 2
                if (squared <= (radii[:placed] + radius + PATCH_GAP_PX) ** 2).any():
                    tally[bin_index, REJECTED_OVERLAP] += 1
                    continue
            rows, cols = slice(row - extent, row + extent + 1), slice(col - extent, col + extent + 1)
            offsets = np.arange(-extent, extent + 1)
            disc = (offsets[:, None] ** 2 + offsets[None, :] ** 2) <= radius_squared
            original = core[rows, cols]
            held = disc & KNOWN_LUT[original]
            truth_core[rows, cols][held] = original[held]
            out_core[rows, cols][held] = HELD_OUT_VALUE
            centers[placed] = (row, col)
            radii[placed] = radius
            patches.append(
                _Patch(
                    tile_index[0], tile_index[1], origin[0] + row, origin[1] + col, bin_index, area, radius,
                    int(disc.sum()), int(held.sum()),
                )
            )
            tally[bin_index, ACCEPTED] += 1
            break
    return out_core, truth_core, patches, tally


def _write_tiles(
    source: Any,
    area: Window,
    profile: dict[str, Any],
    raster_partial: Path,
    truth_partial: Path,
    params: HoldoutParameters,
    distribution: SizeDistribution,
    logger: StructuredLogger,
    progress_every_n_tiles: int,
) -> _TileTotals:
    area_height, area_width = int(area.height), int(area.width)
    halo = params.halo_px
    totals = _TileTotals(
        patches=[],
        known_counts=np.zeros(len(KNOWN_INDEX), dtype=np.int64),
        held_counts=np.zeros(len(KNOWN_INDEX), dtype=np.int64),
        tally=np.zeros((distribution.bin_count, TALLY_COLUMNS), dtype=np.int64),
        tile_target_and_held=[],
    )
    raster_partial.unlink(missing_ok=True)
    truth_partial.unlink(missing_ok=True)
    with rasterio.open(raster_partial, "w", **profile) as raster, rasterio.open(truth_partial, "w", **profile) as truth:
        for tile_row, row in enumerate(range(0, area_height, params.tile_size)):
            height = min(params.tile_size, area_height - row)
            for tile_col, col in enumerate(range(0, area_width, params.tile_size)):
                width = min(params.tile_size, area_width - col)
                block = _read_padded(source, area, row, col, height, width, halo)
                if (block == HELD_OUT_VALUE).any():
                    raise ValidationInputError(
                        f"Source already contains reserved class {HELD_OUT_VALUE}; use the collapsed raster as input.",
                        {"tile_row": tile_row, "tile_col": tile_col},
                    )
                rng = np.random.default_rng([params.seed, tile_row, tile_col])
                out_core, truth_core, tile_patches, tile_tally = _place_patches(
                    block, halo, (row, col), params, distribution, rng, (tile_row, tile_col)
                )
                tile_known = np.bincount(block[halo : halo + height, halo : halo + width].ravel(), minlength=256)[KNOWN_INDEX]
                tile_held = np.bincount(truth_core.ravel(), minlength=256)[KNOWN_INDEX]
                totals.known_counts += tile_known
                totals.held_counts += tile_held
                totals.tally += tile_tally
                totals.patches.extend(tile_patches)
                totals.tile_target_and_held.append((params.holdout_fraction * float(tile_known.sum()), int(tile_held.sum())))
                target = Window(col, row, width, height)
                raster.write(out_core, 1, window=target)
                truth.write(truth_core, 1, window=target)
                if progress_every_n_tiles > 0 and len(totals.tile_target_and_held) % progress_every_n_tiles == 0:
                    logger.emit(
                        LogDefinitions.VALIDATION_PROGRESS,
                        stage_name=STAGE_NAME,
                        source_package=PACKAGE_NAME,
                        details={
                            "tile_count": len(totals.tile_target_and_held),
                            "patch_count": len(totals.patches),
                        },
                    )
    return totals


def _patch_record(index: int, patch: _Patch, transform: Any) -> dict[str, Any]:
    x, y = transform * (patch.center_col + 0.5, patch.center_row + 0.5)
    return {
        "patch_id": index,
        "tile_row": patch.tile_row,
        "tile_col": patch.tile_col,
        "center_row": patch.center_row,
        "center_col": patch.center_col,
        "center_x": float(x),
        "center_y": float(y),
        "size_bin": patch.size_bin,
        "target_area_px": patch.target_area_px,
        "radius_px": patch.radius_px,
        "area_px": patch.disc_area_px,
        "held_out_px": patch.held_out_px,
    }


def _sampling_summary(
    params: HoldoutParameters, distribution: SizeDistribution, totals: _TileTotals
) -> dict[str, Any]:
    requested = distribution.requested_pixel_shares(params.max_patch_area_px)
    held_by_bin = np.zeros(distribution.bin_count)
    target_by_bin = np.zeros(distribution.bin_count)
    for patch in totals.patches:
        held_by_bin[patch.size_bin] += patch.held_out_px
        target_by_bin[patch.size_bin] += patch.target_area_px
    bins = []
    for index in range(distribution.bin_count):
        sampled, accepted, edge, buffer, overlap = (int(v) for v in totals.tally[index])
        bins.append(
            {
                "min_px": int(distribution.min_px[index]),
                "max_px": int(distribution.max_px[index]),
                "requested_pixel_share": float(requested[index]),
                "achieved_pixel_share": float(held_by_bin[index] / held_by_bin.sum()) if held_by_bin.sum() else 0.0,
                "achieved_target_area_share": float(target_by_bin[index] / target_by_bin.sum()) if target_by_bin.sum() else 0.0,
                "sampled": sampled,
                "accepted": accepted,
                "unplaced": sampled - accepted,
                "rejected_edge": edge,
                "rejected_buffer": buffer,
                "rejected_overlap": overlap,
            }
        )
    ratios = [held / target for target, held in totals.tile_target_and_held if target >= 1]
    return {
        "rejection_counting": "per placement try (a slot retries at new centres up to placement_tries); no quota rejection exists",
        "bins": bins,
        "tile_overshoot": {
            "tiles_with_target": len(ratios),
            "max_held_to_target_ratio": float(max(ratios)) if ratios else 0.0,
            "tiles_over_2x_target": int(sum(r > 2 for r in ratios)),
            "max_patch_area_px": params.max_patch_area_px,
        },
    }


def _build_manifest(
    collapsed_path: Path,
    area: Window,
    transform: Any,
    crs: Any,
    params: HoldoutParameters,
    distribution: SizeDistribution,
    totals: _TileTotals,
) -> dict[str, Any]:
    """Manifest dict. Per-patch class composition is deliberately omitted; only class totals are recorded."""
    known_total, held_total = int(totals.known_counts.sum()), int(totals.held_counts.sum())
    achieved = held_total / known_total if known_total else 0.0
    return {
        "schema_version": "2",
        "evaluator_side_only": True,
        "seed": params.seed,
        "parameters": {
            "holdout_fraction": params.holdout_fraction,
            "max_patch_area_px": params.max_patch_area_px,
            "buffer_px": params.buffer_px,
            "tile_size": params.tile_size,
            "placement_tries": params.placement_tries,
            "min_fill_ratio": params.min_fill_ratio,
            "patch_shape": "disc",
            "held_out_class_value": HELD_OUT_VALUE,
        },
        "source": display_path(collapsed_path),
        "window": window_as_list(area),
        "crs": str(crs) if crs else None,
        "output_transform": list(transform)[:6],
        "tile_count": len(totals.tile_target_and_held),
        "size_distribution": {"source": distribution.source, "bins": distribution.bins()},
        "patch_count": len(totals.patches),
        "known_forest_pixels_by_class": {str(v): int(c) for v, c in zip(KNOWN_FOREST_VALUES, totals.known_counts)},
        "held_out_pixels_by_class": {str(v): int(c) for v, c in zip(KNOWN_FOREST_VALUES, totals.held_counts)},
        "holdout_rate_by_class": {
            str(v): (float(h / k) if k else 0.0) for v, h, k in zip(KNOWN_FOREST_VALUES, totals.held_counts, totals.known_counts)
        },
        "held_out_pixels": held_total,
        "target_holdout_fraction": params.holdout_fraction,
        "achieved_holdout_fraction": float(achieved),
        "is_underfilled": bool(known_total and achieved < params.min_fill_ratio * params.holdout_fraction),
        "sampling": _sampling_summary(params, distribution, totals),
        "patches": [_patch_record(index, patch, transform) for index, patch in enumerate(totals.patches, start=1)],
    }


def verify_validation_outputs(
    source_path: Path,
    raster_path: Path,
    truth_path: Path,
    area: Window,
    manifest: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Raise ValidationIntegrityError unless outputs differ from the source exactly at truth-marked pixels.

    Also cross-checks the manifest (as read from its JSON) against the rasters. Returns (held-out counts,
    known-forest counts) for classes 1, 2, 4, 5, measured from the rasters.
    """
    held_counts = np.zeros(len(KNOWN_INDEX), dtype=np.int64)
    known_counts = np.zeros(len(KNOWN_INDEX), dtype=np.int64)
    width, height = int(area.width), int(area.height)
    with rasterio.open(source_path) as source, rasterio.open(raster_path) as raster, rasterio.open(truth_path) as truth:
        expected_transform = window_transform(area, source.transform)
        for name, dataset in (("validation", raster), ("truth", truth)):
            if (
                dataset.dtypes[0] != "uint8"
                or dataset.nodata != NODATA_VALUE
                or (dataset.width, dataset.height) != (width, height)
                or dataset.transform != expected_transform
                or dataset.crs != source.crs
            ):
                raise ValidationIntegrityError(f"{name} raster grid, dtype, or nodata differs from the source window.")
        rows_per_strip = max(1, VERIFY_TARGET_PIXELS // width)
        for row in range(0, height, rows_per_strip):
            rows = min(rows_per_strip, height - row)
            source_block = source.read(1, window=Window(area.col_off, area.row_off + row, width, rows))
            output_block = raster.read(1, window=Window(0, row, width, rows))
            truth_block = truth.read(1, window=Window(0, row, width, rows))
            is_held = truth_block != 0
            problems = []
            if not np.array_equal(source_block != output_block, is_held):
                problems.append("pixels differing from the source are not exactly the truth-marked pixels")
            if (output_block[is_held] != HELD_OUT_VALUE).any():
                problems.append("a held-out pixel is not class 11 in the validation raster")
            if (output_block[~is_held] == HELD_OUT_VALUE).any():
                problems.append("class 11 appears outside truth-marked pixels")
            if not KNOWN_LUT[source_block[is_held]].all():
                problems.append("a held-out pixel was not known-owner forest in the source")
            if not np.array_equal(truth_block[is_held], source_block[is_held]):
                problems.append("truth does not match the source class at held-out pixels")
            if problems:
                raise ValidationIntegrityError(
                    f"Integrity check failed: {problems[0]}", {"problems": problems, "row_off": row}
                )
            held_counts += np.bincount(truth_block[is_held], minlength=256)[KNOWN_INDEX]
            known_counts += np.bincount(source_block.ravel(), minlength=256)[KNOWN_INDEX]
    _verify_manifest(manifest, held_counts, known_counts, area)
    return held_counts, known_counts


def _verify_manifest(manifest: dict[str, Any], held_counts: np.ndarray, known_counts: np.ndarray, area: Window) -> None:
    for key, expected in (("held_out_pixels_by_class", held_counts), ("known_forest_pixels_by_class", known_counts)):
        got = np.array([manifest[key][str(v)] for v in KNOWN_FOREST_VALUES], dtype=np.int64)
        if not np.array_equal(got, expected):
            raise ValidationIntegrityError(
                f"Manifest {key} differs from the rasters.", {"manifest": got.tolist(), "rasters": expected.tolist()}
            )
    records = manifest["patches"]
    if manifest["held_out_pixels"] != int(held_counts.sum()) or sum(r["held_out_px"] for r in records) != int(held_counts.sum()):
        raise ValidationIntegrityError("Manifest held-out pixel totals differ from the truth raster.")
    if any(not 1 <= r["held_out_px"] <= r["area_px"] for r in records):
        raise ValidationIntegrityError("A manifest patch has an impossible held-out pixel count.")
    if not records:
        return
    centers = np.array([[r["center_row"], r["center_col"]] for r in records], dtype=np.float64)
    radii = np.array([r["radius_px"] for r in records], dtype=np.float64)
    if (
        (centers[:, 0] < 0).any()
        or (centers[:, 1] < 0).any()
        or (centers[:, 0] >= area.height).any()
        or (centers[:, 1] >= area.width).any()
    ):
        raise ValidationIntegrityError("A patch centre lies outside the output window.")
    pairs = cKDTree(centers).query_pairs(r=2 * float(radii.max()) + PATCH_GAP_PX, output_type="ndarray")
    if pairs.size:
        distances = np.hypot(*(centers[pairs[:, 0]] - centers[pairs[:, 1]]).T)
        touching = distances <= radii[pairs[:, 0]] + radii[pairs[:, 1]] + PATCH_GAP_PX
        if touching.any():
            first = pairs[int(np.flatnonzero(touching)[0])]
            raise ValidationIntegrityError(
                "Two patches overlap or touch.",
                {"patch_ids": [records[int(first[0])]["patch_id"], records[int(first[1])]["patch_id"]]},
            )


def _log_results(logger: StructuredLogger, manifest: dict[str, Any], params: HoldoutParameters) -> None:
    names = {d.value: d.name for d in load_class_definitions()}
    metrics = (
        (EnhancementMetricNames.PATCH_COUNT, manifest["patch_count"], "patches"),
        (EnhancementMetricNames.HELD_OUT_PIXEL_COUNT, manifest["held_out_pixels"], "pixels"),
        (EnhancementMetricNames.HOLDOUT_FRACTION, manifest["achieved_holdout_fraction"], "fraction"),
        (EnhancementMetricNames.TILE_COUNT, manifest["tile_count"], "tiles"),
        (
            EnhancementMetricNames.CLASS_DISTRIBUTION,
            {names[int(v)]: c for v, c in manifest["held_out_pixels_by_class"].items()},
            "pixels",
        ),
    )
    for name, value, unit in metrics:
        logger.metric(STAGE_NAME, name, value, unit=unit, source_package=PACKAGE_NAME)
    if manifest["is_underfilled"]:
        logger.emit(
            LogDefinitions.VALIDATION_UNDERFILLED,
            stage_name=STAGE_NAME,
            source_package=PACKAGE_NAME,
            details={
                "target_holdout_fraction": params.holdout_fraction,
                "achieved_holdout_fraction": manifest["achieved_holdout_fraction"],
                "min_fill_ratio": params.min_fill_ratio,
            },
        )
