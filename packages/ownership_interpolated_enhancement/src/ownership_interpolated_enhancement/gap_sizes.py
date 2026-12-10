"""Pixel-weighted size distribution of connected unknown-forest gaps, and the sampler built on it."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from importlib.resources import files
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage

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
    ValidationOutputExistsError,
    ValidationParameterError,
    display_path,
    resolve_window,
    validate_class_raster,
    window_as_list,
)


STAGE_NAME = "measure_unknown_gap_sizes"
UNKNOWN_CLASS_VALUES = (7, 8)
DEFAULT_BAND_ROWS = 512
# Half-decade (log10-spaced) bin edges 1 .. 1e10 px; bin i covers [edges[i], edges[i + 1]).
BIN_EDGES = np.array([int(round(10 ** (step / 2))) for step in range(21)], dtype=np.int64)
LARGE_COMPONENT_PX = 10_000
STRUCTURE_8 = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True, slots=True)
class SizeDistribution:
    """Pixel-share weighted size bins; `max_px` is exclusive."""

    source: str
    min_px: np.ndarray
    max_px: np.ndarray
    pixel_share: np.ndarray

    def bins(self) -> list[dict[str, Any]]:
        return [
            {"min_px": int(lo), "max_px": int(hi), "pixel_share": float(share)}
            for lo, hi, share in zip(self.min_px, self.max_px, self.pixel_share)
        ]

    @property
    def bin_count(self) -> int:
        return len(self.min_px)

    def _effective_max_px(self, max_area_px: int) -> np.ndarray:
        return np.minimum(self.max_px, max_area_px + 1)

    def _usable(self, max_area_px: int) -> np.ndarray:
        usable = self.min_px <= max_area_px
        if not usable.any():
            raise ValidationParameterError(
                f"No size bin starts at or below max patch area {max_area_px}.", {"max_patch_area_px": max_area_px}
            )
        return usable

    def requested_pixel_shares(self, max_area_px: int) -> np.ndarray:
        """Pixel shares of the bins usable under the area cap, renormalized to sum to 1 (0 for excluded bins)."""
        weights = np.where(self._usable(max_area_px), self.pixel_share, 0.0)
        return weights / weights.sum()

    def mean_areas(self, max_area_px: int) -> np.ndarray:
        """Expected integer area of one draw per bin (log-uniform on [min, effective max), floored)."""
        means = np.ones(self.bin_count)
        for index, (low, high) in enumerate(zip(self.min_px, self._effective_max_px(max_area_px))):
            low, high = int(low), int(high)
            if high <= low:
                continue
            if high - low <= 5000:
                areas = np.arange(low, high, dtype=np.float64)
                means[index] = float((areas * np.log((areas + 1) / areas)).sum() / math.log(high / low))
            else:
                means[index] = (high - low) / math.log(high / low) - 0.5
        return means

    def mean_patch_area(self, max_area_px: int) -> float:
        """Mean area of one patch drawn by count; the count-weighted mean that makes pixel mass follow pixel share."""
        shares = self.requested_pixel_shares(max_area_px)
        return float(1.0 / (shares / self.mean_areas(max_area_px)).sum())

    def sample_patch_sizes(
        self, rng: np.random.Generator, count: int, max_area_px: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw `count` patches; returns (bin indices, areas in px).

        Bins are drawn by COUNT weight (pixel share / mean bin area) so that the expected pixel mass per bin equals
        its pixel share; area is then log-uniform inside the bin, truncated at the cap (a straddling bin keeps its
        full share).
        """
        shares = self.requested_pixel_shares(max_area_px)
        weights = shares / self.mean_areas(max_area_px)
        bins = rng.choice(self.bin_count, size=count, p=weights / weights.sum())
        low = self.min_px[bins]
        high = self._effective_max_px(max_area_px)[bins]
        areas = np.floor(np.exp(rng.uniform(np.log(low), np.log(high)))).astype(np.int64)
        return bins, np.clip(areas, low, high - 1)

    def sample_area(self, rng: np.random.Generator, max_area_px: int) -> int:
        return int(self.sample_patch_sizes(rng, 1, max_area_px)[1][0])


def load_size_distribution(path: Path | None = None) -> SizeDistribution:
    """Load a measured gap_size_distribution JSON, or the bundled default when `path` is None."""
    if path is None:
        resource = Path(str(files("ownership_interpolated_enhancement").joinpath("package_data", "default_gap_size_distribution.json")))
        source = "bundled_default"
    else:
        resource = Path(path)
        source = display_path(resource)
    if not resource.is_file():
        raise ValidationInputError(f"Size distribution file does not exist: {source}", {"path": source})
    try:
        payload = json.loads(resource.read_text(encoding="utf-8"))
        rows = [(int(b["min_px"]), int(b["max_px"]), float(b["pixel_share"])) for b in payload["bins"]]
    except (ValueError, KeyError, TypeError) as error:
        raise ValidationInputError(f"Size distribution file is malformed: {source}: {error}", {"path": source}) from error
    rows = [row for row in rows if row[2] > 0]
    if not rows:
        raise ValidationInputError(f"Size distribution has no bin with positive pixel share: {source}", {"path": source})
    if any(lo < 1 or hi <= lo or share < 0 for lo, hi, share in rows):
        raise ValidationInputError(f"Size distribution has an invalid bin: {source}", {"path": source})
    lows, highs, shares = (np.array(column) for column in zip(*rows))
    return SizeDistribution(
        source=source,
        min_px=lows.astype(np.int64),
        max_px=highs.astype(np.int64),
        pixel_share=shares.astype(np.float64) / shares.sum(),
    )


class _SizeTally:
    def __init__(self) -> None:
        self.component_counts = np.zeros(len(BIN_EDGES) - 1, dtype=np.int64)
        self.pixel_counts = np.zeros(len(BIN_EDGES) - 1, dtype=np.int64)
        self.largest = 0

    def add(self, sizes: np.ndarray | list[int]) -> None:
        sizes = np.asarray(sizes, dtype=np.int64)
        if sizes.size == 0:
            return
        index = np.clip(np.searchsorted(BIN_EDGES, sizes, side="right") - 1, 0, len(BIN_EDGES) - 2)
        self.component_counts += np.bincount(index, minlength=len(BIN_EDGES) - 1)
        np.add.at(self.pixel_counts, index, sizes)
        self.largest = max(self.largest, int(sizes.max()))


def _find(parent: dict[int, int], key: int) -> int:
    while parent[key] != key:
        parent[key] = parent[parent[key]]
        key = parent[key]
    return key


def _merge_band(
    labels: np.ndarray,
    count: int,
    carry_labels: np.ndarray,
    carry_sizes: dict[int, int],
    key_base: int,
    tally: _SizeTally,
) -> tuple[np.ndarray, dict[int, int]]:
    """Fold one labelled band into the running components.

    Components touching neither the first nor the last row are final. The rest are joined by union-find with the
    open components carried from the previous band's last row (8-connected across the seam). Components that do
    not reach this band's last row are finalized; the others are carried forward under their root key.
    """
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    first_row, last_row = labels[0], labels[-1]
    touches_first = np.unique(first_row[first_row > 0])
    touches_last = np.unique(last_row[last_row > 0])
    is_open = np.zeros(count + 1, dtype=bool)
    is_open[touches_first] = True
    is_open[touches_last] = True
    tally.add(sizes[1:][~is_open[1:]])

    parent: dict[int, int] = {}
    own_size: dict[int, int] = dict(carry_sizes)
    for key in carry_sizes:
        parent[key] = key
    for label in np.flatnonzero(is_open[1:]) + 1:
        parent[key_base + int(label)] = key_base + int(label)
        own_size[key_base + int(label)] = int(sizes[label])

    if carry_sizes and touches_first.size:
        pairs = []
        for shift in (-1, 0, 1):
            if shift == -1:
                new_part, old_part = first_row[1:], carry_labels[:-1]
            elif shift == 0:
                new_part, old_part = first_row, carry_labels
            else:
                new_part, old_part = first_row[:-1], carry_labels[1:]
            selected = (new_part > 0) & (old_part > 0)
            pairs.append(np.stack([old_part[selected], new_part[selected].astype(np.int64) + key_base], axis=1))
        for old_key, new_key in np.unique(np.concatenate(pairs), axis=0):
            root_old, root_new = _find(parent, int(old_key)), _find(parent, int(new_key))
            if root_old != root_new:
                parent[root_new] = root_old

    root_size: dict[int, int] = defaultdict(int)
    for key, size in own_size.items():
        root_size[_find(parent, key)] += size
    last_roots = {_find(parent, key_base + int(label)) for label in touches_last}
    tally.add([size for root, size in root_size.items() if root not in last_roots])

    lookup = np.zeros(count + 1, dtype=np.int64)
    for label in touches_last:
        lookup[label] = _find(parent, key_base + int(label))
    return lookup[last_row], {root: root_size[root] for root in last_roots}


def measure_unknown_gap_sizes(
    collapsed_path: Path,
    logger: StructuredLogger,
    window: tuple[int, int, int, int] | None = None,
    *,
    out_path: Path | None = None,
    overwrite: bool = False,
    band_rows: int = DEFAULT_BAND_ROWS,
    progress_every_n_bands: int = 50,
) -> dict[str, Any]:
    """Measure the size distribution of 8-connected components of classes {7, 8} merged.

    The window is read in full-width bands of `band_rows` rows (bounded memory) and components are joined exactly
    across band seams. Returns the distribution dict, also written to `out_path` when given.
    """
    collapsed_path = Path(collapsed_path)
    if band_rows < 1:
        raise ValidationParameterError(f"band_rows must be >= 1: {band_rows}")
    with stage_timer(
        logger,
        STAGE_NAME,
        details={"input_path": display_path(collapsed_path), "window": window, "band_rows": band_rows},
        default_failure=LogDefinitions.GAP_SIZES_STAGE_FAILED,
    ):
        if not collapsed_path.is_file():
            raise ValidationInputError(
                f"Collapsed raster does not exist: {display_path(collapsed_path)}",
                {"input_path": display_path(collapsed_path)},
            )
        if out_path is not None and Path(out_path).exists() and not overwrite:
            raise ValidationOutputExistsError(
                f"Output already exists; pass overwrite to replace: {display_path(Path(out_path))}",
                {"existing_paths": [display_path(Path(out_path))]},
            )
        with rasterio.open(collapsed_path) as source:
            validate_class_raster(source, collapsed_path)
            area = resolve_window(source, window)
            with operation_timer(logger, STAGE_NAME, "label_bands"):
                tally, band_count = _tally_components(source, area, band_rows, logger, progress_every_n_bands)
        distribution = _distribution_payload(tally, collapsed_path, area, band_rows)
        if out_path is not None:
            with operation_timer(logger, STAGE_NAME, "write_distribution"):
                out_path = Path(out_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                partial_path = out_path.with_name(f"{out_path.name}.partial")
                try:
                    partial_path.write_text(json.dumps(distribution, indent=1) + "\n", encoding="utf-8")
                    os.replace(partial_path, out_path)
                finally:
                    partial_path.unlink(missing_ok=True)
        logger.metric(
            STAGE_NAME,
            EnhancementMetricNames.GAP_COMPONENT_COUNT,
            distribution["component_count"],
            unit="components",
            source_package=PACKAGE_NAME,
        )
        logger.metric(
            STAGE_NAME, EnhancementMetricNames.PIXEL_COUNT, distribution["pixel_count"], unit="pixels", source_package=PACKAGE_NAME
        )
        logger.metric(
            STAGE_NAME, EnhancementMetricNames.WINDOW_COUNT, band_count, unit="bands", source_package=PACKAGE_NAME
        )
    return distribution


def _tally_components(
    source: Any, area: Window, band_rows: int, logger: StructuredLogger, progress_every_n_bands: int
) -> tuple[_SizeTally, int]:
    tally = _SizeTally()
    width = int(area.width)
    carry_labels = np.zeros(width, dtype=np.int64)
    carry_sizes: dict[int, int] = {}
    key_base = 0
    band_count = 0
    for row_start in range(0, int(area.height), band_rows):
        rows = min(band_rows, int(area.height) - row_start)
        block = source.read(1, window=Window(area.col_off, area.row_off + row_start, width, rows))
        labels, count = ndimage.label(np.isin(block, UNKNOWN_CLASS_VALUES), structure=STRUCTURE_8)
        carry_labels, carry_sizes = _merge_band(labels, count, carry_labels, carry_sizes, key_base, tally)
        key_base += count + 1
        band_count += 1
        if progress_every_n_bands > 0 and band_count % progress_every_n_bands == 0:
            logger.emit(
                LogDefinitions.GAP_SIZES_PROGRESS,
                stage_name=STAGE_NAME,
                source_package=PACKAGE_NAME,
                details={"band_count": band_count, "components_finalized": int(tally.component_counts.sum())},
            )
    tally.add(list(carry_sizes.values()))
    return tally, band_count


def _distribution_payload(tally: _SizeTally, collapsed_path: Path, area: Window, band_rows: int) -> dict[str, Any]:
    total_pixels = int(tally.pixel_counts.sum())
    bins = [
        {
            "min_px": int(BIN_EDGES[i]),
            "max_px": int(BIN_EDGES[i + 1]),
            "component_count": int(tally.component_counts[i]),
            "pixel_count": int(tally.pixel_counts[i]),
            "pixel_share": float(tally.pixel_counts[i] / total_pixels) if total_pixels else 0.0,
        }
        for i in range(len(BIN_EDGES) - 1)
    ]
    large_pixels = sum(b["pixel_count"] for b in bins if b["min_px"] >= LARGE_COMPONENT_PX)
    return {
        "schema_version": "1",
        "kind": "gap_size_distribution",
        "source": display_path(collapsed_path),
        "window": window_as_list(area),
        "class_values": list(UNKNOWN_CLASS_VALUES),
        "connectivity": 8,
        "band_rows": band_rows,
        "component_count": int(tally.component_counts.sum()),
        "pixel_count": total_pixels,
        "largest_component_px": tally.largest,
        "pixel_share_in_components_ge_10000_px": float(large_pixels / total_pixels) if total_pixels else 0.0,
        "bins": bins,
    }
