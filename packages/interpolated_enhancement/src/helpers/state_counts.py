"""Per-state pixel counts by class for a collapsed forest raster."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform
from shapely.geometry import box

NODATA = 0


def count_state_classes(raster_path: Path, states, tile_size: int = 4096) -> np.ndarray:
    """Return an (n_states, 256) pixel-count array; row i is states.iloc[i], column is the class value.

    Pixels outside every state polygon and nodata pixels are not counted. Where polygons overlap the
    later one wins. States must already be in the raster CRS.
    """
    geometries = list(states.geometry)
    counts = np.zeros((len(geometries) + 1, 256), dtype=np.int64)
    with rasterio.open(raster_path) as source:
        for row in range(0, source.height, tile_size):
            for col in range(0, source.width, tile_size):
                window = Window(col, row, min(tile_size, source.width - col), min(tile_size, source.height - row))
                transform = window_transform(window, source.transform)
                hits = states.sindex.query(box(*window_bounds(window, source.transform)))
                if not len(hits):
                    continue
                state_index = rasterize(
                    [(geometries[i], i + 1) for i in sorted(hits)],
                    out_shape=(window.height, window.width),
                    transform=transform,
                    dtype="uint16",
                )
                data = source.read(1, window=window)
                flat = np.bincount(
                    state_index.astype(np.int64).ravel() * 256 + data.ravel(), minlength=counts.size
                )
                counts += flat.reshape(counts.shape)
    counts[:, NODATA] = 0
    return counts[1:]


def write_state_counts_csv(path: Path, state_names, counts: np.ndarray, column_groups: dict[str, list[int]]) -> None:
    """Write one row per state and one column per class group, plus Total (pixels in listed classes)."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["State", *column_groups, "Total"])
        for name, row in zip(state_names, counts):
            values = [int(row[members].sum()) for members in column_groups.values()]
            if sum(values):
                writer.writerow([name, *values, sum(values)])
