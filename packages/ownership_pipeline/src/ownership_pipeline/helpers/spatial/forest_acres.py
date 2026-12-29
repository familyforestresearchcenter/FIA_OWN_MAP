from __future__ import annotations

import csv
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window, subdivide

from shared.src.helpers.encodings import final_encoded_codes
from ...logging import PACKAGE_NAME, StructuredLogger
from .stitch_encoded_raster import _boundary_mask

SQUARE_METERS_PER_ACRE = 4046.8564224


def write_state_forest_acres_csv(
    encoded_raster_paths: list[str | Path],
    state_boundaries: gpd.GeoDataFrame,
    output_path: str | Path,
    *,
    logger: StructuredLogger | None = None,
) -> Path:
    """Write forested acres per state, counting only pixels inside each state's boundary."""
    forested = np.zeros(256, dtype=bool)
    for entry in final_encoded_codes():
        if entry["is_forested"]:
            forested[int(entry["raster_code"])] = True

    rows = []
    for raster_path in map(Path, encoded_raster_paths):
        state = raster_path.stem.removesuffix("_Final_Encoded")
        boundaries = state_boundaries.loc[state_boundaries["STUSPS"] == state]
        if boundaries.empty:
            raise ValueError(f"Missing state boundaries for: {state}")
        with rasterio.open(raster_path) as source:
            if not source.crs or not source.crs.is_projected:
                raise ValueError(f"Forest acres need a projected raster CRS: {raster_path}")
            square_meters_per_pixel = abs(source.res[0] * source.res[1]) * source.crs.linear_units_factor[1] ** 2
            boundaries = boundaries.to_crs(source.crs)
            pixels = 0
            for window in subdivide(Window(0, 0, source.width, source.height), 2048, 2048):
                values = source.read(1, window=window)
                inside = _boundary_mask(boundaries, values.shape, source.window_transform(window))
                pixels += int((forested[values] & inside).sum())
        acres = pixels * square_meters_per_pixel / SQUARE_METERS_PER_ACRE
        rows.append((state, pixels, round(acres, 1)))
        if logger is not None:
            logger.metric(
                "state_stitch", "forest_acres", acres, unit="acres", source_package=PACKAGE_NAME, details={"state": state}
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["state", "forest_pixels", "forest_acres"])
        writer.writerows(rows)
        writer.writerow(["TOTAL", sum(row[1] for row in rows), round(sum(row[2] for row in rows), 1)])
    if logger is not None:
        logger.flush()
    return output_path
