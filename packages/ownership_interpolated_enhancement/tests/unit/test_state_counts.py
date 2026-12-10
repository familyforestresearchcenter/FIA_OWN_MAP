from __future__ import annotations

import csv

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from ownership_interpolated_enhancement import count_state_classes, write_state_counts_csv

from synthetic_rasters import TRANSFORM, write_class_raster


def test_counts_per_state_and_class_ignore_nodata_and_outside(tmp_path):
    array = np.zeros((20, 20), dtype=np.uint8)
    array[:, :10] = 1
    array[:, 10:] = 3
    array[0, 0] = 0
    raster = write_class_raster(tmp_path / "r.tif", array)
    x0, y0 = TRANSFORM.c, TRANSFORM.f
    # West state covers columns 0-9 of rows 0-19; east state covers only rows 0-9 of columns 10-19.
    states = gpd.GeoDataFrame(
        {"NAME": ["West", "East"]},
        geometry=[box(x0, y0 - 600, x0 + 300, y0), box(x0 + 300, y0 - 300, x0 + 600, y0)],
        crs="EPSG:5070",
    )

    got = count_state_classes(raster, states, tile_size=8)

    assert got.shape == (2, 256)
    expected_west = {1: 199}
    expected_east = {3: 100}
    assert {int(c): int(got[0, c]) for c in np.nonzero(got[0])[0]} == expected_west
    assert {int(c): int(got[1, c]) for c in np.nonzero(got[1])[0]} == expected_east

    out = tmp_path / "c.csv"
    write_state_counts_csv(out, states["NAME"], got, {"Family": [1], "Federal": [3], "Unused": [9]})
    rows = list(csv.reader(out.open()))
    assert rows == [
        ["State", "Family", "Federal", "Unused", "Total"],
        ["West", "199", "0", "0", "199"],
        ["East", "0", "100", "0", "100"],
    ]
