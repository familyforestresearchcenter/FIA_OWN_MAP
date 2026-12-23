from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Point

from input_parcels.src.helpers.geometry import TARGET_CRS, ensure_crs, unique_columns


def _table(crs):
    return gpd.GeoDataFrame({"id": [1]}, geometry=[Point(-75.0, 39.0)], crs=crs)


def test_ensure_crs_returns_same_table_when_crs_matches():
    table = _table(TARGET_CRS)

    got = ensure_crs(table)

    assert got is table


def test_ensure_crs_reprojects_other_crs():
    got = ensure_crs(_table("EPSG:4326"))

    assert got.crs.to_string() == TARGET_CRS


def test_ensure_crs_rejects_table_without_crs():
    with pytest.raises(ValueError, match="no CRS"):
        ensure_crs(_table(None))


@pytest.mark.parametrize(
    "name, keep_columns, required, expected",
    [
        ("none keeps all", None, ("a",), None),
        ("appends required", ["x"], ("a", "b"), ["x", "a", "b"]),
        ("dedupes required already kept", ["a", "x"], ("a",), ["a", "x"]),
    ],
)
def test_unique_columns(name, keep_columns, required, expected):
    got = unique_columns(keep_columns, *required)

    assert got == expected, name
