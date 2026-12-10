from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point, Polygon

from ownership_pipeline.helpers.spatial.tribal_footprint import apply_tribal_to_parcels, read_tribal_footprint


INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", Path(__file__).resolve().parents[6] / "INPUTS"))
TRIBAL_SHP_PATH = INPUTS_ROOT / "Indigenous_Lands_BIA_AIAN_National_LAR.shp"


def test_tribal_footprint_reads_real_layer() -> None:
    result = read_tribal_footprint(TRIBAL_SHP_PATH, rows=100)

    assert "Name" in result.columns
    assert "geometry" in result.columns
    assert "IL_Flag" in result.columns
    assert len(result) == 100
    assert result.crs.to_string() == "EPSG:4269"


def test_tribal_footprint_applies_flag_to_parcels() -> None:
    parcel_gdf = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["a", "b"],
            "geometry": [
                Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
                Polygon([(3, 0), (3, 1), (4, 1), (4, 0)]),
            ],
            "Centroid": [Point(0.5, 0.5), Point(3.5, 0.5)],
            "Centroid_X": [0.5, 3.5],
            "Centroid_Y": [0.5, 0.5],
            "PARCEL_AREA": [1.0, 1.0],
            "JOIN_INDEX": [0, 1],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )
    tribal_gdf = gpd.GeoDataFrame(
        {
            "Name": ["Tribe A"],
            "geometry": [Polygon([(-1, -1), (-1, 2), (2, 2), (2, -1)])],
            "IL_Flag": [1],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )

    result = apply_tribal_to_parcels(parcel_gdf, tribal_gdf)

    assert list(result["IL_Flag"]) == [1, 0]
