from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry import Polygon

from ownership_pipeline.helpers.spatial.pad_footprint import apply_pad_to_parcels, read_pad_footprint
from ownership_shared import MetricNames, StructuredLogger


DATA_ROOT = Path(__file__).resolve().parents[6] / "data"
PAD_SHP_PATH = DATA_ROOT / "pad_public_fs_overlay.shp"


def test_pad_footprint_reads_real_layer() -> None:
    result = read_pad_footprint(PAD_SHP_PATH, rows=500)

    assert "GOV_Flag" in result.columns
    assert "geometry" in result.columns
    assert len(result) > 0
    assert len(result) <= 500
    assert result.crs.to_string() == "EPSG:4269"
    assert set(result["GOV_Flag"].unique()).issubset({2, 3, 4})


def test_pad_footprint_applies_ranked_overlay_to_parcels() -> None:
    parcel_gdf = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["a", "b"],
            "geometry": [
                Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
                Polygon([(3, 0), (3, 1), (4, 1), (4, 0)]),
            ],
            "JOIN_INDEX": [0, 1],
            "IL_Flag": [1, 0],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )
    pad_gdf = gpd.GeoDataFrame(
        {
            "GOV_Flag": [4, 2],
            "geometry": [
                Polygon([(-1, -1), (-1, 2), (2, 2), (2, -1)]),
                Polygon([(2, -1), (2, 2), (5, 2), (5, -1)]),
            ],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )

    result = apply_pad_to_parcels(parcel_gdf, pad_gdf)

    assert list(result["GOV_Flag"]) == [4, 2]
    assert list(result["OWNERSHIP_OVERRIDE_FLAG"]) == [1, 2]


def test_pad_footprint_logs_overlay_feature_count() -> None:
    parcel_gdf = gpd.GeoDataFrame(
        {"PRCLDMPID": ["a"], "IL_Flag": [0], "geometry": [Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])]},
        geometry="geometry",
        crs="EPSG:4269",
    )
    pad_gdf = gpd.GeoDataFrame(
        {"GOV_Flag": [2], "geometry": [Polygon([(-1, -1), (-1, 2), (2, 2), (2, -1)])]},
        geometry="geometry",
        crs="EPSG:4269",
    )
    logger = StructuredLogger()

    apply_pad_to_parcels(parcel_gdf, pad_gdf, logger=logger)

    want = [1]
    got = [
        metric["value"]
        for metric in logger.metrics["preprocessing"]
        if metric["name"] == MetricNames.OVERLAY_FEATURE_COUNT
    ]
    assert got == want
