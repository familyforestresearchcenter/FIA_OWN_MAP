from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon

from ownership_pipeline.helpers.spatial.county_spatial_table import (
    apply_counties_to_parcels,
    read_counties,
    read_state_boundaries,
)


INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", Path(__file__).resolve().parents[6] / "INPUTS"))
COUNTY_SHP_PATH = INPUTS_ROOT / "tl_2020_us_county" / "tl_2020_us_county.shp"


def test_county_spatial_table_reads_real_county_layer() -> None:
    result = read_counties(
        COUNTY_SHP_PATH,
        keep_columns=("COUNTYFP", "NAME", "geometry"),
        rows=100,
    )

    assert "COUNTYFP" in result.columns
    assert "NAME" in result.columns
    assert "geometry" in result.columns
    assert len(result) == 100


def test_county_spatial_table_applies_overlay_to_parcels() -> None:
    parcel_gdf = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["a", "b"],
            "geometry": [
                Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
                Polygon([(2, 0), (2, 1), (3, 1), (3, 0)]),
            ],
            "Centroid": [Point(0.5, 0.5), Point(2.5, 0.5)],
            "Centroid_X": [0.5, 2.5],
            "Centroid_Y": [0.5, 0.5],
            "PARCEL_AREA": [1.0, 1.0],
            "JOIN_INDEX": [0, 1],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )
    county_gdf = gpd.GeoDataFrame(
        {
            "COUNTYFP": ["001", "003"],
            "NAME": ["Alpha", "Beta"],
            "geometry": [
                Polygon([(-1, -1), (-1, 2), (1.5, 2), (1.5, -1)]),
                Polygon([(1.5, -1), (1.5, 2), (4, 2), (4, -1)]),
            ],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )

    result = apply_counties_to_parcels(parcel_gdf, county_gdf)

    assert list(result["COUNTY_NAME"]) == ["Alpha", "Beta"]
    assert list(result["COUNTY_FIPS"]) == ["001", "003"]


@pytest.mark.parametrize("state_code", [None, "de", "MD"])
def test_read_state_boundaries_uses_all_county_geometry_not_reference_geometry(tmp_path: Path, state_code) -> None:
    county_path = tmp_path / "counties.geojson"
    state_path = tmp_path / "states.geojson"
    counties = gpd.GeoDataFrame(
        {"STATEFP": ["10", "10", "24"]},
        geometry=[
            Polygon([(0, 0), (0, 2), (1, 2), (1, 0)]),
            Polygon([(1, 0), (1, 2), (2, 2), (2, 0)]),
            Polygon([(2, 0), (2, 2), (3, 2), (3, 0)]),
        ],
        crs="EPSG:4269",
    )
    states = gpd.GeoDataFrame(
        {"STATEFP": ["10", "24"], "STUSPS": ["DE", "MD"]},
        geometry=[Point(-80, 40), Point(-81, 41)],
        crs="EPSG:4326",
    )
    counties.to_file(county_path, driver="GeoJSON", engine="pyogrio")
    states.to_file(state_path, driver="GeoJSON", engine="pyogrio")

    actual = read_state_boundaries(county_path, state_path, state_code=state_code)

    expected = counties if state_code is None else counties.loc[counties["STATEFP"] == {"DE": "10", "MD": "24"}[state_code.upper()]]
    assert list(expected.geometry) == list(actual.geometry)
    assert expected.crs == actual.crs
    assert ["DE" if fips == "10" else "MD" for fips in expected["STATEFP"]] == actual["STUSPS"].tolist()


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing_county_fips", "missing required columns"),
        ("missing_state_fips", "missing required columns"),
        ("missing_state_abbreviation", "missing required columns"),
        ("unmatched_fips", "absent from the state reference"),
        ("duplicate_fips", "not a many-to-one merge"),
        ("unknown_state", "No county boundaries found"),
    ],
)
def test_read_state_boundaries_rejects_invalid_reference(tmp_path: Path, problem: str, message: str) -> None:
    county_path = tmp_path / "counties.geojson"
    state_path = tmp_path / "states.geojson"
    geometry = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])
    counties = gpd.GeoDataFrame({"STATEFP": ["10"]}, geometry=[geometry], crs="EPSG:4269")
    states = gpd.GeoDataFrame({"STATEFP": ["10"], "STUSPS": ["DE"]}, geometry=[geometry], crs="EPSG:4269")
    if problem == "missing_county_fips":
        counties = counties.drop(columns="STATEFP")
    elif problem == "missing_state_fips":
        states = states.drop(columns="STATEFP")
    elif problem == "missing_state_abbreviation":
        states = states.drop(columns="STUSPS")
    elif problem == "unmatched_fips":
        states["STATEFP"] = "24"
    elif problem == "duplicate_fips":
        states = gpd.GeoDataFrame(
            {"STATEFP": ["10", "10"], "STUSPS": ["DE", "MD"]}, geometry=[geometry, geometry], crs="EPSG:4269"
        )
    counties.to_file(county_path, driver="GeoJSON", engine="pyogrio")
    states.to_file(state_path, driver="GeoJSON", engine="pyogrio")

    with pytest.raises(ValueError, match=message):
        read_state_boundaries(county_path, state_path, state_code="ZZ" if problem == "unknown_state" else "DE")
