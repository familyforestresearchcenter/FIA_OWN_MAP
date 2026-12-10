from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from ownership_pipeline import (
    OwnershipDataset,
    apply_raster_source_overlays,
    build_encoded_ownership_landcover_raster,
    crop_landcover_to_join_index,
    encode_ownership_landcover_raster,
    rasterize_parcel_join_index,
)
from ownership_pipeline.encoding_resources import final_encoded_codes


def _write_raster(path: Path, array: np.ndarray, *, dtype: str, nodata: int) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(0, 2, 1, 1),
        nodata=nodata,
    ) as dataset:
        dataset.write(array, 1)


def _write_geojson(path: Path, table: gpd.GeoDataFrame) -> None:
    table.to_file(path, driver="GeoJSON")


def test_apply_raster_source_overlays_updates_gap_pixels_and_gives_tribal_precedence(tmp_path: Path) -> None:
    owncd_raster_path = tmp_path / "owncd.tif"
    overlaid_raster_path = tmp_path / "owncd_overlaid.tif"
    pad_path = tmp_path / "pad.geojson"
    tribal_path = tmp_path / "tribal.geojson"

    _write_raster(owncd_raster_path, np.array([[-98, 41], [-98, -99]], dtype=np.int16), dtype="int16", nodata=-98)
    _write_geojson(
        pad_path,
        gpd.GeoDataFrame(
            {"INC_Field": [31], "geometry": [box(0, 0, 1, 2)]},
            geometry="geometry",
            crs="EPSG:4326",
        ),
    )
    _write_geojson(
        tribal_path,
        gpd.GeoDataFrame(
            {"Name": ["Tribe"], "geometry": [box(0, 1, 1, 2)]},
            geometry="geometry",
            crs="EPSG:4326",
        ),
    )

    apply_raster_source_overlays(
        owncd_raster_path,
        pad_path=pad_path,
        tribal_path=tribal_path,
        output_path=overlaid_raster_path,
    )

    with rasterio.open(overlaid_raster_path) as source:
        assert source.read(1).tolist() == [[44, 41], [13, -99]]


def test_apply_raster_source_overlays_fills_unresolved_owner_pixels(tmp_path: Path) -> None:
    owncd_raster_path = tmp_path / "owncd.tif"
    overlaid_raster_path = tmp_path / "owncd_overlaid.tif"
    pad_path = tmp_path / "pad.geojson"
    tribal_path = tmp_path / "tribal.geojson"

    _write_raster(owncd_raster_path, np.array([[-99, 41], [-99, -99]], dtype=np.int16), dtype="int16", nodata=-98)
    _write_geojson(
        pad_path,
        gpd.GeoDataFrame({"INC_Field": [25], "geometry": [box(0, 0, 1, 1)]}, geometry="geometry", crs="EPSG:4326"),
    )
    _write_geojson(
        tribal_path,
        gpd.GeoDataFrame({"Name": ["Tribe"], "geometry": [box(0, 1, 1, 2)]}, geometry="geometry", crs="EPSG:4326"),
    )

    apply_raster_source_overlays(
        owncd_raster_path,
        pad_path=pad_path,
        tribal_path=tribal_path,
        output_path=overlaid_raster_path,
    )

    with rasterio.open(overlaid_raster_path) as source:
        got = source.read(1).tolist()
    expected = [[44, 41], [26, -99]]
    assert got == expected


def test_build_encoded_ownership_landcover_raster_runs_end_to_end(tmp_path: Path) -> None:
    join_index_raster_path = tmp_path / "join_index.tif"
    landcover_raster_path = tmp_path / "landcover.tif"
    owncd_raster_path = tmp_path / "owncd.tif"
    encoded_raster_path = tmp_path / "encoded.tif"
    pad_path = tmp_path / "pad.geojson"
    tribal_path = tmp_path / "tribal.geojson"

    _write_raster(join_index_raster_path, np.array([[0, -1], [-1, 1]], dtype=np.int32), dtype="int32", nodata=-1)
    _write_raster(landcover_raster_path, np.array([[11, 11], [41, 101]], dtype=np.uint8), dtype="uint8", nodata=255)
    _write_geojson(
        pad_path,
        gpd.GeoDataFrame(
            {"INC_Field": [25], "geometry": [box(1, 1, 2, 2)]},
            geometry="geometry",
            crs="EPSG:4326",
        ),
    )
    _write_geojson(
        tribal_path,
        gpd.GeoDataFrame(
            {"Name": ["Tribe"], "geometry": [box(0, 0, 1, 1)]},
            geometry="geometry",
            crs="EPSG:4326",
        ),
    )
    dataset = OwnershipDataset(
        table=pd.DataFrame({"PRCLDMPID": ["a", "b"], "JOIN_INDEX": [0, 1], "owncd": [41, 45]}),
        id_col="PRCLDMPID",
    )

    written_path = build_encoded_ownership_landcover_raster(
        dataset,
        join_index_raster_path=join_index_raster_path,
        landcover_raster_path=landcover_raster_path,
        pad_path=pad_path,
        tribal_path=tribal_path,
        owncd_raster_path=owncd_raster_path,
        encoded_raster_path=encoded_raster_path,
    )

    with rasterio.open(owncd_raster_path) as owncd_source:
        assert owncd_source.read(1).tolist() == [[41, 26], [44, 45]]
    with rasterio.open(written_path) as encoded_source:
        assert encoded_source.read(1).tolist() == [[146, 56], [203, 230]]


def test_encode_ownership_landcover_raster_rejects_unexpected_codes(tmp_path: Path) -> None:
    owncd_raster_path = tmp_path / "owncd.tif"
    landcover_raster_path = tmp_path / "landcover.tif"
    encoded_raster_path = tmp_path / "encoded.tif"

    _write_raster(owncd_raster_path, np.array([[99]], dtype=np.int16), dtype="int16", nodata=-98)
    _write_raster(landcover_raster_path, np.array([[11]], dtype=np.uint8), dtype="uint8", nodata=255)

    try:
        encode_ownership_landcover_raster(
            owncd_raster_path,
            landcover_raster_path=landcover_raster_path,
            output_path=encoded_raster_path,
        )
    except ValueError as exc:
        assert "unexpected ownership codes" in str(exc)
    else:
        raise AssertionError("Expected an unexpected ownership code error.")


def test_state_grid_preserves_parcels_and_encodes_territory_beyond_parcel_bounds(tmp_path: Path) -> None:
    landcover_path = tmp_path / "reference.tif"
    crop_path = tmp_path / "crop.tif"
    join_path = tmp_path / "join.tif"
    owncd_path = tmp_path / "owncd.tif"
    encoded_path = tmp_path / "encoded.tif"
    pad_path = tmp_path / "pad.geojson"
    tribal_path = tmp_path / "tribal.geojson"
    _write_raster(landcover_path, np.full((4, 4), 41, dtype=np.uint8), dtype="uint8", nodata=255)
    parcels = gpd.GeoDataFrame(
        {"JOIN_INDEX": [0]}, geometry=[box(0, 1, 1, 2)], crs="EPSG:4326"
    )
    boundary = gpd.GeoDataFrame(geometry=[box(0, -2, 4, 2)], crs="EPSG:4326")
    _write_geojson(
        pad_path,
        gpd.GeoDataFrame({"INC_Field": [31]}, geometry=[box(0, 0, 4, 2)], crs="EPSG:4326"),
    )
    _write_geojson(
        tribal_path,
        gpd.GeoDataFrame({"Name": ["Synthetic tribal area"]}, geometry=[box(2, -2, 4, 1)], crs="EPSG:4326"),
    )
    dataset = OwnershipDataset(
        table=pd.DataFrame({"PRCLDMPID": ["a"], "JOIN_INDEX": [0], "owncd": [45]}), id_col="PRCLDMPID"
    )

    rasterize_parcel_join_index(parcels, landcover_path, join_path, state_boundary=boundary)
    crop_landcover_to_join_index(landcover_path, join_path, crop_path)
    build_encoded_ownership_landcover_raster(
        dataset,
        join_index_raster_path=join_path,
        landcover_raster_path=crop_path,
        pad_path=pad_path,
        tribal_path=tribal_path,
        owncd_raster_path=owncd_path,
        encoded_raster_path=encoded_path,
    )

    expected_owncd = np.array(
        [[45, 13, 13, 13], [13, 13, 44, 44], [-98, -98, 44, 44], [-98, -98, 44, 44]], dtype=np.int16
    )
    codes = {
        entry["ownership_code"]: entry["raster_code"]
        for entry in final_encoded_codes() if 41 in entry["landcover_codes"]
    }
    expected = np.array([[codes[int(owncd)] for owncd in row] for row in expected_owncd], dtype=np.uint8)
    with rasterio.open(owncd_path) as source:
        np.testing.assert_array_equal(expected_owncd, source.read(1))
    with rasterio.open(encoded_path) as source:
        assert from_origin(0, 2, 1, 1) == source.transform
        np.testing.assert_array_equal(expected, source.read(1))
        assert np.all(source.read(1) > 0)
