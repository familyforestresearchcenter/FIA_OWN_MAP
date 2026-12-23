import geopandas as gpd
from shapely.geometry import Polygon, box

from input_parcels.src.helpers.geometry_repair import repair_missing_parcel_geometry

PINCHED = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (-1, 0), (-1, -1), (0, -1), (0, 0)])


def _parcels(ids, geometries) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"PRCLDMPID": ids}, geometry=geometries, crs="EPSG:4269")


def test_repair_returns_input_when_no_missing_id_geometry_is_invalid(prep_logger) -> None:
    parcels = _parcels([None, "04003:0007"], [box(0, 0, 1, 1), box(2, 0, 3, 1)])

    got = repair_missing_parcel_geometry(parcels, "04003", prep_logger, source_name="Parcels_04003.shp")

    assert parcels is got


def test_repair_fixes_only_missing_id_rows(prep_logger) -> None:
    identified_invalid = Polygon([(2, 0), (3, 1), (3, 0), (2, 1), (2, 0)])
    parcels = _parcels([None, "04003:0007"], [PINCHED, identified_invalid])

    got = repair_missing_parcel_geometry(parcels, "04003", prep_logger, source_name="Parcels_04003.shp")

    assert got.geometry.iloc[0].is_valid
    assert not got.geometry.iloc[1].is_valid
    assert ["04003:0007"] == got["PRCLDMPID"].dropna().tolist()
