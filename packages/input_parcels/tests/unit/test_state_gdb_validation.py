import pytest

from county_fixtures import write_county
from input_parcels.src.helpers.errors import StateInputError
from input_parcels.src.helpers.gdb import prepare_state_gdb, validate_state_gdb


def test_validate_state_gdb_returns_layer_counts(tmp_path, prep_logger) -> None:
    source = tmp_path / "AZ"
    write_county(source, "04003", apns=["0007", "0008"])
    write_county(source, "04003", point=True)
    prepared = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    got = validate_state_gdb(prepared)

    assert {"parcels": 2, "Propertypoints": 1} == got


def test_validate_state_gdb_rejects_missing_canonical_layer(tmp_path) -> None:
    import geopandas as gpd
    import pyogrio
    from shapely.geometry import box

    path = tmp_path / "bad.gdb"
    table = gpd.GeoDataFrame({"PRCLDMPID": ["a"]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4269")
    pyogrio.write_dataframe(table, path, layer="parcels", driver="OpenFileGDB")

    with pytest.raises(StateInputError, match="Propertypoints"):
        validate_state_gdb(path)
