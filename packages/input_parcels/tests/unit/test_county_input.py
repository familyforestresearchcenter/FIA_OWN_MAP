import pyogrio
import pytest
from shapely.geometry import box

from county_fixtures import write_county
from input_parcels.src.helpers.county_input import read_county_input


def test_read_county_input_builds_ids_and_keeps_target_crs(tmp_path, prep_logger) -> None:
    path = write_county(tmp_path / "AZ", "04003", apns=["0007", None], geometries=[box(0, 0, 1, 1), box(2, 0, 3, 1)])

    got = read_county_input(path, "parcels", "04003", prep_logger)

    assert ["04003:0007", "SYNTHETIC:04003:2"] == got["PRCLDMPID"].tolist()
    assert ["PRCLDMPID", "FIPS", "PARCELAPN", "geometry"] == got.columns.tolist()
    assert 4269 == got.crs.to_epsg()


def test_read_county_input_drops_points_without_apn(tmp_path, prep_logger) -> None:
    path = write_county(tmp_path / "AZ", "04003", point=True, apns=["0007", ""])

    got = read_county_input(path, "Propertypoints", "04003", prep_logger)

    assert ["04003:0007"] == got["PRCLDMPID"].tolist()
    assert "OWN1" in got.columns


def test_read_county_input_rejects_mismatched_fips(tmp_path, prep_logger) -> None:
    path = write_county(tmp_path / "AZ", "04003")

    with pytest.raises(ValueError):
        read_county_input(path, "parcels", "04005", prep_logger)
