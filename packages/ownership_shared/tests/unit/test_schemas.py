from pathlib import Path

import pytest

from ownership_shared.schemas.final_output import default_final_output_schema


def test_final_output_schema_places_state_columns_right_after_fips() -> None:
    columns = default_final_output_schema().columns

    expected = ("FIPS", "STATE_FIPS", "STATE", "PARCELAPN")
    got = columns[1:5]
    assert expected == got
    assert 64 == len(columns)


def test_read_raster_grid_metadata_reports_reference_grid(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    from ownership_shared.schemas.raster_grid import read_raster_grid_metadata

    path = tmp_path / "reference.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=2, width=3, count=1, dtype="uint8",
        crs="EPSG:4326", transform=from_origin(0, 2, 1, 1), nodata=0,
    ) as dataset:
        dataset.write(np.ones((2, 3), dtype="uint8"), 1)

    got = read_raster_grid_metadata(path).to_dict()

    expected = {"width": 3, "height": 2, "dtype": "uint8", "nodata_value": 0, "bounds": (0.0, 0.0, 3.0, 2.0)}
    assert expected == {key: got[key] for key in expected}
