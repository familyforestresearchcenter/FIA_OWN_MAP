import json
from pathlib import Path
import zipfile

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from configure_input_reference_data.src.helpers import landcover, reference_manifest
from configure_input_reference_data.src.helpers import pad_overlay as pad
from configure_input_reference_data.src.scripts import build_pad_overlay


@pytest.mark.parametrize("relative_path", [True, False])
def test_landcover_builder_opens_relative_and_absolute_zip_paths(tmp_path: Path, monkeypatch, relative_path: bool) -> None:
    builder = landcover
    monkeypatch.chdir(tmp_path)
    source_root = tmp_path / "reference assets"
    source_root.mkdir()
    tif_path = source_root / "landcover.tif"
    expected = np.array([[52, 71], [81, 95]], dtype="uint8")
    with rasterio.open(
        tif_path, "w", driver="GTiff", width=2, height=2, count=1,
        dtype="uint8", crs="EPSG:5070", transform=from_origin(0, 60, 30, 30),
    ) as destination:
        destination.write(expected, 1)
    zip_path = source_root / "landcover.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.write(tif_path, arcname=tif_path.name)
    requested_path = zip_path.relative_to(tmp_path) if relative_path else zip_path

    with rasterio.open(builder._tif_in_zip(requested_path)) as source:
        actual = source.read(1)

    np.testing.assert_array_equal(expected, actual)


@pytest.mark.parametrize("source_format", ["codes", "names", "no_public_land"])
def test_pad_builder_handles_source_codes_names_and_empty_results(tmp_path: Path, monkeypatch, source_format: str) -> None:
    builder = build_pad_overlay
    monkeypatch.chdir(tmp_path)
    rows = [
        (" fed ", "", "", 2),
        ("STAT", "", "", 3),
        ("LOC", "", "", 4),
        ("PVT", "USFS", "PVT", 2),
        ("STAT", "OTHER", "FED", 3),
        ("NGO", "OTHER", "NGO", None),
        ("TRIB", "OTHER", "TRIB", None),
        ("JNT", "OTHER", "LOC", None),
        ("STAT", "USFS", "STAT", 2),
        ("DESG", "USFS", "FED", 2),
        ("DESG", "FWS", "FED", None),
    ]
    if source_format == "no_public_land":
        rows = [("NGO", "OTHER", "NGO", None)]
    elif source_format == "names":
        names = {"FED": "Federal", "STAT": "State", "LOC": "Local", "DESG": "Designation", "USFS": "Forest Service"}
        rows = [
            (*[names.get(value.strip().upper(), value) for value in row[:3]], row[3]) for row in rows
        ]
    table = gpd.GeoDataFrame(
        {column: [row[index] for row in rows] for index, column in enumerate(("Own_Type", "Mang_Name", "Mang_Type"))},
        geometry=[box(index, 0, index + 1, 1) for index in range(len(rows))], crs="EPSG:5070",
    )
    source_root = tmp_path / "source"
    source_root.mkdir()
    gdb = source_root / "PAD.gdb"
    pyogrio.write_dataframe(table, gdb, layer="PADCombined", driver="OpenFileGDB")
    archive_path = tmp_path / "pad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for path in gdb.rglob("*"):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(source_root))
    reference_root = tmp_path / "references"
    year_root = reference_root / "2015"
    year_root.mkdir(parents=True)
    (year_root / "reference_manifest.json").write_text(
        json.dumps({"assets": [{"dataset_key": "pad_us", "local_path": "pad.zip"}]}), encoding="utf-8",
    )
    monkeypatch.setattr(reference_manifest, "REFERENCE_DOWNLOAD_ROOT", reference_root)
    output = tmp_path / "prepared" / "pad.shp"
    monkeypatch.setattr("sys.argv", ["pad.py", "--year", "2015", "--output-path", str(output)])
    if source_format == "no_public_land":
        output.parent.mkdir()
        output.write_bytes(b"existing overlay must remain untouched")
        output.with_suffix(".dbf").write_bytes(b"existing attributes")

        with pytest.raises(ValueError, match="No qualifying"):
            builder.main()

        assert b"existing overlay must remain untouched" == output.read_bytes()
        assert b"existing attributes" == output.with_suffix(".dbf").read_bytes()
        return

    actual_status = builder.main()
    actual = pyogrio.read_dataframe(output)

    assert 0 == actual_status
    expected = [row[3] for row in rows if row[3] is not None]
    assert expected == actual["GOV_Flag"].tolist()
    expected = [index for index, row in enumerate(rows) if row[3] is not None]
    assert expected == actual.geometry.bounds["minx"].tolist()


def test_classify_owner_maps_codes_names_and_forest_service_management() -> None:
    import pandas as pd

    own_type = pd.Series([" fed ", "State", "LOC", "DESG", "DESG", "PVT", None, "STAT", "PVT"])
    mang_name = pd.Series(["", "", "", "USFS", "FWS", "", "", "Forest Service", "OTHER"])

    actual = pad.classify_owner(own_type, mang_name).tolist()

    assert [2, 3, 4, 2, 0, 0, 0, 2, 0] == actual


def test_recode_block_requires_canopy_threshold_and_skips_excluded_and_nodata() -> None:
    nlcd_block = np.array([[52, 52, 52, 52], [71, 81, 95, 31]], dtype="uint8")
    tcc_block = np.array([[10, 9, 254, 200], [50, 50, 50, 50]], dtype="uint8")

    actual = landcover.recode_block(nlcd_block, tcc_block, tcc_nodata=200)

    expected = np.array([[101, 52, 52, 52], [102, 103, 104, 105]], dtype="uint8")
    np.testing.assert_array_equal(expected, actual)
