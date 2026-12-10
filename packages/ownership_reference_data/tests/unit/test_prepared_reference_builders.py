import importlib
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


@pytest.mark.parametrize("relative_path", [True, False])
def test_landcover_builder_opens_relative_and_absolute_zip_paths(tmp_path: Path, monkeypatch, relative_path: bool) -> None:
    project_root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(project_root / "data"))
    builder = importlib.import_module("build_landcover_tcc10_asset")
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
    project_root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(project_root / "data"))
    builder = importlib.import_module("build_pad_public_fs_overlay")
    reference_manifest = importlib.import_module("reference_manifest")
    monkeypatch.chdir(tmp_path)
    rows = [
        (" fed ", "", "", 25),
        ("STAT", "", "", 31),
        ("LOC", "", "", 32),
        ("PVT", "USFS", "PVT", None),
        ("STAT", "OTHER", "FED", 31),
        ("NGO", "OTHER", "NGO", None),
        ("TRIB", "OTHER", "TRIB", None),
        ("JNT", "OTHER", "LOC", None),
        ("STAT", "USFS", "STAT", 31),
        ("DESG", "USFS", "FED", 25),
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
    monkeypatch.setattr("sys.argv", ["build_pad_public_fs_overlay.py", "--year", "2015", "--output-path", str(output)])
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
    assert expected == actual["INC_Field"].tolist()
    expected = [index for index, row in enumerate(rows) if row[3] is not None]
    assert expected == actual.geometry.bounds["minx"].tolist()
