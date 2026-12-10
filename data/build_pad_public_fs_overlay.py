from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd

from reference_manifest import reference_asset_path, resolve_reference_year


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "data" / "pad_public_fs_overlay.shp"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the prepared PAD overlay input from downloaded reference data.")
    parser.add_argument("--year", type=int, default=None, help="Reference year under data\\reference_layers. Defaults to the latest downloaded year.")
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH, help="Output shapefile path.")
    return parser.parse_args()


def _resolve_layer_name(gdb_path: Path) -> str:
    layers = gpd.list_layers(gdb_path)
    for layer_name in layers["name"].tolist():
        sample = gpd.read_file(gdb_path, layer=layer_name, rows=1)
        if {"Own_Type", "Mang_Name"}.issubset(sample.columns):
            return layer_name
    raise ValueError(f"Could not find a PAD layer with Own_Type and Mang_Name in {gdb_path}.")


def _clear_shapefile(output_path: Path) -> None:
    for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".sbn", ".sbx", ".xml"):
        sidecar = output_path.with_suffix(suffix)
        if sidecar.exists():
            sidecar.unlink()


def main() -> int:
    args = parse_args()
    year = resolve_reference_year(args.year)
    pad_zip_path = reference_asset_path(year, "pad_us")

    try:
        archive = zipfile.ZipFile(pad_zip_path)
    except zipfile.BadZipFile as error:
        raise ValueError(
            f"{pad_zip_path.name} is not a readable zip archive. "
            "The reference download may have returned an HTML page instead of the dataset."
        ) from error

    with archive, tempfile.TemporaryDirectory() as temp_dir:
        archive.extractall(temp_dir)
        gdb_paths = list(Path(temp_dir).rglob("*.gdb"))
        if len(gdb_paths) != 1:
            raise ValueError(f"Expected exactly one file geodatabase in {pad_zip_path.name}, found {len(gdb_paths)}.")
        layer_name = _resolve_layer_name(gdb_paths[0])
        table = gpd.read_file(gdb_paths[0], layer=layer_name, columns=["Own_Type", "Mang_Name"])

    own_type = table["Own_Type"].fillna("").str.strip().str.upper()
    mang_name = table["Mang_Name"].fillna("").str.strip().str.upper()
    table["INC_Field"] = None
    # Designation boundaries count as Federal only when the Forest Service manages them.
    designation_forest_service = (
        (own_type.eq("DESG") | own_type.str.contains("DESIGNATION"))
        & (mang_name.eq("USFS") | mang_name.str.contains("FOREST SERVICE"))
    )
    table.loc[own_type.eq("FED") | own_type.str.contains("FEDERAL") | designation_forest_service, "INC_Field"] = 25
    table.loc[table["INC_Field"].isna() & (own_type.eq("STAT") | own_type.str.contains("STATE")), "INC_Field"] = 31
    table.loc[table["INC_Field"].isna() & (own_type.eq("LOC") | own_type.str.contains("LOCAL")), "INC_Field"] = 32
    table = table.loc[table["INC_Field"].notna(), ["INC_Field", "geometry"]].copy()
    if table.empty:
        raise ValueError(f"No qualifying public-land or Forest Service features were found in {pad_zip_path.name}.")
    table["INC_Field"] = table["INC_Field"].astype("int16")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    _clear_shapefile(args.output_path)
    table.to_file(args.output_path, driver="ESRI Shapefile")
    print(args.output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
