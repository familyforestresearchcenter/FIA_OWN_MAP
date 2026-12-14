from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from ownership_shared.schemas.government_flag import FEDERAL_FLAG, GOV_FLAG_COL, LOCAL_FLAG, STATE_FLAG
from ..helpers.reference_manifest import REPO_ROOT, reference_asset_path, resolve_reference_year
from ..helpers.zip_archive import open_zip


OUTPUT_PATH = REPO_ROOT / "data" / "pad_public_fs_overlay.shp"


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


def _matches(values: pd.Series, code: str, name: str) -> pd.Series:
    return values.eq(code) | values.str.contains(name)


def classify_owner(own_type: pd.Series, mang_name: pd.Series) -> pd.Series:
    """Return the GOV_Flag (2 federal, 3 state, 4 local) per feature, or 0 when not public land.

    Forest Service management makes a feature federal regardless of its owner type.
    """
    own = own_type.fillna("").str.strip().str.upper()
    mang = mang_name.fillna("").str.strip().str.upper()
    codes = np.select(
        [_matches(own, "FED", "FEDERAL") | _matches(mang, "USFS", "FOREST SERVICE"), _matches(own, "STAT", "STATE"), _matches(own, "LOC", "LOCAL")],
        [FEDERAL_FLAG, STATE_FLAG, LOCAL_FLAG],
        default=0,
    )
    return pd.Series(codes, index=own_type.index, dtype="int16")


def main() -> int:
    args = parse_args()
    year = resolve_reference_year(args.year)
    pad_zip_path = reference_asset_path(year, "pad_us")

    with open_zip(pad_zip_path) as archive, tempfile.TemporaryDirectory() as temp_dir:
        archive.extractall(temp_dir)
        gdb_paths = list(Path(temp_dir).rglob("*.gdb"))
        if len(gdb_paths) != 1:
            raise ValueError(f"Expected exactly one file geodatabase in {pad_zip_path.name}, found {len(gdb_paths)}.")
        layer_name = _resolve_layer_name(gdb_paths[0])
        table = gpd.read_file(gdb_paths[0], layer=layer_name, columns=["Own_Type", "Mang_Name"])

    table[GOV_FLAG_COL] = classify_owner(table["Own_Type"], table["Mang_Name"])
    table = table.loc[table[GOV_FLAG_COL] > 0, [GOV_FLAG_COL, "geometry"]]
    if table.empty:
        raise ValueError(f"No qualifying public-land or Forest Service features were found in {pad_zip_path.name}.")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    _clear_shapefile(args.output_path)
    table.to_file(args.output_path, driver="ESRI Shapefile")
    print(args.output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
