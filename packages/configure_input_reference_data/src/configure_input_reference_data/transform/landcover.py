from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from ..helpers.reference_manifest import REPO_ROOT, reference_asset_path, resolve_reference_year
from ..helpers.zip_archive import open_zip


TCC_THRESHOLD = 10
TCC_EXCLUDED_VALUES = {254, 255}
RECODE_MAP = {
    52: 101,
    71: 102,
    81: 103,
    95: 104,
    31: 105,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the prepared landcover input from downloaded reference data.")
    parser.add_argument("--year", type=int, default=None, help="Reference year under data\\reference_layers. Defaults to the latest downloaded year.")
    parser.add_argument("--output-path", type=Path, default=None, help="Optional output GeoTIFF path.")
    return parser.parse_args()


def _tif_in_zip(zip_path: Path) -> str:
    with open_zip(zip_path) as archive:
        tif_members = [name for name in archive.namelist() if name.lower().endswith(".tif")]
    if len(tif_members) != 1:
        raise ValueError(f"Expected exactly one TIFF in {zip_path.name}, found {len(tif_members)}.")
    return f"zip://{zip_path.resolve()}!{tif_members[0]}"


def recode_block(nlcd_block: np.ndarray, tcc_block: np.ndarray, tcc_nodata: float | None) -> np.ndarray:
    """Recode NLCD classes to their forest codes where tree canopy cover is at least TCC_THRESHOLD."""
    excluded = TCC_EXCLUDED_VALUES if tcc_nodata is None else TCC_EXCLUDED_VALUES | {tcc_nodata}
    canopy_mask = (tcc_block >= TCC_THRESHOLD) & ~np.isin(tcc_block, list(excluded))
    out_block = nlcd_block.copy()
    for source_code, target_code in RECODE_MAP.items():
        out_block[canopy_mask & (nlcd_block == source_code)] = target_code
    return out_block


def _default_output_path(year: int) -> Path:
    return REPO_ROOT / "data" / f"landcover_nlcd{year}_tcc{year}_forest10.tif"


def main() -> int:
    args = parse_args()
    year = resolve_reference_year(args.year)
    nlcd_zip_path = reference_asset_path(year, "nlcd_land_cover")
    tcc_zip_path = reference_asset_path(year, "tcc_primary")
    output_path = args.output_path or _default_output_path(year)
    nlcd_dataset_path = _tif_in_zip(nlcd_zip_path)
    tcc_dataset_path = _tif_in_zip(tcc_zip_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.Env(GDAL_CACHEMAX=1024, GDAL_NUM_THREADS="ALL_CPUS", VSI_CACHE="TRUE", VSI_CACHE_SIZE=100_000_000):
        with rasterio.open(nlcd_dataset_path) as nlcd_src, rasterio.open(tcc_dataset_path) as tcc_src:
            profile = nlcd_src.profile.copy()
            profile.update(
                driver="GTiff",
                tiled=True,
                blockxsize=1024,
                blockysize=1024,
                compress="zstd",
                BIGTIFF="YES",
                NUM_THREADS="ALL_CPUS",
            )

            with WarpedVRT(
                tcc_src,
                crs=nlcd_src.crs,
                transform=nlcd_src.transform,
                width=nlcd_src.width,
                height=nlcd_src.height,
                resampling=Resampling.nearest,
                nodata=tcc_src.nodata,
            ) as tcc_vrt:
                with rasterio.open(output_path, "w", **profile) as destination:
                    for _, window in nlcd_src.block_windows(1):
                        destination.write(
                            recode_block(nlcd_src.read(1, window=window), tcc_vrt.read(1, window=window), tcc_src.nodata),
                            1,
                            window=window,
                        )

    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
