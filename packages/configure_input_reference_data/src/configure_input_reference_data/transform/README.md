# transform

Builds the prepared inputs from files that `extract` downloaded. Each module reads `data\reference_layers\<year>\reference_manifest.json`, so run the extract step for the year first.

| Module | Console script | Reads | Writes |
|---|---|---|---|
| `pad.py` | `build-pad-public-fs-overlay` | `pad_us` | `data\pad_public_fs_overlay.shp` |
| `landcover.py` | `build-landcover-tcc10-asset` | `nlcd_land_cover`, `tcc_primary` | `data\landcover_nlcd<year>_tcc<year>_forest10.tif` |

Both accept `--year` (default: latest downloaded year) and `--output-path`. For a non-current year, write beside its bucket so the shared 2025 file is not replaced, for example `--output-path data\reference_layers\<year>\prepared\pad_public_fs_overlay.shp`.

Tribal lands and county boundaries have no transform: the runners use the downloaded tribal GeoJSON directly, and county data is not produced by this package.

## PAD public-land overlay

1. Extracts the single file geodatabase from the PAD-US zip and finds the layer that has `Own_Type` and `Mang_Name`.
2. Recodes into `GOV_Flag` (accepts PAD codes or full names, case-insensitive):

| Match | `GOV_Flag` |
|---|---|
| `Own_Type` Federal (`FED`), or `Mang_Name` Forest Service (`USFS`) with any `Own_Type` | `2` |
| `Own_Type` State (`STAT`) | `3` |
| `Own_Type` Local (`LOC`) | `4` |

3. Drops all other features, keeps only `GOV_Flag` and geometry, and writes a shapefile (old sidecar files are cleared first).
4. Fails before overwriting when nothing qualifies.

Source geometry is not repaired; invalid geometries in the source are carried through.

## Landcover raster

1. Opens the NLCD and TCC rasters from their zips.
2. Warps TCC onto the NLCD grid and works block by block.
3. Where canopy is at least 10 (values 254 and 255 and nodata are excluded), recodes these NLCD classes and leaves all others unchanged:

| NLCD | Output | Meaning |
|---|---|---|
| 52 | 101 | Shrub to forest |
| 71 | 102 | Grassland to forest |
| 81 | 103 | Hay to forest |
| 95 | 104 | Emergent wetland to forest |
| 31 | 105 | Barren to forest |

## Adding a transform

1. Add a module with a `main()` that uses `reference_asset_path` and `resolve_reference_year` from `helpers.reference_manifest`.
2. Add a console script in `pyproject.toml`.
3. Test it against synthetic fixtures and `monkeypatch` `REFERENCE_DOWNLOAD_ROOT` (see `tests\unit\test_prepared_reference_builders.py`).
