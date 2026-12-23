# configure-input-reference-data

Prepares the reference inputs the ownership pipeline reads at run time. It works in two steps:

1. **Extract** - resolve the public source files for a year (NLCD, TCC, PAD-US, tribal lands), download them, and write a manifest.
2. **Transform** - turn the downloaded files into the prepared inputs the runners use (the PAD public-land overlay and the forest-recoded landcover raster).

```text
public sources --extract--> data\reference_layers\<year>\  --transform--> data\ (prepared inputs)
                             + reference_manifest.json
```

## Layout

```text
configure_input_reference_data\
  src\
    scripts\    entry points: cli.py (download), build_pad_overlay.py, build_landcover_asset.py
    helpers\    business logic: per-dataset resolvers, downloads, manifest, transforms, logging
    schemas\    data contracts: models.py (ResolvedAsset, ReferenceBundle)
  tests\unit\
```

| Helper | Role | Touches network | Touches data files |
|---|---|---|---|
| `nlcd`, `tcc`, `pad`, `tribal` | Decide which file to fetch for a year; return `ResolvedAsset` records | NLCD and TCC listings only | No |
| `resolve`, `downloader`, `manual_download`, `reference_manifest`, `fetch`, `zip_archive`, `logging` | Bundle assembly, downloads, manifest lookup, logging | Downloads | Writes the manifest |
| `pad_overlay`, `landcover` | Recode and filter downloaded data into prepared inputs | No | Reads downloads, writes prepared inputs |

Scripts call helpers; helpers use schemas. Detail on the helpers is in `src\helpers\README.md`.

### Resolvers

| Module | Function | Dataset keys | Source |
|---|---|---|---|
| `nlcd.py` | `resolve_nlcd(year, json_fetcher=, logger=)` | `nlcd_land_cover`, `nlcd_confidence` | MRLC `/view/facetjs` feed and bundle paths |
| `tcc.py` | `resolve_tcc(year, text_fetcher=, logger=)` | `tcc_primary`, `tcc_standard_error` | Forest Service TCC download page |
| `pad.py` | `resolve_pad(year, logger=)` | `pad_us` | ScienceBase `catalog/file/get/<item_id>?name=<file>` for PAD-US 1.4–2.1; PAD-US 3.0+ (2022–2025) sit behind a captcha, so the asset is `manual_download` |
| `tribal.py` | `resolve_tribal()` | `tribal_lands` | BIA AIAN-LAR feature service (GeoJSON) |

- **NLCD and TCC** read a live listing, so they accept injectable fetchers for tests. They raise `ValueError` when the year's file cannot be found.
- **PAD** maps the year to a PAD-US release: 2016-17 `1.4`, 2018-19 `2.0`, 2020-21 `2.1`, 2022-23 `3.0`, 2024 `4.0`, 2025 `4.1`. Any other year raises `ValueError`.
- **Tribal** is not year-specific; it always points at the live service.
- Relative paths use the bucket layout `nlcd\land_cover`, `nlcd\confidence`, `tcc\primary`, `tcc\standard_error`, `pad`, `tribal`.

To add a dataset: add `<name>.py` in `helpers\` with a `resolve_<name>` function that returns `ResolvedAsset`, add its assets to the tuple in `helpers\resolve.py`, add log definitions in `helpers\logging.py` if it needs its own events, and add a unit test that uses an injected fetcher.

### Transforms

Each transform reads `data\reference_layers\<year>\reference_manifest.json`, so run the download step for the year first. Tribal lands and county boundaries have no transform: the runners use the downloaded tribal GeoJSON directly, and county data is not produced by this package.

| Helper | Entry point | Reads | Writes |
|---|---|---|---|
| `pad_overlay.py` | `build-pad-public-fs-overlay` | `pad_us` | `data\pad_public_fs_overlay.shp` |
| `landcover.py` | `build-landcover-tcc10-asset` | `nlcd_land_cover`, `tcc_primary` | `data\landcover_nlcd<year>_tcc<year>_forest10.tif` |

For a non-current year, write beside its bucket so the shared 2025 file is not replaced, for example `--output-path data\reference_layers\<year>\prepared\pad_public_fs_overlay.shp`.

**PAD public-land overlay**

1. Extracts the single file geodatabase from the PAD-US zip and finds the layer that has `Own_Type` and `Mang_Name`.
2. Recodes into `GOV_Flag` (accepts PAD codes or full names, case-insensitive):

| Match | `GOV_Flag` |
|---|---|
| `Own_Type` Federal (`FED`), or `Mang_Name` Forest Service (`USFS`) with any `Own_Type` | `2` |
| `Own_Type` State (`STAT`) | `3` |
| `Own_Type` Local (`LOC`) | `4` |

3. Drops all other features, keeps only `GOV_Flag` and geometry, and writes a shapefile (old sidecar files are cleared first).
4. Fails before overwriting when nothing qualifies. Source geometry is not repaired; invalid geometries are carried through.

**Landcover raster**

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

To add a transform: add a helper with a function that uses `reference_asset_path` and `resolve_reference_year` from `helpers\reference_manifest.py`, add a thin `scripts\` entry point for it, register a console script in `pyproject.toml`, and test it against synthetic fixtures with `monkeypatch` on `REFERENCE_DOWNLOAD_ROOT` (see `tests\unit\test_prepared_reference_builders.py`).

## Quick start

Run from the repository root with `packages\` and `packages\ownership_shared\src` on `PYTHONPATH`.

```powershell
$env:PYTHONPATH = 'packages;packages\ownership_shared\src'

# 1. Extract: download the year's source files and write the manifest
python -m configure_input_reference_data.src.scripts.cli --year 2025

# 2. Transform: build the prepared inputs
python -m configure_input_reference_data.src.scripts.build_pad_overlay --year 2025
python -m configure_input_reference_data.src.scripts.build_landcover_asset --year 2025
```

The console scripts `configure-input-reference-data`, `build-pad-public-fs-overlay` and `build-landcover-tcc10-asset` point at the same entry points when the package is installed.

Run the transforms from the repository root: manifest asset paths are repo-relative.

## Command reference

| Command | Option | Default | Meaning |
|---|---|---|---|
| `configure-input-reference-data` | `--year` | required | Reference year to resolve and download |
| | `--output-root` | `data\reference_layers` at the repo root | Folder that receives `<year>\` buckets |
| | `--overwrite` | off | Re-download files that already exist |
| | `--dry-run` | off | Resolve and write the manifest without downloading (status `planned`) |
| `build-pad-public-fs-overlay` | `--year` | latest downloaded year | Year bucket to read |
| | `--output-path` | `data\pad_public_fs_overlay.shp` | Output shapefile |
| `build-landcover-tcc10-asset` | `--year` | latest downloaded year | Year bucket to read |
| | `--output-path` | `data\landcover_nlcd<year>_tcc<year>_forest10.tif` | Output GeoTIFF |

## Inputs and outputs

| Dataset key | Source | Extract output (under `data\reference_layers\<year>\`) | Consumed by |
|---|---|---|---|
| `nlcd_land_cover` | MRLC Annual NLCD | `nlcd\land_cover\...zip` | `landcover` |
| `nlcd_confidence` | MRLC Annual NLCD | `nlcd\confidence\...zip` | Kept for QA |
| `tcc_primary` | Forest Service TCC | `tcc\primary\...zip` | `landcover` |
| `tcc_standard_error` | Forest Service TCC | `tcc\standard_error\...zip` | Kept for QA / uncertainty |
| `pad_us` | PAD-US (ScienceBase) | `pad\PADUS*.zip` | `pad_overlay` |
| `tribal_lands` | BIA AIAN-LAR service | `tribal\bia_aian_national_lar.geojson` | Used directly by the runners |

Transform outputs go to the repository `data\` folder (gitignored). Runners also check `AWS_INPUTS\` first. County boundaries are not produced here.

## Manifest

`data\reference_layers\<year>\reference_manifest.json` records every asset: `dataset_key`, `category`, `source_version`, `filename`, `url`, `source_url`, `relative_path`, `file_format`, `notes`, `local_path`, `status` (`downloaded`, `existing` or `planned`) and `bytes_written`. The transforms and `helpers.reference_manifest` look assets up by `dataset_key`.

## Limits and known gaps

- Years outside `1985-2025` are rejected. PAD-US releases are wired for `1.4` (2016-17), `2.0` (2018-19), `2.1` (2020-21), `3.0` (2022-23), `4.0` (2024) and `4.1` (2025); other years raise `ValueError` from `helpers\pad.py`.
- Tribal lands always use the live public BIA layer, not a year-specific release.
- Downloads are checked for zip/GeoJSON signatures so an HTML error page is not saved as data.
- The transforms need `geopandas`, `numpy` and `rasterio`.

## Logging

Structured logs (`PACKAGE_NAME = configure_input_reference_data`) are written for bundle resolution, each dataset resolution, and the download, each with a started, completed, failed and timing event. The CLI writes them under `--output-root`.

## Tests

Run from `packages\` so the test `conftest.py` can put every package on the import path:

```powershell
cd packages
python -m pytest configure_input_reference_data -q
```
