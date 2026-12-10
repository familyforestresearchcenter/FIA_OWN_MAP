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
src\configure_input_reference_data\
  cli.py            configure-input-reference-data (extract) entry point
  extract\          resolve source files per dataset         -> extract\README.md
  transform\        build prepared inputs from downloads     -> transform\README.md
  helpers\          shared plumbing                          -> helpers\README.md
tests\unit\
```

| Folder | Responsibility | Touches network | Touches data files |
|---|---|---|---|
| `extract\` | Decide which file to fetch for a year | NLCD and TCC listings only | No |
| `helpers\` | Bundle assembly, downloads, manifest lookup, logging | Downloads | Writes the manifest |
| `transform\` | Recode and filter downloaded data | No | Reads downloads, writes prepared inputs |

Dependencies point one way: `transform` and `extract` use `helpers`; `helpers.resolve` uses `extract`. `cli.py` ties them together.

## Quick start

Run from the repository root with the package on the path (`pip install -e packages\configure_input_reference_data`, or set `PYTHONPATH` to `packages\ownership_shared\src;packages\configure_input_reference_data\src`).

```powershell
# 1. Extract: download the year's source files and write the manifest
configure-input-reference-data --year 2025

# 2. Transform: build the prepared inputs
build-pad-public-fs-overlay --year 2025
build-landcover-tcc10-asset --year 2025
```

The same steps work without installing the console scripts:

```powershell
python -m configure_input_reference_data.cli --year 2025
python -m configure_input_reference_data.transform.pad --year 2025
python -m configure_input_reference_data.transform.landcover --year 2025
```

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
| `nlcd_land_cover` | MRLC Annual NLCD | `nlcd\land_cover\...zip` | `transform\landcover` |
| `nlcd_confidence` | MRLC Annual NLCD | `nlcd\confidence\...zip` | Kept for QA |
| `tcc_primary` | Forest Service TCC | `tcc\primary\...zip` | `transform\landcover` |
| `tcc_standard_error` | Forest Service TCC | `tcc\standard_error\...zip` | Kept for QA / uncertainty |
| `pad_us` | PAD-US (ScienceBase) | `pad\PADUS*.zip` | `transform\pad` |
| `tribal_lands` | BIA AIAN-LAR service | `tribal\bia_aian_national_lar.geojson` | Used directly by the runners |

Transform outputs go to the repository `data\` folder (gitignored). Runners also check `AWS_INPUTS\` first. County boundaries are not produced here.

## Manifest

`data\reference_layers\<year>\reference_manifest.json` records every asset: `dataset_key`, `category`, `source_version`, `filename`, `url`, `source_url`, `relative_path`, `file_format`, `notes`, `local_path`, `status` (`downloaded`, `existing` or `planned`) and `bytes_written`. The transforms and `helpers.reference_manifest` look assets up by `dataset_key`.

## Limits and known gaps

- Years outside `1985-2025` are rejected. PAD-US releases are wired for `1.4` (2016-17), `2.0` (2018-19), `2.1` (2020-21), `3.0` (2022-23), `4.0` (2024) and `4.1` (2025); other years raise `ValueError` from `extract\pad.py`.
- Tribal lands always use the live public BIA layer, not a year-specific release.
- Downloads are checked for zip/GeoJSON signatures so an HTML error page is not saved as data.
- The transforms need `geopandas`, `numpy` and `rasterio`.

## Logging

Structured logs (`PACKAGE_NAME = configure_input_reference_data`) are written for bundle resolution, each dataset resolution, and the download, each with a started, completed, failed and timing event. The CLI writes them under `--output-root`.

## Tests

```powershell
cd packages\configure_input_reference_data
$env:PYTHONPATH = '..\ownership_shared\src;src'
python -m pytest -q
```
