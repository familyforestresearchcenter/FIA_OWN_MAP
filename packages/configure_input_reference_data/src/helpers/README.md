# helpers

Business logic for the package's scripts: per-dataset resolvers and transforms, plus shared plumbing. The data types (`ResolvedAsset`, `ReferenceBundle`) live in `..\schemas\models.py`.

| Module | Purpose |
|---|---|
| `nlcd.py`, `tcc.py`, `pad.py`, `tribal.py` | Per-dataset `resolve_*` functions (see the package README) |
| `pad_overlay.py`, `landcover.py` | `build_pad_overlay` and `build_landcover_asset` transforms (see the package README) |
| `resolve.py` | `resolve_reference_bundle(year)` combines the dataset resolvers into one bundle; rejects years outside `1985-2025` |
| `downloader.py` | `download_reference_bundle(bundle, output_root, overwrite=, dry_run=)` stages each asset and writes `reference_manifest.json` |
| `zip_archive.py` | `open_zip(path)` opens a zip, raising a clear `ValueError` when a download was really an HTML page |
| `manual_download.py` | `wait_for_browser_download(asset)` for `manual_download` assets (PAD-US 2022–2025): opens the captcha page, waits for the zip in `~\Downloads`, and the downloader then validates and moves it into place. Non-interactive runs fail with the URL and expected path |
| `reference_manifest.py` | Manifest lookups for the transforms and runners, and the repo-root path constants |
| `fetch.py` | `fetch_json`, `fetch_text` and the `USER_AGENT` string |
| `logging.py` | `PACKAGE_NAME`, `LogDefinitions` and `default_structured_logger` |

## Downloader

- Each asset is written to `<output_root>\<year>\<relative_path>`.
- Existing files are kept (status `existing`) unless `overwrite=True`; with `dry_run=True` nothing is downloaded (status `planned`).
- Downloads stream to a `.part` file and are renamed only on success.
- Zip assets must start with a zip signature and GeoJSON assets with `{` or `[`; an HTML error page raises `ValueError`.
- An injectable `downloader` callable keeps tests off the network.

## reference_manifest

| Name | Meaning |
|---|---|
| `REPO_ROOT` | Repository root, found from this file's location |
| `REFERENCE_DOWNLOAD_ROOT` | `REPO_ROOT\data\reference_layers` |
| `resolve_reference_year(year)` | The given year, or the latest downloaded year when `None` |
| `reference_manifest_path(year)` | Path of that year's manifest |
| `reference_asset_path(year, dataset_key)` | Local path recorded for the asset; `ValueError` if missing |
| `latest_reference_asset_path(dataset_key)` | Newest existing asset across years, or `None` |

Tests override `REFERENCE_DOWNLOAD_ROOT` with `monkeypatch.setattr`.

## Logging

`PACKAGE_NAME` is `configure_input_reference_data`. Each stage (bundle, NLCD, TCC, PAD, download) has started, completed, failed and timing definitions. Debug events are off by default and the CLI enables them.

`logged_stage(logger, stage_name, events, details)` is a context manager that emits those events for a stage: started on entry, completed and timing on success (the body sets `stage.row_count` and `stage.details`), or failed on any exception, which is re-raised. `StageEvents` groups a stage's four definitions (`NLCD_EVENTS`, `TCC_EVENTS` and `PAD_EVENTS` so far; the other stages still emit by hand until their modules are simplified).
