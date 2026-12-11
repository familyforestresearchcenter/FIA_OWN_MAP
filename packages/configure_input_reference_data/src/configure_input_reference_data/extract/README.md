# extract

Decides which public file to fetch for a year. Each module returns `ResolvedAsset` records (dataset key, URL, source version, relative path); none of them download or read data. `helpers.resolve.resolve_reference_bundle` combines them and `helpers.downloader` fetches the files.

| Module | Function | Dataset keys | Source |
|---|---|---|---|
| `nlcd.py` | `resolve_nlcd(year, json_fetcher=, logger=)` | `nlcd_land_cover`, `nlcd_confidence` | MRLC `/view/facetjs` feed and bundle paths |
| `tcc.py` | `resolve_tcc(year, text_fetcher=, logger=)` | `tcc_primary`, `tcc_standard_error` | Forest Service TCC download page |
| `pad.py` | `resolve_pad(year, logger=)` | `pad_us` | ScienceBase `catalog/file/get/<item_id>?name=<file>` for PAD-US 1.4–2.1; PAD-US 3.0+ (2022–2025) sit behind a captcha, so the asset is `manual_download` |
| `tribal.py` | `resolve_tribal()` | `tribal_lands` | BIA AIAN-LAR feature service (GeoJSON) |

## Behavior

- **NLCD and TCC** read a live listing, so they accept injectable fetchers for tests. They raise `ValueError` when the year's file cannot be found.
- **PAD** maps the year to a PAD-US release: 2016-17 `1.4`, 2018-19 `2.0`, 2020-21 `2.1`, 2022-23 `3.0`, 2024 `4.0`, 2025 `4.1`. Any other year raises `ValueError`.
- **Tribal** is not year-specific; it always points at the live service.
- Relative paths use the bucket layout `nlcd\land_cover`, `nlcd\confidence`, `tcc\primary`, `tcc\standard_error`, `pad`, `tribal`.

## Adding a dataset

1. Add `<name>.py` here with a `resolve_<name>` function that returns `ResolvedAsset`.
2. Add its assets to the tuple in `helpers\resolve.py`.
3. Add log definitions in `helpers\logging.py` if it needs its own events.
4. Add a unit test that uses an injected fetcher instead of the network.
