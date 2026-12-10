# configure-input-reference-data

Downloads the reference layers needed for a given year and writes a manifest under `data\reference_layers\<year>\`.

## Sources

1. Annual NLCD land cover and land cover confidence from MRLC public feeds and bundle downloads
2. TCC primary and TCC standard error from the Forest Service download page
3. PAD-US national geodatabase matched to the requested year
4. BIA AIAN-LAR tribal lands as GeoJSON

## Notes

- PAD direct national downloads are wired for `1.4`, `2.0`, `2.1`, `3.0`, `4.0`, and `4.1`
- years `2009-2015` still raise because those PAD windows are not exposed through the same direct national download path
- tribal data currently uses the live public BIA layer rather than year-specific releases
- the package now emits structured logs for bundle resolution and download failures as well as successful runs

## CLI

```powershell
python -m configure_input_reference_data.cli --year 2024
```

## Console scripts

```powershell
configure-input-reference-data --year 2024
build-pad-public-fs-overlay --year 2024
build-landcover-tcc10-asset --year 2024
```

## Layout

- `extract\` - resolves the NLCD, TCC, PAD and tribal source files for a year (`nlcd`, `tcc`, `pad`, `tribal`)
- `transform\` - builds prepared inputs from the downloaded files (`pad_public_fs_overlay`, `landcover_tcc10_asset`)
- `helpers\` - shared plumbing: bundle resolution, downloads, manifest lookup, fetch, models and logging

## Download routes

1. NLCD current-release downloads resolve from MRLC's public `/view/facetjs` feed and `/downloads/sciweb1/shared/mrlc/...` bundle paths
2. PAD resolves from ScienceBase's public `catalog/file/get/<item_id>?name=<filename>` route rather than the older file-manager endpoint
3. TCC and tribal download directly
