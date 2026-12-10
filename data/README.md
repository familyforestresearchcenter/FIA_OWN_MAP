# Pipeline rearchitecture prepared reference inputs

These files are the prepared reference inputs built from the yearly download bundle under `data\reference_layers\<year>\`.

Manifest asset paths may remain project-relative. The landcover builder resolves
ZIP paths when opening them through rasterio; run it from the project root.
The builders now live in `packages\configure_input_reference_data` (`transform\`);
`data\` holds only their generated outputs.

Current handoff:

| Downloaded reference asset | Consumer | Prepared input/output |
|---|---|---|
| `nlcd_land_cover` | `transform\landcover_tcc10_asset.py` | `landcover_nlcd<year>_tcc<year>_forest10.tif` |
| `tcc_primary` | `transform\landcover_tcc10_asset.py` | `landcover_nlcd<year>_tcc<year>_forest10.tif` |
| `pad_us` | `transform\pad_public_fs_overlay.py` | `pad_public_fs_overlay.shp` |
| `tribal_lands` | `run_state_smoke.py` and preprocessing readers | direct GeoJSON use |
| `tcc_standard_error` | no prepared-input builder yet | downloaded reference kept for future QA / uncertainty use |

## Production year selection

The relay forwards `--year` to `run_state_production.py`. Direct production
calls also accept it, defaulting to 2025 for existing commands. Production looks
under the project root for:

| Reference | AWS location | Local location |
|---|---|---|
| Landcover | `AWS_INPUTS\landcover_nlcd<year>_tcc<year>_forest10.tif` | `data\landcover_nlcd<year>_tcc<year>_forest10.tif` |
| PAD | `AWS_INPUTS\reference_layers\<year>\prepared\pad_public_fs_overlay.shp` | `data\reference_layers\<year>\prepared\pad_public_fs_overlay.shp` |
| Tribal | `AWS_INPUTS\reference_layers\<year>\tribal\bia_aian_national_lar.geojson` | `data\reference_layers\<year>\tribal\bia_aian_national_lar.geojson` |

AWS locations take precedence over local locations. For 2025 compatibility,
the existing shared `AWS_INPUTS` PAD/tribal files and `data\pad_public_fs_overlay.shp`
remain preferred; the old `INPUTS\Indigenous_Lands_BIA_AIAN_National_LAR.shp`
is still a final 2025 tribal fallback. Other years never use those shared files.
There is no automatic fallback to another landcover year.

`--landcover-path`, `--pad-path`, and `--tribal-path` override these defaults.
Selected references must exist before state processing starts. County and state
boundary references remain shared rather than year-selected.

Reference downloads, preparation, and deployment are separate steps. The relay
does not upload references or build missing assets. When preparing historical
PAD, pass `--output-path data\reference_layers\<year>\prepared\pad_public_fs_overlay.shp`
to avoid replacing the shared 2025 overlay. Include its shapefile sidecars when
deploying it.

## 2015 prepared inputs

- Landcover: `data\landcover_nlcd2015_tcc2015_forest10.tif`, built from 2015 NLCD and TCC.
- PAD overlay: `data\reference_layers\2015\prepared\pad_public_fs_overlay.shp`, built from the approved PAD-US 1.4 (2016) proxy.
- Tribal boundaries: `data\reference_layers\2015\tribal\bia_aian_national_lar.geojson`, downloaded from the live BIA service, not a historical 2015 release.

Source versions and proxy notes are recorded in
`data\reference_layers\2015\reference_manifest.json`. These inputs do not replace
the 2025 assets. `--year 2015` selects these prepared inputs after they and the
updated runner have been deployed to the production instance. The argument
selects a reference bundle; it does not make the PAD proxy or live tribal
boundaries historical 2015 observations.

The prepared historical PAD overlay contains 140,072 features. It retains
2,042 invalid geometries inherited from the source; no explicit geometry repair
was applied. Round-trip checks confirmed equivalent boundaries and footprints,
including the invalid features reorganized during shapefile serialization.

## PAD overlay layer

Asset: `pad_public_fs_overlay.shp`

This layer is the public-land PAD overlay used by the pipeline.

Production rule:
- keep units where the owner class was **federal**, **state**, or **local**
- also keep units where the manager was **Forest Service**

The output uses the `INC_Field` values expected by the pipeline:
- `25` = federal
- `31` = state
- `32` = local

The builder accepts full category names and the PAD codes `FED`, `STAT`, and
`LOC`, plus `USFS` for Forest Service managers. Federal ownership, federal
management, and Forest Service matches take precedence over state/local
ownership. An empty selection is rejected before replacing an existing overlay.

Stored here:
- `data\pad_public_fs_overlay.shp`

Build script (in `packages\configure_input_reference_data`):
- `transform\pad_public_fs_overlay.py`

Example:
- `build-pad-public-fs-overlay --year 2025`

Reference bundle input:
- `data\reference_layers\<year>\pad\PADUS*.zip`

## Landcover raster

Asset pattern: `landcover_nlcd<year>_tcc<year>_forest10.tif`

Inputs:
- NLCD land cover raster
- TCC raster

Reference bundle inputs:
- `data\reference_layers\<year>\nlcd\land_cover\Annual_NLCD_LndCov_<year>_*.zip`
- `data\reference_layers\<year>\tcc\primary\nlcd_tcc_conus_<year>_*.zip`

Recode rule:
- if `TCC >= 10`, recode only the NLCD classes that map to the forested recode classes in the package data files

Recodes:
- `52 -> 101` shrub to TCC forest from shrub
- `71 -> 102` grassland to TCC forest from grassland
- `81 -> 103` hay to TCC forest from hay
- `95 -> 104` emergent to TCC forest from emergent
- `31 -> 105` barren to TCC forest from barren

All other NLCD classes remain unchanged.

Build script (in `packages\configure_input_reference_data`):
- `transform\landcover_tcc10_asset.py`

Example:
- `build-landcover-tcc10-asset --year 2025`

Build steps:
- align TCC to the NLCD grid
- build a `TCC >= 10` mask
- if the NLCD class is one of the selected recode classes, assign the forest recode value
- otherwise leave the NLCD value unchanged

## Tribal reference layer

Downloaded reference file:
- `data\reference_layers\<year>\tribal\bia_aian_national_lar.geojson`

The smoke harness prefers that downloaded GeoJSON automatically and only falls back to the old `INPUTS` shapefile when no downloaded tribal layer is present.

## Accuracy notes

For the current 2025 runtime notes on Annual NLCD validation coverage and TCC
standard-error availability, see:

- `data\reference_layers\2025\ACCURACY_NOTES.md`
