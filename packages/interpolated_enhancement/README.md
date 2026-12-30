# interpolated_enhancement

Builds enhanced forest-ownership rasters from the stitched encoded raster (`outputs\2025\stitched\US_Final_Encoded.tif`). Additive package: it reads the encoded raster and public `pipeline` encoding resources and never modifies them.

## Layout

- `__init__.py` - public exports (`from interpolated_enhancement import ...`)
- `src\helpers` - `collapse_forest.py`, `gap_sizes.py`, `idw.py`, `evaluate.py`, `state_counts.py`, `validation_raster.py`, `validation_common.py`, `logging.py`
- `src\resources` - packaged JSON (`collapsed_forest_classes.json`, `default_gap_size_distribution.json`, `validation_classes.json`)
- `src\schemas` - empty (no data contracts yet)
- `config` - `issues.csv` issue registry
- `docs`, `tests`
- Entry points live in `src\scripts` (`collapse_forest_raster.py`, `measure_gap_sizes.py`, `make_validation_raster.py`, `interpolate_unknown_forest.py`, `state_class_counts.py`). Run from `packages\`: `python -m interpolated_enhancement.src.scripts.<name> [args]`. Relative default paths resolve against the repo root. No root launchers.

Run tests from `packages\`: `python -m pytest interpolated_enhancement -q --no-header`

## Stages

1. **Collapse** (`collapse_encoded_raster`, runner `collapse_forest_raster`): maps the 234 encoded values to 10 uint8 classes through a 256-entry lookup table, processed block-wise with bounded memory.

| Value | Class | Color |
| --- | --- | --- |
| 1-6 | Family, Corporate, Federal, State, Local, Tribal Forest | existing curated symbology colors |
| 7 | Unknown Forest (Missing Attributes): forest with ownership code -99 | #E600A9 |
| 8 | Unknown Forest (No Parcel Coverage): forest with ownership code -98 | #F2A6D8 (proposed, may change) |
| 9 | Non Forest (ownership-agnostic, includes unknown-landcover codes) | #FFFFFF |
| 10 | Water (ownership-agnostic) | #828282 |

The class map is derived at runtime from `shared.src.helpers.encodings.final_encoded_codes()`; class names and colors live in `src/resources/collapsed_forest_classes.json`. Value 0 is nodata.

## Outputs

Default run (from `packages\`): `python -m interpolated_enhancement.src.scripts.collapse_forest_raster [--overwrite]`

- `outputs\2025\stitched\US_Final_Collapsed_Forest.tif`: GTiff uint8, nodata 0, zstd, tiled (non-tiled below 16 px).
- `US_Final_Collapsed_Forest_dictionary.csv`: `Class_Value,Map_Class,Color,Source_Raster_Values`.
- `US_Final_Collapsed_Forest_log.json`: structured log (ERROR/WARN/DEBUG, metrics separate, `elapsed_seconds` on stage and operation completion).

The output is written to a `.partial` file, verified (every nonzero input value maps, per-class output counts equal per-class input sums, nodata preserved, pixelwise lookup equality), and only then moved into place. An existing output is never replaced without `--overwrite`.

## Validation raster (throwaway, never production)

Scores later interpolation methods against known labels. It copies the collapsed raster, cuts synthetic clustered gaps into **Family, Corporate, State and Local forest only** (classes 1, 2, 4, 5; Federal and Tribal are assumed fully mapped by the PAD-US and tribal overlays and are never held out) and marks them with reserved class **11** `Held-out (synthetic gap)` (#FFFF00, defined in `src/resources/validation_classes.json`; the collapsed dictionary is untouched). Non Forest, Water, unknown (7/8), and nodata are never replaced. The production raster is only read.

1. **Measure gap sizes** (`measure_unknown_gap_sizes`, runner `measure_gap_sizes [--window col_off,row_off,width,height] [--overwrite]`): pixel-weighted size distribution of 8-connected components of classes 7 and 8 merged, labelled in full-width bands (default 512 rows) and joined exactly across band seams with union-find. Writes `gap_size_distribution` JSON (log10-spaced half-decade bins: component count, pixel count, pixel share) to `outputs\2025\stitched\validation\US_Final_Collapsed_Forest_gap_size_distribution.json`. A coarse bundled default (`src/resources/default_gap_size_distribution.json`) is used when no measured file is passed.
2. **Make the validation raster** (`make_validation_raster`, runner `make_validation_raster [--seed N] [--holdout-fraction F] [--window ...] [--size-distribution FILE] [--overwrite]`) writes, in `outputs\2025\stitched\validation\`, `US_Final_Collapsed_Forest_validation_s<seed>.tif`, `_truth.tif` (uint8, original class 1-6 at held-out pixels, 0 elsewhere), `_manifest.json`, `_dictionary.csv`, and `_log.json`. Existing outputs are never replaced without `--overwrite`; files are written as `.partial`, verified, then moved into place.

Generation rules:

- **Shape / size sampling**: plain discs (no irregular shapes). Size bins are drawn by COUNT weight (`pixel_share / mean bin area`, mean area computed under the cap), then area log-uniform inside the bin, capped at `max_patch_area_px` (default 200000). This makes the expected PIXEL mass per bin equal the requested pixel share (drawing by pixel share would be size-biased). A bin straddling the cap is truncated but keeps its full share.
- **Tiles**: `tile_size` core windows (default 2048) read with a halo of `ceil(sqrt(max_area/pi)) + buffer + 2` pixels. Each tile is planned independently with `np.random.default_rng([seed, tile_row, tile_col])` (tile indices are relative to the window), so results are reproducible and parallelizable. Patches lie wholly inside their tile core, kept 1 px from its edge.
- **Buffer / separation**: a patch plus `buffer_px` (default 30) never touches existing 7/8/11 or nodata (pixels outside the window count as nodata), checked with a Euclidean distance transform; patch centres must be farther apart than `r1 + r2 + 2`, so patches never overlap or touch, within or across tiles.
- **Per-class slots (replaces rejection quotas)**: per tile and owner class, the number of patch slots is Poisson(`holdout_fraction` x class known-forest pixels in the tile core / count-weighted mean patch area). Nothing is rejected for exceeding a quota, so large patches are kept; slots are placed largest first, each with up to `placement_tries` (default 20) random centres at the same size. Tradeoff: per-tile totals are random and a large patch can overshoot a small tile's target (reported under `sampling.tile_overshoot`: max held/target ratio, tiles over 2x, max patch area), while the aggregate fraction is unbiased and results stay deterministic per seed and tile-independent. Rejections are tallied per bin as edge, buffer, overlap; unplaced = sampled - accepted.
- **Stratification caveat**: the class quota applies to patch centres only. A large patch centred in contiguous Federal land holds mostly Federal pixels (and discs are clipped to known forest), so per-class holdout rates drift from the target; holdout_rate_by_class reports the achieved rate per class.
- **Fill tolerance**: if the achieved fraction is below `min_fill_ratio` (0.8) x target, `VALIDATION_UNDERFILLED` (WARN) is logged and `is_underfilled` is set in the manifest; integrity violations fail.
- **Verification**: pixels differing from the source are exactly the truth-marked pixels, all were class 1-6 and are 11 in the output, truth equals the source there, manifest class totals equal the truth raster, and no two patches touch (KD-tree check on manifest centres and radii).
- **Manifest**: seed, parameters, window, relative source name, output transform, size-distribution reference, per-patch records (id, tile, centre row/col and x/y in the raster CRS, target area, radius, disc area, actual `held_out_px`), per-class totals, `holdout_rate_by_class`, achieved fraction, and a `sampling` block (per bin requested vs achieved pixel share, sampled/accepted/unplaced/rejected by reason, tile overshoot). The manifest is EVALUATOR-SIDE ONLY (`evaluator_side_only: true`): it reveals held-out locations and class totals, so never give it to an interpolation method. Per-patch class counts are intentionally not stored. No absolute paths are written. The source raster must not already contain class 11.

## Interpolation (IDW fill)

`fill_unknown_forest`, runner `interpolate_unknown_forest [--input-path P] [--output-dir D] [--truth TRUTH.tif] [--power 2] [--max-distance-px 500] [--tile-size 1024] [--workers 1] [--window ...] [--overwrite]`.

Each unknown pixel (classes 7, 8, and 11 on a validation raster) takes the donor class (1, 2, 4, 5: Family, Corporate, State, Local) with the largest summed `1 / distance^power` weight inside `max_distance_px` (radius-limited indicator IDW, computed per class with FFT convolution). Federal (3) and Tribal (6) are never donors or predictions (v2) and are left unchanged. Single pass, so only original known pixels donate. Classes 3, 6, 9, 10 and nodata neither donate nor block, ties go to the lowest class, and a target with no donor in range keeps its class (counted as `unfilled_pixels`). Tiles read a halo of `max_distance_px`, so results do not depend on `--tile-size` or `--workers`.

Writes `<stem>_idw.tif` and `<stem>_idw_log.json` to `outputs\2025\stitched\interpolation\` (default input is the collapsed raster; existing outputs need `--overwrite`). With `--truth` (the validation truth raster) it also writes `<stem>_idw_score.json`: accuracy, per-class recall and a confusion matrix over the held-out pixels (rows true class 1-6, columns filled class plus column 11 for unfilled; unfilled counts as wrong). Use `--tile-size 4096 --workers 6` for the full national raster (about 43 minutes, roughly 3 GB per worker). See `docs\v1_idw_model_report.md` for the v1 results and limits.

## Next steps

Tuning, additional candidate models and their comparison are scoped in `docs\v1_idw_model_report.md` (section "Next steps"). Not started.

## Logging

Event definitions, metric names, and the issue registry (`config\issues.csv`, strict unknown-code failure) are owned by this package in `logging.py`. `config\issues.csv` is resolved from the source tree, so only source-tree or editable installs are supported (it is not packaged into wheels).

## Tests

`python -m pytest interpolated_enhancement -q --no-header` (from `packages\`)
