# pipeline

Pipeline orchestration: wraps prepared parcel tables in `OwnershipDataset`, runs classification, deduplication and grouping, overrides, landcover distribution, final output and raster outputs. Input preparation lives in `input_parcels`.

## Layout

- `__init__.py` - public exports (`from pipeline import ...`)
- `src\scripts` - `orchestrator.py` (`OwnershipPipelineOrchestrator`) and the runnable scripts `state_production.py`, `state_smoke.py`, `stitch_encoded.py`, `aws_state_relay.py`, `local_state_batch.py`, `pipeline_monitor.py`. Thin launchers with the original names (`run_state_production.py`, `run_state_smoke.py`, `run_stitch_encoded_raster.py`, `run_aws_state_relay.py`, `run_local_state_batch.py`, `monitor_pipeline_log.py`) stay at the repo root and are the documented way to run them.
- `src\helpers` - `dataset.py`, `logging.py`, `spatial\` (raster, landcover, forest acres, stitching), `tabular\` (overrides, final output)
- `src\schemas` - `settings.py` (`RuntimeSettings`)
- `tests`

Run tests from `packages\`: `python -m pytest pipeline -q --no-header`

## Working pattern

1. Read source data once.
2. Wrap working tables in `OwnershipDataset`.
3. Run direct spatial and tabular helpers from the orchestrator.
4. Keep intermediate work in memory until an explicit output write is needed.
5. Keep package data in JSON resources rather than large generated Python structures.

## Code style

- prefer direct helper functions over thin wrappers
- avoid duplicate loaders and repeated lookup tables
- keep output metadata explicit; encoding dictionaries and symbology groups live in `shared` resources

## Storage direction

This package is written so runtime logic stays separate from storage connectors. The long-term source of truth is the SharePoint production library under `FFRC_PROJ/Shared Documents/OWNERSHIP_MAP_VH/PRODUCTION`, but the current production bridge is still the root-level `..\..\run_aws_state_relay.py` launcher (implementation in `src\scripts\aws_state_relay.py`) while SharePoint auth remains blocked.

## Final deliverable contract

The root relay supports two-phase intake. `python run_aws_state_relay.py --year 2015 --prepare-only`
extracts, prepares, validates, and readability-scans the previous 49 jurisdictions
(AK/HI excluded, DC included), without AWS calls. Successful state inputs and their
`prepared_input.json` manifests persist under `outputs\2015\prepared_inputs\<STATE>`.
The development batch stops at its first state failure; later states are not
attempted. Verified successes
are reused on restart; stale or damaged saved inputs fail without being overwritten.
The manifest records archive identity, preparation-helper SHA256, schema/counts,
GDB file checksums, and skip ranges. Mixed sources require explicit selection.
An explicitly approved compatibility review can refresh the manifest after
archive, schema/count, skip-range, and full GDB-checksum validation, without
rewriting the GDB. `compatibility_validation.original_provenance` preserves the
original provenance; the review records its reason/time and retains the original
preparation timestamp. Helper-hash mismatches are not bypassed automatically.
Failures include safe reason/message fields, county context, and affected counts
when available in JSON, console, and monitor, without arbitrary exception payloads.

`python monitor_pipeline_log.py outputs\2015\local_preparation_<timestamp>.json --local-preparation --watch 2`
shows ready/failed totals, county imports, and scan chunk/window progress.
Later, `--prepared-gdb-root outputs\2015\prepared_inputs` requires all selected
inputs to be ready before contacting AWS. Production verifies each uploaded
manifest with `--prepared-input-manifest`, reuses the saved skip ranges, and
does not repeat compilation or readability scanning. Spatial preprocessing remains
on AWS. The operator manages the instance lifecycle; runtime/reference deployment
is separate. The legacy just-in-time relay is unchanged.

State input preparation (GDB compile, validation, parcel table assembly) lives in `input_parcels`; see its README.

Production state output is packaged as `outputs\<year>\<STATE>\<STATE>.zip`.

Each package contains exactly:

- the full data table (`<STATE>_Full_Data_Table.csv`; see the root README for its columns)
- the join-index raster
- the final encoded raster
- the production log

Repo tests and intermediate rasters such as cropped landcover or temporary OWNCD work files are not bundled.

## Raster grid contract

State runners pass county-derived state boundaries to
`rasterize_parcel_join_index`. The grid covers the full boundary rectangle,
rounded outward to the prepared landcover pixel grid. Ownership remapping,
landcover distribution, and PAD/tribal overlays reuse that grid, including
state territory without parcels. National stitching masks out-of-state pixels.

`read_state_boundaries` shares the county geometry and state FIPS lookup between
state production, smoke runs, and national stitching.
`crop_landcover_to_join_index` preserves the join-index grid and pads any area
beyond the landcover extent with declared reference nodata. The rasterization
helper keeps its parcel-bounds compatibility path when no state boundary is given.
