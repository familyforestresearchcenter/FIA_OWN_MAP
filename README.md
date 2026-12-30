# Ownership Pipeline Refactor

This repository contains the refactored ownership mapping pipeline.

## Package layout

- `packages\input_parcels` - raw state GDB/parcel extraction and parcel table assembly
- `packages\pipeline` - orchestration, overrides, final table, and raster outputs
- `packages\classifier` - ownership classification
- `packages\deduplication_grouping` - deduplication and grouping
- `packages\shared` - shared logging and utilities
- `packages\configure_input_reference_data` - yearly reference-layer download (extract) and prepared-input builds (transform)
- `packages\reporting` - map and figure generation (research map)

## Legacy production reference

`..\Vance_Harris_May_2022` is the legacy production workspace. Keep it as a reference for the old pipeline and AWS layout, but do not treat it as part of this repository.

## Current storage direction

The long-term target is direct SharePoint access for incoming state GDBs, shared inputs, outputs, and logs. The active target folder is:

`FFRC_PROJ/Shared Documents/OWNERSHIP_MAP_VH/PRODUCTION`

The first `rclone` sign-in test reached Microsoft sign-in and then stopped at tenant consent with `AADSTS65004`. Until that is resolved, the repo still uses the local-to-AWS relay path for production-style runs.

## Smoke runs

Each root `run_*.py` / `monitor_pipeline_log.py` below is a thin launcher; the implementation lives in `packages\pipeline\src\scripts\`.

- `run_state_smoke.py --state <STATE>` runs the shared full-state smoke harness
- outputs default to `data\<STATE>_smoke_test\`
- `monitor_pipeline_log.py <log_path> --watch 10` tails the structured log
- `run_state_production.py` now prints local stage checkpoints and the matching `monitor_pipeline_log.py` watch command by default; use `--no-console-progress` to suppress that output

Structured logging is shared across packages through `packages\shared`. Issue definitions live in each package's `logging.py`.

## HUC analysis

HUC-8 watershed extraction, previews and delivery packages are not part of production. They live in `packages\ownership_huc_analysis`, which reads pipeline inputs and outputs; see its README.

## County-organized state inputs

`prepare_state_gdb` in `packages\input_parcels\...\gdb.py` runs before the production
corruption scan. An existing state GDB is schema-checked and used unchanged.
A state folder containing `Parcels_<county FIPS>.shp` and
`ParcelPoints_<county FIPS>.shp` is compiled county by county into the existing
`parcels` and `Propertypoints` layers.

Pass either form to production with `--gdb-path`. Smoke runs also accept
`--gdb-path` to override their usual state GDB. Compiled files are placed under
the run work directory's `prepared` folder; existing compiled files are not
overwritten or silently reused.

For county sources, existing nonblank `PRCLDMPID` values are preserved;
otherwise a normal key is the five-digit `FIPS` plus `:` plus the trimmed
`PARCELAPN`. Both original key fields are retained. Output feature IDs
are regenerated and are not used to join ownership records. The output keeps
the geometry and pipeline-required fields, with coordinates normalized to the
existing EPSG:4269 preprocessing CRS. Compilation does not dissolve parcels or
repair overlaps. Identified duplicate rows retain the existing behavior.

Uniqueness is checked on county-scoped parcel keys: the same APN in different
counties is allowed. When an APN-derived key refers to different polygon
geometries, every row under that key receives its own synthetic ID. Original
APNs and polygon geometry are retained; ownership is not joined using the
ambiguous key, even when matching points have consistent owner attributes.
This also makes legitimate multipart parcels with a shared APN Unknown until
independent reference overlays apply. If any row in a conflicting key group has
an explicitly supplied `PRCLDMPID`, preparation still stops before publishing
a completed GDB. All valid-key point records are
retained, including duplicates with different owner/address values. Conflicting point attributes
produce a structured warning with conflicting-key and affected-row counts,
without logging owner/address values. Existing preprocessing then keeps the
first point in source order per parcel key, matching the canonical state-GDB
workflow. This preserves existing selection behavior; it does not establish
which conflicting ownership record is correct.
Missing county counterparts are reported, not fabricated. An absent legacy
`MCAREOFNAM` field is explicitly reported and represented by empty text; other
missing required fields stop preparation, including the mailing-address block
fields `MUNITPRFX`, `MUNITNUM`, `MCITY`, `MSTATE`, `MZIP`, `MZIP4` (kept as
text; they do not feed `combined_address`, and they take part in the
conflicting-point-attribute warning only).
Missing or empty point geometry is allowed: production reads point attributes
without geometry and joins by parcel ID, not by point overlay. Usable-ID points
retain their ownership attributes even without coordinates. An
`unavailable_point_geometry` warning distinguishes missing and empty geometry
and records how many affected points were retained by ID or excluded for missing
IDs. No coordinates are invented. Nonempty wrong-type geometry still fails;
missing/empty polygon geometry remains fatal. Geometry failures report separate
missing, empty, and incompatible counts, plus incompatible type counts, in the
state log and batch failure context. The monitor displays the separate counts.
Missing FIPS values and FIPS values that disagree with the county filename
still stop preparation. Parcels with missing IDs or conflicting APN-derived
keys receive synthetic identifiers. Exact APN labels `UNK`, `WATER`, and `ROW`
(trimmed, case-insensitive) are treated as unavailable, not as parcel identifiers,
when no existing `PRCLDMPID` is supplied. Structured warnings record affected
rows and counts for each placeholder label. Other APNs remain valid when their
derived keys do not refer to different polygon geometries. Non-unique derived
keys are handled automatically without adding their APNs to the placeholder list.
Within each county, geometrically identical missing-ID polygon stacks collapse
to their first source record;
overlap alone does not collapse polygons. Each retained missing-ID polygon gets
`SYNTHETIC:<FIPS>:<one-based source row>`, repeatable for the same source ordering.
Ambiguous APN-derived keys use the same synthetic-ID format, retaining all source
rows rather than applying missing-ID stack collapse or geometry repair.
Warnings with reason `non_unique_parcel_apn` record the county, source, conflicting
key count, affected and synthetic row counts, retained row count, and
`unknown_without_point_attributes` ownership policy. No owner/address values or
unbounded key lists are logged. The prepared GDB retains each original APN
alongside its replacement ID for traceability.
Existing-ID collisions stop preparation. Invalid missing-ID polygons are repaired
with `make_valid` before stack comparison, without modifying source files.
Repairs must be valid, nonempty Polygon/MultiPolygon geometries. Boundary
Hausdorff distance in EPSG:4269 must not exceed `1e-9` degrees. Area is compared
in the CONUS equal-area CRS EPSG:5070, with positive finite areas and a maximum
change of `max(1e-6 square metres, original area * 1e-9)`. Mixed repair collections
are reduced to their polygon components only when the same guards pass.
Invalid missing-ID parcels whose repairs still fail are excluded, with one
bounded warning per source row and a county summary of reasons, counts, and
estimated source area. Before accepting a repair, a temporary GDB round trip
verifies that stored geometry remains valid. Write-unstable repairs receive at
most one `make_valid` retry, checked against the original source with the same
guards and verified through another round trip. Remaining failures are excluded
and audited separately as `geometry_repair_not_write_stable`; GDB precision is
unchanged. Guards compare the original source with each pre-write repair candidate;
round trips check stored validity, not a relaxed area tolerance.
Salvaged mixed repairs and successful write retries are also audited. Area estimates
come from invalid source geometry, not cadastral validation or unique coverage.
Unavailable estimates are counted explicitly. The monitor summarizes exclusions
and guarded salvages. Unexpected geometry-library failures and other input errors
still stop preparation; an empty parcel result cannot be published.
Already-identified polygons and source files are unchanged.

An isolated full Calhoun County check retained all 72,209 polygons, including
four distinct polygons sharing the APN label `ROW`, with no corresponding
`ROW` points. These four received unique synthetic IDs. All 14 repaired
missing-ID polygons remained valid after GDB writing within the coordinate
tolerance, and all 908 synthetic parcels remained Unknown through
classification/deduplication and grouping without reference overlays. Source APNs and files
were preserved. Structured warnings record the county, source filename, affected
count, and counts per placeholder label, including all four `ROW` records.
Conflicting explicitly supplied parcel IDs still stop preparation.
Source APNs retain their blank values or placeholder labels rather than being
replaced with invented APNs.

No spatial ownership recovery is attempted. Unidentified points are excluded,
with source, excluded, and retained counts in a structured warning. Synthetic-ID
parcels retain their geometry without point-supplied owner attributes; the existing
classifier assigns Unknown (`OWNCD=-99`) when owner fields are empty. Independent
PAD/tribal overrides remain unchanged and may supply ownership from reference data.
The source-data warning records missing-ID, collapsed, and synthetic polygon
counts without owner/address values. Append counts report rows actually written
and include normalization and synthetic-ID assignment time.
Existing state GDB passthrough is unchanged.

The isolated 2015 Kent County, Delaware check found 6,872 blank APNs among
91,816 point records; its 83,943 polygon records had complete keys. That
county input therefore retains 84,944 point records. Their 83,113 distinct keys
match 83,113 polygons, leaving 830 polygons without point-supplied owner/address
attributes. The source files remain unchanged. Among the retained points,
972 valid parcel keys have conflicting owner/address attributes across 2,735
point records. These conflicts are warned about, not rejected; existing
preprocessing selects the first point per key. The repeated isolated check
successfully compiled the county and verified source-order preservation,
first-point selection, and retention of all 83,943 polygons through the join.
The remaining state inputs have not been fully validated.

Only loose county shapefiles are compiled. Companion county ZIPs are counted
in a warning and not imported a second time; ZIP-only deliveries must be
extracted first. Mixed county files and GDBs require explicit source selection,
including Oregon's mixed 2015 delivery. Source files remain untouched, feature
counts are checked, and the staged GDB is promoted only after validation.

The relay recognizes both top-level state GDBs and state folders in yearly
archives, prepares county input locally, and uploads only the resulting GDB.
Its default archive follows `--year`; `--gdb-archive` overrides it. Preparation
logs are saved beside the downloaded state packages as timestamped
`<STATE>_input_*.json` files. The relay forwards `--year` to production, which
selects that year's prepared landcover, PAD, and tribal paths. Missing reference
inputs stop production before state processing rather than falling back to
another year. Stage the prepared inputs on the instance before launching a
historical run; the relay uploads state GDBs, not reference assets.

## State raster extent

Production and smoke runs size the raster grid from the full state's county
boundaries, not parcel bounds. Boundary coordinates are projected to the prepared
landcover CRS and rounded outward to whole landcover pixels. Parcel-free state
territory remains available for PAD and tribal overlays, or the existing
no-spatial-parcel-coverage class when no overlay applies. Parcel ownership labels
and overlay precedence are unchanged.

The state-reference shapefile maps `STATEFP` to `STUSPS`; its geometry does not
define the grid. Production accepts `--county-path` and `--state-reference-path`.
Locally, the latter defaults to
`<INPUTS>\PADUS4_0Geodatabase\tl_2022_us_state.shp`, where `<INPUTS>` is the
`OWNERSHIP_INPUTS_ROOT` environment variable or, if unset, `INPUTS\` in the repo root. AWS deployments also need
that shapefile and its sidecars under `AWS_INPUTS\tl_2022_us_state.*`, or an
explicit `--state-reference-path`.

Where a state grid extends beyond the landcover raster, the crop retains the full
grid and uses the reference's declared nodata. Missing reference coverage is not
invented. State files retain rectangular grids; national stitching masks values
outside each state's boundary. Existing outputs must be rebuilt to gain the
expanded extent; updating code or restitching old state rasters cannot add it.
The rasterization library retains parcel-bounds sizing when no `state_boundary`
is supplied.

## National stitch

`python run_stitch_encoded_raster.py --input-dir outputs\2025 --output-path outputs\2025\stitched\US_Final_Encoded.tif`

The runner masks each input to its state's county-derived boundary before the
`max` merge. It uses `<INPUTS>\tl_2020_us_county\tl_2020_us_county.shp`
for geometry and `<INPUTS>\PADUS4_0Geodatabase\tl_2022_us_state.shp` only
to map state FIPS identifiers to abbreviations. Override these inputs with
`--county-path` and `--state-reference-path`.

Each stitch also writes `<output stem>_forest_acres_by_state.csv` beside the
mosaic (`state`, `forest_pixels`, `forest_acres`, plus a `TOTAL` row). It counts
forested encodings (`is_forested`) inside each state's boundary from the state
rasters, converts pixels to acres using the raster's projected pixel size, and
logs a `forest_acres` metric per state.

Canonical state rasters are not modified. Temporary masked inputs are removed
after merging. Gap filling stays inside the combined boundary. The terminal and
JSON log report per-state masking, merge timing, fill passes, and remaining
in-boundary nodata pixels within the mosaic extent. Source-extent gaps are not
silently assigned an ownership class. The library helper retains its unmasked
behavior when no `state_boundaries` table is supplied.

When replacing an existing national raster, use a separate staging output and
validate it before replacing the final TIFF and log. Remove obsolete `.ovr` and
`.aux.xml` sidecars and regenerate previews; these files are not refreshed by
rewriting the TIFF.

## Research map

`python make_research_map.py [--raster <US_Final_Encoded.tif>] [--output-dir <dir>] [--dpi 1000]`

Thin root launcher; the implementation lives in `packages\reporting` (`python -m reporting.src.scripts.research_map` from `packages\`).

Renders the national encoded layer as a research map (PNG and PDF, no logos) in
Albers (EPSG:5070) with graticule, scale bar and legend, using the curated
symbology colors in `shared` `resources`. Defaults read
`outputs\2025\stitched\US_Final_Encoded.tif` and write to
`outputs\2025\stitched\research_map\`. State outlines come from
`<INPUTS>\census_cb_2019\cb_2019_us_state_500k.shp`.

## AWS relay runner

### Local preparation before AWS

Run the GDB work locally first:

```powershell
python run_aws_state_relay.py --year 2015 --prepare-only
python monitor_pipeline_log.py outputs\2015\local_preparation_<timestamp>.json --local-preparation --watch 2
```

This mode makes no AWS API, SSH, upload, or production calls. The archive is
processed sequentially for the previous 49 jurisdictions: exclude AK and HI,
include DC. Each state is extracted, compiled or copied, schema-checked, and
fully readability-scanned before publication. Successful inputs persist at
`outputs\2015\prepared_inputs\<STATE>\<STATE>.gdb`, with
`prepared_input.json` beside the GDB. The manifest records feature counts,
corruption skip ranges, file SHA256 checksums, and archive/preparation provenance.
Only one state's source extraction is retained at a time.

The development batch stops at the first state failure; later states remain
unattempted. Repeating the command retries
unfinished states and reuses verified successes without recompiling or rescanning.
Changed or damaged saved inputs fail validation and are not overwritten.
Changing the archive name, size, modification time, or preparation helper requires
review before those saved inputs can be reused. An operator-approved compatibility
review may refresh only the readiness manifest after checking archive identity,
schema, counts, skip ranges, and all GDB checksums. Such a review preserves the
original provenance in `compatibility_validation.original_provenance`, records
the reason and validation time, and leaves GDB bytes and the original preparation
timestamp unchanged. There is no automatic helper-hash bypass.
Missing-ID geometry repair uses
the safeguards described above. Oregon's mixed source still requires explicit
selection; no source is chosen automatically.

The local progress view shows assessed states, ready/failed counts, current phase,
county imports, and readability-scan chunk/window progress. Failure diagnostics
include a safe reason and explanatory message, county context, and affected counts
when available, in the state JSON, console, and monitor. Arbitrary third-party
exception payloads are not logged. A stopped batch is not production-ready.
The last valid snapshot can remain `running` after a hard process termination;
activity age alone does not establish a stall.

After all selected states are ready, the instance is started by the operator and
the updated production runtime and matching references must be deployed separately.
Then use:

```powershell
python run_aws_state_relay.py --year 2015 --prepared-gdb-root outputs\2015\prepared_inputs
```

Every selected state must pass readiness/provenance/checksum validation before
host discovery or any remote operation, including when using `--start-state`.
The uploaded manifest is verified again by production, which reuses its scan
ranges instead of repeating GDB compilation/readability scanning. Spatial
preprocessing still reads the prepared GDB on AWS. Saved local inputs are retained.
The original just-in-time relay path below remains available.

`run_aws_state_relay.py` is the current bridge runner for local-to-AWS production work. It auto-discovers the running EC2 host through the legacy AWS tag lookup, reads the yearly archive one state at a time, uploads each state to `/dev/shm/<STATE>`, runs `run_state_production.py` on the EC2 host, and downloads only the final state package.

Local outputs are written as:

`outputs\<year>\<STATE>\<STATE>.zip`

For example, `python run_aws_state_relay.py --year 2015` selects the 2015 archive,
output directory, and production reference paths. It requires the updated
production runner and prepared references to be deployed separately.

Direct calls to `run_state_production.py` accept `--year` and default to 2025
when omitted. `--landcover-path`, `--pad-path`, and `--tribal-path` override
individual reference selections. Existing 2025 reference locations remain
supported; the old 2024/2023 landcover fallback is no longer automatic.
County and state boundary references remain shared and can still be overridden
with `--county-path` and `--state-reference-path`. See `data\README.md` for the
year-specific layout and historical source limitations.

Each state package contains exactly:

- `\<STATE>_Full_Data_Table.csv`
- `\<STATE>_join_index.tif`
- `\<STATE>_Final_Encoded.tif`
- `\<STATE>_pipeline_log.json`

Repo tests and intermediate work files are not bundled.

`\<STATE>_Full_Data_Table.csv` is the only table written (there is no reduced
table). Columns, in order: `PRCLDMPID`, `FIPS`, `STATE_FIPS`, `STATE`,
`PARCELAPN`,
`CENTROID_LONG_EPSG4269`, `CENTROID_LAT_EPSG4269`, `PARCEL_AREA` (acres),
`COUNTY_FIPS`, `COUNTY_NAME`, `IL_Flag`, `GOV_Flag`, `OWN1`, `OWN2`,
`MCAREOFNAM`, `MHSNUMB`, `MPREDIR`, `MSTNAME`, `MMODE`, `MUNITPRFX`,
`MUNITNUM`, `MCITY`, `MSTATE`, `MZIP`, `MZIP4`, `LC_<code>_PROP` for
every class in `default_landcover_classes.json`, `OWNERSHIP_ID`, `OWNCD`,
`household_id`, `is_junior`, `classification_source`, `classification_reason`,
`Total_Parcels_Owned`, `Forest_Total`, `Forest_Area`,
`Total_Forest_Acres_Owned`, `Forest_Parcel`, `Total_Forest_Parcels_Owned`,
`JOIN_INDEX`. `Forest_Total` sums the `LC_*_PROP` of every class flagged
`is_forested` (NLCD 41/42/43/90 plus TCC-recoded 101-105);
`Forest_Area = Forest_Total * PARCEL_AREA` (acres, no unit conversion);
`Forest_Parcel` is 1 when `Forest_Area` is above 0.5 acres. The `Total_*`
columns are per-`OWNERSHIP_ID` counts and sums. `STATE_FIPS` (2-digit string)
and `STATE` (USPS code) are derived per row from the first two digits of
`FIPS`, so multi-state HUC runs get the correct state on every row; an unknown
prefix raises an error. Legacy `matched_kw` and
`Meta_names` are not produced.

### Live batch progress

Keep the relay's combined stdout/stderr in a console log. In a second terminal,
run `python monitor_pipeline_log.py <relay-console-log> --relay --watch 2`.
The view shows completed states out of the selected batch, the current state
and phase, elapsed state time, and completed production checkpoints.
During county preparation it also reads the state's existing structured input
log and shows completed county-layer imports, separate point/polygon counts,
the last completed file, and the age of the last completion and recorded
activity. A completion counts only after a county layer has been written.
The total layer inventory is recorded before imports begin, so a failed run
remains inspectable after temporary source cleanup. Older logs use staged
shapefile names when available; missing totals are shown as unknown, not guessed.
Partially written JSON snapshots are retried briefly and reported as unavailable
if still incomplete, without terminating the live view.
These are count-based bars, not estimates of elapsed-time percentages.
A state counts as complete only after result download and cleanup. Failures
remain incomplete and are displayed as failed/interrupted.
Confirmed failures explicitly say processing stopped, rather than suggesting
the operation may still be working. Preparation failures identify that the
current state has not reached AWS upload or production; known identifier
validation errors also show the county filename and missing APN/FIPS counts
without displaying owner attributes or arbitrary exception text.
If the relay is hard-killed without final output, the console-only view cannot
detect that termination; check the relay process when updates stop unexpectedly.
Steps without substep counters show console-update age rather than a fabricated
percentage. A growing age alone is not proof that an operation has stalled.

Omit `--relay` to retain the existing per-state structured JSON log summary.

## Classifier notes

Classifier keywords live in JSON package data. Matching logic stays in the resource layer rather than in large hardcoded Python tables.
