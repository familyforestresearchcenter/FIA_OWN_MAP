# ownership-pipeline

Core pipeline package for parcel preparation, overrides, landcover distribution, and raster output.

## Working pattern

1. Read source data once.
2. Wrap working tables in `OwnershipDataset`.
3. Run direct spatial and tabular helpers from the orchestrator.
4. Keep intermediate work in memory until an explicit output write is needed.
5. Keep package data in JSON resources rather than large generated Python structures.

## Code style

- prefer direct helper functions over thin wrappers
- avoid duplicate loaders and repeated lookup tables
- keep output metadata explicit; encoding dictionaries and symbology groups live in `ownership_shared` resources

## Storage direction

This package is written so runtime logic stays separate from storage connectors. The long-term source of truth is the SharePoint production library under `FFRC_PROJ/Shared Documents/OWNERSHIP_MAP_VH/PRODUCTION`, but the current production bridge is still the root-level `..\..\run_aws_state_relay.py` script while SharePoint auth remains blocked.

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

State input preparation is owned by `helpers\spatial\gdb_prep.py`.
`prepare_state_gdb` passes schema-valid state GDBs through unchanged or builds
the same two-layer contract from loose county shapefiles. It uses county FIPS
and parcel APN for missing join identifiers, preserves existing nonblank
`PRCLDMPID` values, and regenerates storage feature IDs.
Uniqueness is checked within county-scoped parcel keys; the same APN can occur
in different counties. If an APN-derived key refers to different polygon
geometries, all rows under that key receive individual synthetic IDs. Their
geometry and original APNs are retained, and matching points cannot supply
ownership, even if those points agree. This conservative policy also makes
legitimate multipart parcels with a shared APN Unknown without reference overlays.
Conflicts involving any explicitly supplied `PRCLDMPID` still stop preparation.
Valid-key point duplicates are retained; conflicting owner/address attributes produce aggregate
warnings. Existing preprocessing selects the first point in source order per
key, matching canonical state-GDB behavior rather than resolving which record
is correct.
It preserves original input files and publishes compiled GDBs only after
feature-count and schema checks. Missing county counterparts and unavailable
legacy care-of names are reported through the shared logger.
Point coordinates are optional because production reads attributes without
geometry and joins by parcel ID. Missing/empty point geometry produces an
`unavailable_point_geometry` warning with separate counts and the affected
retained-by-ID/excluded-for-missing-ID counts. Usable-ID owner attributes are
preserved without inventing coordinates. Nonempty wrong-type geometry and
missing/empty polygon geometry still fail, with separate missing/empty/incompatible
counts and incompatible type counts propagated to batch progress and the monitor.
Missing-ID parcels and conflicting APN-derived keys receive synthetic identifiers.
Exact trimmed, case-insensitive APN labels `UNK`, `WATER`, and `ROW` are unavailable
identifiers when no existing `PRCLDMPID` is supplied. Aggregate warnings record
affected rows and counts per placeholder label. Other APNs remain usable if
their derived key does not refer to different polygon geometries. Supplied IDs
are not replaced.
Same-county geometrically identical missing-ID polygon stacks collapse to the
first source record, which receives `SYNTHETIC:<FIPS>:<one-based source row>`.
Ambiguous APN-derived keys use the same collision-checked format but retain all
source rows without missing-ID stack collapse or geometry repair. Aggregate
`non_unique_parcel_apn` warnings record source/county, conflicting-key count,
affected/synthetic/retained row counts, and the Unknown-without-point-attributes
policy. Original APNs remain alongside synthetic IDs in the prepared GDB;
owner/address values and unbounded key lists are not logged.
No spatial ownership recovery is attempted, and original APNs remain unchanged.
Unidentified points are excluded with aggregate counts. Synthetic parcels retain
geometry and classify as Unknown (`OWNCD=-99`) without owner attributes; independent
PAD/tribal overrides remain unchanged. Missing-ID, collapsed, and synthetic parcel
counts are logged; written counts are verified against compiled layers.
Invalid FIPS, conflicts involving supplied polygon IDs, and synthetic
ID collisions stop preparation. Invalid missing-ID polygons receive `make_valid`
before duplicate-stack comparison. Repairs must be valid, nonempty polygons,
preserve boundaries within `1e-9` degrees in EPSG:4269, and preserve positive,
finite EPSG:5070 areas within `max(1e-6 square metres, original area * 1e-9)`.
Polygon components from mixed/nested repair collections are retained only when
these unchanged guards pass. Remaining rejected invalid missing-ID parcels are
excluded, with bounded per-source-row warnings and a county summary of exclusion
reasons, counts, and estimated area. Salvaged collections are audited separately.
Repairs must also remain valid through a temporary GDB round trip. Write-unstable
repairs receive one bounded `make_valid` retry, still compared with the original
source using the same guards, and another round-trip check. Remaining failures
are excluded as `geometry_repair_not_write_stable`, with retry diagnostics.
Successful retries are audited too. GDB precision is unchanged; preservation
guards apply before writing, and the round trip verifies stored validity.
Estimates use invalid source geometry, not cadastral validation or unique land
coverage; unavailable estimates are counted. The monitor summarizes both
exclusions and salvages. Unexpected geometry-library failures and other input
errors remain fatal, and an empty parcel result is never published.
Already-identified polygons and source files are unchanged.
Existing state GDBs are not filtered or rewritten.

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
