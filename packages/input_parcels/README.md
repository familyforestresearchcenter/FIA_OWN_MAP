# input-parcels

Converts raw state parcel inputs into the parcel table the ownership pipeline consumes. It does not classify, match, or rasterize.

## Layout

Modules live under `packages\input_parcels\src\` (imported as `input_parcels` with `packages\` on the path); the package root `__init__.py` re-exports the public API from `.src.helpers.*` and `.src.scripts.assembly`.

- `src\scripts\assembly.py` joins the helpers into the parcel table (`build_parcel_table`).
- `src\schemas\` is empty and reserved.
- `src\helpers\` holds one module per capability:
  - `gdb.py` compiles and validates a state GDB (source discovery, county compile, GDB validation).
  - `county_input.py` reads and normalizes one loose county shapefile (keys, synthetic IDs, point cleanup).
  - `errors.py` holds `StateInputError` and its failure-detail mapping.
  - `geometry_repair.py` repairs invalid missing-ID parcel polygons with footprint-preservation checks.
  - `manifest.py` writes and verifies the prepared-input manifest (provenance, counts, checksums, skip ranges).
  - `skip_ranges.py` scans GDB layers for unreadable row ranges.
  - `parcels.py`, `points.py`, `counties.py`, `pad.py` and `tribal.py` read one source each and apply it to the parcel table.
  - `geometry.py` and `ranges.py` hold shared geometry and row-range utilities.
  - `logging.py` defines package-owned events; callers pass a `StructuredLogger`, and events flow upward with `source_package="input_parcels"`.

Shared column names live in `ownership_shared.schemas.parcel_columns`. Dataset construction belongs to `ownership_pipeline`.

## State input preparation

State input preparation is owned by `src\helpers\gdb.py`.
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
warnings. Parcel table assembly selects the first point in source order per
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
geometry and carry no owner attributes, so the pipeline classifies them as Unknown (`OWNCD=-99`);
independent PAD/tribal overrides remain unchanged. Missing-ID, collapsed, and synthetic parcel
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
