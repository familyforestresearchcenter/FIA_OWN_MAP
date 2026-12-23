# ownership_huc_analysis

HUC-8 watershed analysis built on top of the ownership pipeline. It is **not** part of production: `ownership_pipeline` never imports it, and it only reads pipeline inputs and outputs. It depends on `ownership_pipeline` and `ownership_shared`.

Layout:

- `src\ownership_huc_analysis\extract.py`: HUC parcel and point extraction.
- `src\ownership_huc_analysis\delivery.py`: per-HUC delivery package.
- `src\ownership_huc_analysis\logging.py`: package-owned log definitions and helpers.
- `config\issues.csv`: this package's issue registry (`HUC_*` codes); the shared `config\fixed_issues.csv` does not hold them.
- `run_huc_extract.py`, `run_huc_preview.py`, `run_huc_delivery.py`: thin CLIs, run from any directory.
- Tests: `python -m pytest packages\ownership_huc_analysis`.

## Workflow

Paths below are relative to the repository root.

1. `python packages\ownership_huc_analysis\run_huc_extract.py [--huc8 <HUC8> ...] [--huc-json <json>] [--state-gdb-dir <dir>] [--output-dir <dir>]` selects parcels that intersect each HUC and keeps them whole (one row per `PRCLDMPID`; parcels that only touch the HUC edge are dropped, with their points), plus their property points, from the state GDBs and writes `outputs\DFF\huc_inputs\<HUC8>.gdb`. The `parcels` layer gets two extra fields, `PARCEL_AREA_IN_HUC` (acres of the parcel inside the HUC, EPSG:5070) and `PCT_IN_HUC` (percent of the whole parcel inside the HUC); the pipeline ignores them and the delivery step appends them to the CSV. The manifest records parcels intersecting, crossing the boundary, and dropped as empty. Defaults come from `<INPUTS>\State_GDBs\DFF_Sampling` (`OWNERSHIP_INPUTS_ROOT`, default `INPUTS\` in the repo root) and the three trial HUCs. State GDBs are named by state code, and an existing `<HUC8>.gdb` is never overwritten.
2. Run the production pipeline on each extract. The GDB must be named `<HUC8>.gdb`, and HUC runs need `--no-state-boundary`: `python run_state_production.py --gdb-path outputs\DFF\huc_inputs\<HUC8>.gdb --output-dir outputs\DFF\runs --no-state-boundary` (results in `outputs\DFF\runs\<HUC8>`).

Extraction also writes `<HUC8>_extract_manifest.json` (counts only) and a structured log (`huc_extract_log.json`) with stage events, timing, and count metrics; it never contains owner names or addresses.

3. `python packages\ownership_huc_analysis\run_huc_preview.py [--huc <HUC8>] [--dpi <dpi>]` renders a symbology preview PNG for each `outputs\DFF\<HUC8>_<Name>` folder (`<HUC8>_symbology_preview.png`): standardized colors from the pipeline's package data, state boundaries (thin black), and the HUC outline (red).

HUC GDBs contain owner/mailing attributes from the source points and stay local.

## DFF delivery package

After the HUC runs are validated, `python packages\ownership_huc_analysis\run_huc_delivery.py [--huc <HUC8>] [--dff-dir <dir>] [--output-dir <dir>] [--overwrite]` builds `outputs\DFF\DFF_Delivery\<HUC8>_<Name>\` for each trial HUC (default all three) from `outputs\DFF\<HUC8>_<Name>\<HUC8>_Full_Data_Table.csv` and `outputs\DFF\huc_inputs\<HUC8>.gdb`:

- `<HUC8>_Full_Data_Table.csv`: the run output (all final-schema columns) with `PARCEL_AREA_IN_HUC` and `PCT_IN_HUC` appended as the last two columns, read from the HUC GDB parcel layer. Parcels crossing the HUC boundary are included whole, so `PARCEL_AREA`, `LC_*_PROP`, `Forest_*` and `Total_*` describe the whole parcel; the two added columns give the in-HUC area and share. The build fails if any parcel lacks these values.
- `<HUC8>_Parcels.gpkg`: layer `parcels` (EPSG:4269, whole parcels) with only `PRCLDMPID`, `FIPS`, `PARCELAPN`, `PARCEL_AREA` (acres, from the CSV), `STATE`, `PARCEL_AREA_IN_HUC`, and `PCT_IN_HUC`; no owner fields. The build fails if the parcel layer and CSV do not match 1:1 on `PRCLDMPID` or the CSV columns differ from the final output schema.
- `<HUC8>_symbology_preview.png`: the preview map from `run_huc_preview.py` (copied from the HUC output folder; the build fails if it is missing).
- `<HUC8>_README.md`: analyst guide generated from the schema and package data (column dictionary, LC and OWNCD tables, counts, linking steps).

The package is built in a `.staging` folder and renamed; an existing delivery folder is refused unless `--overwrite`. The CSV holds owner names and addresses, so the package is for internal, approved use. Events go to `outputs\DFF\huc_delivery_log.json` (counts only).
