# reporting

Map and figure generation from the pipeline's outputs. Currently it renders the national research map from the stitched encoded raster; it never modifies pipeline outputs.

## Layout

- `__init__.py` - public exports (`from reporting import ...`)
- `src\helpers` - `symbology.py` (curated colors, raster-code lookup), `graticule.py` (edge ticks and labels), `page.py` (page geometry, legend, scale bar, north arrow)
- `src\schemas` - empty (no data contracts yet)
- `tests`
- Entry point lives in `src\scripts\research_map.py`. Run from `packages\`: `python -m reporting.src.scripts.research_map [--raster <tif>] [--output-dir <dir>] [--dpi 1000]`. The repo root launcher `python make_research_map.py ...` runs the same code.

Defaults resolve against the repo root (`outputs\2025\stitched\US_Final_Encoded.tif` in, `outputs\2025\stitched\research_map\` out). State outlines come from `<INPUTS>\census_cb_2019\cb_2019_us_state_500k.shp`, where `<INPUTS>` is `OWNERSHIP_INPUTS_ROOT` or `<repo>\INPUTS`. Colors come from `shared` `resources\curated_symbology_colors.json`.

Run tests from `packages\`: `python -m pytest reporting -q --no-header`
