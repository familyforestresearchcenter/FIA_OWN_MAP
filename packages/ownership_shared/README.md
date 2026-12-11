# ownership-shared

Shared utilities and contracts used by the ownership packages in `packages\`.

- `logging.py`, `text.py`: shared logging and text helpers.
- `encodings.py` with `resources\*.json`: ownership, landcover and final encoding dictionaries and map colors.
- `schemas\final_output.py`, `schemas\raster_grid.py`: final output columns and raster grid contract. Import the module directly; `raster_grid` needs `rasterio` (`raster` extra).
