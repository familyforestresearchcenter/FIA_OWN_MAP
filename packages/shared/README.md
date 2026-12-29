# shared

Shared utilities and contracts used by the ownership packages in `packages\`. Import root is `packages\`, so `packages\` must be on `PYTHONPATH`.

## Layout

- `__init__.py`: re-exports the logging and text helpers (`from shared import StructuredLogger, join_parts`).
- `src\helpers\logging.py`, `text.py`: shared logging and text helpers.
- `src\helpers\encodings.py`: ownership, landcover and final encoding dictionaries and map colors, read from `src\resources\*.json`.
- `src\schemas\final_output.py`, `raster_grid.py`, `parcel_columns.py`, `government_flag.py`: final output columns, raster grid contract, parcel table column names and government flags. Import the module directly; `raster_grid` needs `rasterio` (`raster` extra).
- `src\resources\`: JSON resource files (below).
- `tests\unit\`: unit tests.

## Imports

```python
from shared import StructuredLogger, join_parts
from shared.src.helpers.encodings import final_encoded_codes
from shared.src.schemas.parcel_columns import PARCEL_ID_COL
```

## Tests

Run from `packages\`:

```powershell
python -m pytest shared -q --no-header
```

## Resource files

- `default_ownership_classes.json` stores the ownership-code domain
- `default_landcover_classes.json` stores landcover classes and landcover encoding groups
- `default_final_encodings.json` stores reserved raster codes and final ownership-by-landcover encodings
- each final encoding also stores `curated_symbology_group` for map display grouping
- `curated_symbology_colors.json` stores the hex color for each curated symbology group

### Curated symbology groups

- `Water`
- `Corporate Forest`
- `Family Forest`
- `Federal Forest`
- `State Forest`
- `Local Forest`
- `Tribal Forest`
- `Non Forest`
- `Unknown Forest`
