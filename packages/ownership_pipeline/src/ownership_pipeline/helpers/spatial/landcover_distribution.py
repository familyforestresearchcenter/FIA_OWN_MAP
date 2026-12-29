from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import rasterio

from ...dataset import OwnershipDataset
from shared.src.helpers.encodings import landcover_codes


def apply_landcover_distributions(
    dataset: OwnershipDataset,
    *,
    parcel_raster_path: str | Path,
    landcover_raster_path: str | Path,
    join_col_candidates: tuple[str, ...] = ("PARCEL_RASTER_ID", "JOIN_INDEX"),
) -> OwnershipDataset:
    codes = tuple(landcover_codes())
    join_col = None
    for column in join_col_candidates:
        if column in dataset.table.columns:
            join_col = column
            break
    if join_col is None:
        raise KeyError(
            "Missing parcel raster join key source. Expected one of: "
            + ", ".join(join_col_candidates)
        )

    with rasterio.open(parcel_raster_path) as parcel_raster, rasterio.open(landcover_raster_path) as landcover_raster:
        if parcel_raster.width != landcover_raster.width or parcel_raster.height != landcover_raster.height:
            raise ValueError("Parcel raster and landcover raster must have the same shape.")
        if parcel_raster.transform != landcover_raster.transform:
            raise ValueError("Parcel raster and landcover raster must share the same transform.")
        row_count = len(dataset.table)
        if row_count == 0:
            return _with_zero_landcover_columns(dataset, codes)

        join_ids = dataset.table[join_col].astype(int).to_numpy(copy=False)
        row_lookup = np.full(int(join_ids.max()) + 1 if len(join_ids) > 0 else 1, -1, dtype=np.int32)
        row_lookup[join_ids] = np.arange(row_count, dtype=np.int32)
        code_lookup = np.full(max(codes) + 1, -1, dtype=np.int16)
        for index, code in enumerate(codes):
            code_lookup[code] = index

        with tempfile.TemporaryDirectory(prefix="landcover_distribution_") as temp_dir:
            parcel_totals = np.memmap(Path(temp_dir) / "parcel_totals.dat", dtype=np.uint32, mode="w+", shape=(row_count,))
            code_counts = np.memmap(
                Path(temp_dir) / "code_counts.dat",
                dtype=np.uint32,
                mode="w+",
                shape=(row_count, len(codes)),
            )
            parcel_totals[:] = 0
            code_counts[:] = 0

            for _, window in parcel_raster.block_windows(1):
                parcel_ids = parcel_raster.read(1, window=window)
                landcover_values = landcover_raster.read(1, window=window)
                valid_mask = np.ones(parcel_ids.shape, dtype=bool)
                if parcel_raster.nodata is not None:
                    valid_mask &= parcel_ids != parcel_raster.nodata
                if landcover_raster.nodata is not None and landcover_raster.nodata != 0:
                    valid_mask &= landcover_values != landcover_raster.nodata
                if not valid_mask.any():
                    continue

                flat_parcel_ids = parcel_ids[valid_mask].astype(np.int64, copy=False)
                flat_landcover_codes = landcover_values[valid_mask].astype(np.int64, copy=False)
                if len(flat_parcel_ids) == 0:
                    continue

                invalid_code_mask = (flat_landcover_codes < 0) | (flat_landcover_codes >= len(code_lookup))
                if invalid_code_mask.any():
                    unexpected_codes = np.unique(flat_landcover_codes[invalid_code_mask])
                    raise ValueError(f"Encountered unexpected landcover codes: {unexpected_codes.tolist()}")
                code_indexes = code_lookup[flat_landcover_codes]
                if (code_indexes < 0).any():
                    unexpected_codes = np.unique(flat_landcover_codes[code_indexes < 0])
                    raise ValueError(f"Encountered unexpected landcover codes: {unexpected_codes.tolist()}")

                valid_row_mask = (flat_parcel_ids >= 0) & (flat_parcel_ids < len(row_lookup))
                if not valid_row_mask.any():
                    continue
                row_indexes = row_lookup[flat_parcel_ids[valid_row_mask]]
                code_indexes = code_indexes[valid_row_mask]
                matched_mask = row_indexes >= 0
                if not matched_mask.any():
                    continue
                row_indexes = row_indexes[matched_mask]
                code_indexes = code_indexes[matched_mask]
                np.add.at(parcel_totals, row_indexes, 1)
                np.add.at(code_counts, (row_indexes, code_indexes), 1)

            if not parcel_totals.any():
                return _with_zero_landcover_columns(dataset, codes)

            table = dataset.table.copy()
            nonzero_mask = parcel_totals > 0
            for index, code in enumerate(codes):
                values = np.zeros(row_count, dtype=np.float32)
                values[nonzero_mask] = code_counts[nonzero_mask, index] / parcel_totals[nonzero_mask]
                table[f"LC_{code}_PROP"] = values
            result = OwnershipDataset(
                table=table,
                stage="landcover_distribution",
                id_col=dataset.id_col,
                geometry_col=dataset.geometry_col,
                metadata=dict(dataset.metadata),
            )
            code_counts.flush()
            parcel_totals.flush()
            del code_counts
            del parcel_totals
            return result


def _with_zero_landcover_columns(dataset: OwnershipDataset, codes: tuple[int, ...]) -> OwnershipDataset:
    table = dataset.table.copy()
    for code in codes:
        table[f"LC_{code}_PROP"] = 0.0
    return OwnershipDataset(
        table=table,
        stage="landcover_distribution",
        id_col=dataset.id_col,
        geometry_col=dataset.geometry_col,
        metadata=dict(dataset.metadata),
    )
