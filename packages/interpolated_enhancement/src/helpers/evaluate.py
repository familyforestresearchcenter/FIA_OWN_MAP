"""Score a filled raster against the truth raster written with the validation raster."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from .idw import DONOR_CLASSES, TARGET_CLASSES
from .validation_common import ValidationInputError


def score_fill(filled_path: Path, truth_path: Path) -> dict[str, object]:
    """Accuracy, per-class recall and a confusion matrix over the pixels held out in the truth raster.

    Rows are the true class (1, 2, 4, 5); columns are the filled class. Column 11 counts held-out pixels the fill left
    unchanged because no donor was in range, so they count as wrong.
    """
    columns = DONOR_CLASSES + (TARGET_CLASSES[-1],)
    index = np.full(256, -1, dtype=np.int64)
    for position, value in enumerate(columns):
        index[value] = position
    matrix = np.zeros((len(DONOR_CLASSES), len(columns)), dtype=np.int64)
    with rasterio.open(filled_path) as filled, rasterio.open(truth_path) as truth:
        if (filled.width, filled.height, filled.transform) != (truth.width, truth.height, truth.transform):
            raise ValidationInputError("Filled and truth rasters must share the same grid")
        for _, window in truth.block_windows(1):
            truth_block = truth.read(1, window=window)
            held_out = truth_block > 0
            if not held_out.any():
                continue
            columns_of = index[filled.read(1, window=window)[held_out]]
            if (columns_of < 0).any():
                raise ValidationInputError("Filled raster has a non-forest class at a held-out pixel")
            rows_of = index[truth_block[held_out]]
            np.add.at(matrix, (rows_of, columns_of), 1)
    scored = int(matrix.sum())
    correct = int(sum(matrix[position, position] for position in range(len(DONOR_CLASSES))))
    per_class_scored = matrix.sum(axis=1)
    return {
        "scored_pixels": scored,
        "accuracy": correct / scored if scored else None,
        "recall_by_class": {
            value: (int(matrix[position, position]) / int(per_class_scored[position]) if per_class_scored[position] else None)
            for position, value in enumerate(DONOR_CLASSES)
        },
        "confusion_columns": list(columns),
        "confusion_matrix": matrix.tolist(),
    }
