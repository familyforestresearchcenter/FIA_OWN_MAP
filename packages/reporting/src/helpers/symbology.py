"""Curated ownership symbology colors and the raster-code lookup table."""
from __future__ import annotations

import json
from importlib.resources import files

import numpy as np

from shared.src.helpers.encodings import final_encoded_codes

COLORS_RESOURCE = "curated_symbology_colors.json"


def group_colors() -> dict[str, str]:
    path = files("shared.src").joinpath("resources", COLORS_RESOURCE)
    return json.loads(path.read_text())["curated_symbology_group"]


def color_lookup() -> np.ndarray:
    colors = group_colors()
    lut = np.zeros((256, 4), dtype=np.uint8)
    for entry in final_encoded_codes():
        hex_color = colors[entry["curated_symbology_group"]].lstrip("#")
        lut[int(entry["raster_code"])] = [int(hex_color[i : i + 2], 16) for i in (0, 2, 4)] + [255]
    return lut
