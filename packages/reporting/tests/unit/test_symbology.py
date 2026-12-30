from __future__ import annotations

import numpy as np

from reporting.src.helpers.symbology import color_lookup, group_colors


def test_color_lookup_has_256_rgba_rows() -> None:
    expected = (256, 4)

    got = color_lookup().shape

    assert expected == got


def test_color_lookup_maps_known_codes_to_curated_colors() -> None:
    colors = group_colors()
    lut = color_lookup()

    expected = {
        1: [255, 255, 255, 255],  # Non Forest
        2: [0x82, 0x82, 0x82, 255],  # Water
    }
    got = {code: lut[code].tolist() for code in expected}

    assert colors["Non Forest"] == "#FFFFFF"
    assert colors["Water"] == "#828282"
    assert expected == got


def test_color_lookup_leaves_unknown_codes_transparent() -> None:
    lut = color_lookup()

    expected = [0, 0, 0, 0]
    got = {tuple(lut[code].tolist()) for code in (0, 255)}

    assert {tuple(expected)} == got
    assert np.uint8 == lut.dtype
