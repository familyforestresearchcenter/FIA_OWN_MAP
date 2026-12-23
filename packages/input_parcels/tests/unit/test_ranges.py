from __future__ import annotations

import pytest

from input_parcels.src.helpers.ranges import slice_around_skip_ranges


@pytest.mark.parametrize(
    "name, start, stop, skip_ranges, expected",
    [
        ("no skips", 0, 10, [], [(0, 10)]),
        ("middle skip", 0, 10, [(3, 5)], [(0, 3), (5, 10)]),
        ("skip at start and end", 0, 10, [(0, 2), (8, 10)], [(2, 8)]),
        ("skip covers all", 0, 10, [(0, 10)], []),
        ("skip outside window", 5, 10, [(0, 3), (12, 15)], [(5, 10)]),
        ("skip overhangs window", 5, 10, [(3, 7)], [(7, 10)]),
    ],
)
def test_slice_around_skip_ranges(name, start, stop, skip_ranges, expected):
    got = slice_around_skip_ranges(start, stop, skip_ranges)

    assert got == expected, name
