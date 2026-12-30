from __future__ import annotations

import numpy as np
import pytest

from reporting.src.helpers.graticule import edge_crossings


@pytest.mark.parametrize("axis", [0, 1])
def test_edge_crossings_interpolates_crossing_point(axis: int) -> None:
    along = np.array([0.0, 10.0, 20.0])
    across = np.array([0.0, 10.0, 30.0])
    # Crossing edge value 15 on the coordinate axis falls halfway between samples 1 and 2.
    x, y = (along, across) if axis == 0 else (across, along)

    expected = [20.0]
    got = edge_crossings(x, y, 15.0, axis).tolist()

    assert expected == got


def test_edge_crossings_ignores_polylines_that_do_not_cross() -> None:
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 2.0])

    expected = 0
    got = len(edge_crossings(x, y, 5.0, 0))

    assert expected == got
