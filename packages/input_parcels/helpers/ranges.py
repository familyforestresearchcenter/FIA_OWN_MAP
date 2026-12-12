from __future__ import annotations


def slice_around_skip_ranges(start: int, stop: int, skip_ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the [start, stop) sub-ranges left after removing sorted skip ranges."""
    slices: list[tuple[int, int]] = []
    cursor = start
    for skip_start, skip_stop in skip_ranges:
        if skip_stop <= cursor or skip_start >= stop:
            continue
        if cursor < skip_start:
            slices.append((cursor, min(skip_start, stop)))
        cursor = max(cursor, skip_stop)
    if cursor < stop:
        slices.append((cursor, stop))
    return slices
