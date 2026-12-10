from __future__ import annotations

TARGET_CRS = "EPSG:4269"


def ensure_crs(table, target_crs: str = TARGET_CRS):
    if table.crs is not None and table.crs.to_string() == target_crs:
        return table
    return table.to_crs(target_crs)


def unique_columns(
    keep_columns: tuple[str, ...] | list[str] | None,
    *required_columns: str,
) -> list[str] | None:
    if keep_columns is None:
        return None
    columns: list[str] = []
    for column in [*keep_columns, *required_columns]:
        if column not in columns:
            columns.append(column)
    return columns
