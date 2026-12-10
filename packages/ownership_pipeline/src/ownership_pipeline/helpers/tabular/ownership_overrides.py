from __future__ import annotations

from ...dataset import OwnershipDataset


def apply_ownership_overrides(
    dataset: OwnershipDataset,
    *,
    owncd_col: str = "owncd",
    override_col: str = "OWNERSHIP_OVERRIDE_FLAG",
) -> OwnershipDataset:
    if override_col not in dataset.table.columns:
        return dataset.copy(stage="ownership_overrides")
    if owncd_col not in dataset.table.columns:
        raise KeyError(f"Missing ownership class column for overrides: {owncd_col}")

    table = dataset.table.copy()
    resolved = table[owncd_col].copy()

    resolved.loc[table[override_col] == 1] = 44
    unresolved = resolved.isna() | (resolved == -99)

    # Use PAD-specific codes when the base ownership code is still unknown.
    federal_pad_mask = (table[override_col] == 2) & unresolved
    state_pad_mask = (table[override_col] == 3) & unresolved
    local_pad_mask = (table[override_col] == 4) & unresolved
    resolved.loc[federal_pad_mask] = 26
    resolved.loc[state_pad_mask] = 13
    resolved.loc[local_pad_mask] = 23

    table[owncd_col] = resolved
    return OwnershipDataset(
        table=table,
        stage="ownership_overrides",
        id_col=dataset.id_col,
        geometry_col=dataset.geometry_col,
        metadata=dict(dataset.metadata),
    )
