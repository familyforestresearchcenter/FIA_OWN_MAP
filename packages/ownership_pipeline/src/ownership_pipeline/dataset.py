from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import geopandas as gpd
import pandas as pd
from name_matching import NameMatchColumns
from ownership_input_preparation import build_parcel_table

from .logging import LogDefinitions, PACKAGE_NAME, StructuredLogger, dataframe_metrics, log_step_timing

_MAILING_ADDRESS_COLUMNS = ("MHSNUMB", "MPREDIR", "MSTNAME", "MMODE")


def _address_part_text(series: pd.Series) -> pd.Series:
    text = series.astype("string")
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        text = text.str.replace(r"\.0$", "", regex=True)
    return text.fillna("")


@dataclass(slots=True)
class OwnershipDataset:
    table: pd.DataFrame
    stage: str = "input"
    id_col: str = "source_id"
    geometry_col: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        keep_columns: list[str] | tuple[str, ...] | None = None,
        stage: str = "input",
        id_col: str = "source_id",
        geometry_col: str | None = None,
        **read_csv_kwargs: object,
    ) -> "OwnershipDataset":
        table = pd.read_csv(path, **read_csv_kwargs)
        dataset = cls(table=table, stage=stage, id_col=id_col, geometry_col=geometry_col)
        return dataset.keep_columns(keep_columns, stage=stage) if keep_columns is not None else dataset

    @classmethod
    def from_parcel_table(
        cls,
        parcel_table: pd.DataFrame,
        *,
        stage: str = "ownership_dataset",
        parcel_id_col: str = "PRCLDMPID",
        geometry_col: str = "geometry",
        metadata: dict[str, object] | None = None,
    ) -> "OwnershipDataset":
        table = pd.DataFrame(parcel_table.drop(columns=[geometry_col], errors="ignore")).copy()
        return cls(
            table=table,
            stage=stage,
            id_col=parcel_id_col,
            geometry_col=None,
            metadata=dict(metadata or getattr(parcel_table, "attrs", {}).get("metadata", {})),
        )

    def classification_context_frame(
        self,
        *,
        owner1_col: str = "owner1",
        owner2_col: str = "owner2",
        state_col: str = "state",
    ) -> pd.DataFrame:
        # County is excluded: classification never reads it, and keeping it would split identical owners into separate contexts.
        return pd.DataFrame(
            {
                "owner1": _normalized_text_series(self.table[owner1_col] if owner1_col in self.table.columns else None, self.table.index),
                "owner2": _normalized_text_series(self.table[owner2_col] if owner2_col in self.table.columns else None, self.table.index),
                "state": _normalized_text_series(self.table[state_col] if state_col in self.table.columns else None, self.table.index),
            },
            index=self.table.index,
        )

    def with_classification_results(self, results) -> "OwnershipDataset":
        return self.assign(
            stage="classification",
            owncd=[item.reconciliation.final_class for item in results],
            classification_source=[item.reconciliation.source for item in results],
            classification_reason=[item.reconciliation.reason for item in results],
            cleaned_owner=[item.normalized for item in results],
            is_junior=[bool(item.features.feature_values.get("contains_junior", False)) for item in results],
        )

    def to_name_match_columns(
        self,
        *,
        owncd_col: str = "owncd",
        owner1_col: str = "owner1",
        owner2_col: str = "owner2",
        cleaned_owner_col: str = "cleaned_owner",
        combined_address_col: str = "combined_address",
        is_junior_col: str = "is_junior",
        is_unavailable_col: str = "is_unavailable",
    ) -> NameMatchColumns:
        frame = self._name_match_frame(
            owncd_col=owncd_col,
            owner1_col=owner1_col,
            owner2_col=owner2_col,
            cleaned_owner_col=cleaned_owner_col,
            combined_address_col=combined_address_col,
            is_junior_col=is_junior_col,
            is_unavailable_col=is_unavailable_col,
        )
        return NameMatchColumns(
            source_id=[str(value) for value in frame[self.id_col]],
            owncd=[_optional_int(value) for value in frame[owncd_col]],
            owner1=[_optional_text(value) for value in frame[owner1_col]],
            owner2=[_optional_text(value) for value in frame[owner2_col]],
            cleaned_owner=[str(value or "") for value in frame[cleaned_owner_col]],
            combined_address=[str(value or "") for value in frame[combined_address_col]],
            is_junior=[bool(value) for value in frame[is_junior_col]],
            is_unavailable=[bool(value) for value in frame[is_unavailable_col]],
        )

    def _name_match_frame(
        self,
        *,
        owncd_col: str,
        owner1_col: str,
        owner2_col: str,
        cleaned_owner_col: str,
        combined_address_col: str,
        is_junior_col: str,
        is_unavailable_col: str,
    ) -> pd.DataFrame:
        columns = [self.id_col]
        for column in (
            owncd_col,
            owner1_col,
            owner2_col,
            cleaned_owner_col,
            combined_address_col,
            is_junior_col,
            is_unavailable_col,
        ):
            if column not in columns:
                columns.append(column)
        frame = self.table.reindex(columns=columns)
        # Absent flag columns mean "not flagged"; NaN would otherwise be truthy.
        # owncd -99 rows already get singleton IDs from the -99 matcher plan, so
        # is_unavailable only matters on the unlabeled path, which this pipeline does not use.
        for flag_col in (is_junior_col, is_unavailable_col):
            frame[flag_col] = frame[flag_col].astype("boolean").fillna(False).astype(bool)
        if combined_address_col not in self.table.columns:
            address_parts = [column for column in _MAILING_ADDRESS_COLUMNS if column in self.table.columns]
            combined = pd.Series("", index=self.table.index, dtype="string")
            for column in address_parts:
                combined = combined + " " + _address_part_text(self.table[column])
            frame[combined_address_col] = combined.str.replace(r"\s+", " ", regex=True).str.strip()
        frame[combined_address_col] = frame[combined_address_col].fillna("")
        frame[cleaned_owner_col] = frame[cleaned_owner_col].fillna("")
        return frame

    def with_name_match_columns(self, result) -> "OwnershipDataset":
        return self.assign(
            stage="name_matching",
            ownership_id=result.ownership_id,
            ownership_seed_key=result.ownership_seed_key,
            household_id=result.household_id,
            household_seed_key=result.household_seed_key,
        )

    def keep_columns(
        self,
        columns: list[str] | tuple[str, ...] | None,
        *,
        stage: str | None = None,
    ) -> "OwnershipDataset":
        if columns is None:
            return self.copy(stage=stage or self.stage)
        missing = [column for column in columns if column not in self.table.columns]
        if missing:
            raise KeyError(f"Missing columns: {missing}")
        return OwnershipDataset(
            table=self.table.loc[:, list(columns)].copy(),
            stage=stage or self.stage,
            id_col=self.id_col,
            geometry_col=self.geometry_col if self.geometry_col in columns else None,
            metadata=dict(self.metadata),
        )

    def assign(
        self,
        *,
        stage: str | None = None,
        **columns: object,
    ) -> "OwnershipDataset":
        table = self.table.assign(**columns)
        return OwnershipDataset(
            table=table,
            stage=stage or self.stage,
            id_col=self.id_col,
            geometry_col=self.geometry_col,
            metadata=dict(self.metadata),
        )

    def copy(self, *, stage: str | None = None) -> "OwnershipDataset":
        return OwnershipDataset(
            table=self.table.copy(),
            stage=stage or self.stage,
            id_col=self.id_col,
            geometry_col=self.geometry_col,
            metadata=dict(self.metadata),
        )


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _normalized_text_series(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series("", index=index, dtype="string")
    return series.fillna("").astype("string").str.strip()


def build_dataset(
    gdb_path: str | Path,
    county_path: str | Path,
    tribal_path: str | Path,
    pad_path: str | Path,
    *,
    logger: StructuredLogger,
    **parcel_table_options,
) -> OwnershipDataset:
    started = perf_counter()
    parcel_table = build_parcel_table(gdb_path, county_path, tribal_path, pad_path, logger=logger, **parcel_table_options)
    return finalize_dataset(parcel_table, started=started, logger=logger)


def finalize_dataset(
    parcel_table: gpd.GeoDataFrame,
    *,
    started: float,
    logger: StructuredLogger,
) -> OwnershipDataset:
    dataset = OwnershipDataset.from_parcel_table(parcel_table, stage="ownership_dataset")
    for name, value in dataframe_metrics(dataset.table, id_col=dataset.id_col).items():
        logger.metric(
            "preprocessing", name, value, source_package=PACKAGE_NAME, details={"dataset_stage": dataset.stage},
        )
    log_step_timing(
        logger,
        stage_name="preprocessing",
        step_name="preprocessing_total",
        elapsed_seconds=perf_counter() - started,
        row_count=len(dataset.table),
    )
    logger.emit(
        LogDefinitions.STAGE_COMPLETED,
        stage_name="preprocessing",
        source_package=PACKAGE_NAME,
        details={"target_stage": dataset.stage},
    )
    logger.flush()
    return dataset
