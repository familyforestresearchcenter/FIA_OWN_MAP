from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from name_matching import NameMatchingOrchestrator, default_name_matching_orchestrator
from ownership_classifier.classifier import ClassificationPipelineAdapter
from ownership_classifier.resources.keyword_resources import ClassificationKeywordResources
from ownership_classifier.resources.model_assets import ClassificationModelAssets
from ownership_classifier.resources.normalization_resources import NormalizationResources
from ownership_classifier.schemas.io import ClassificationRow

from .dataset import OwnershipDataset
from .helpers.spatial.landcover_distribution import apply_landcover_distributions
from .helpers.spatial.preprocessing import build_preprocessing_dataset
from .helpers.tabular.final_output import build_final_output_table
from .helpers.tabular.ownership_overrides import apply_ownership_overrides
from .logging import (
    LogDefinitions,
    MetricNames,
    PACKAGE_NAME,
    StructuredLogger,
    coverage_metrics,
    dataframe_metrics,
    default_structured_logger,
    log_step_timing,
)
from .settings import RuntimeSettings


@dataclass(slots=True)
class OwnershipPipelineOrchestrator:
    runtime: RuntimeSettings
    classifier: ClassificationPipelineAdapter
    name_matcher: NameMatchingOrchestrator = field(default_factory=default_name_matching_orchestrator)
    logger: StructuredLogger = field(default_factory=StructuredLogger)

    def build_ownership_dataset(
        self,
        gdb_path: str | Path,
        county_path: str | Path,
        tribal_path: str | Path,
        pad_path: str | Path,
        *,
        parcel_columns: list[str] | tuple[str, ...] | None = None,
        point_columns: list[str] | tuple[str, ...] | None = None,
        parcel_rows: slice | int | None = None,
        point_rows: slice | int | None = None,
        county_rows: slice | int | None = None,
        tribal_rows: slice | int | None = None,
        pad_rows: slice | int | None = None,
    ) -> OwnershipDataset:
        return build_preprocessing_dataset(
            gdb_path,
            county_path,
            tribal_path,
            pad_path,
            parcel_columns=parcel_columns,
            point_columns=point_columns,
            parcel_rows=parcel_rows,
            point_rows=point_rows,
            county_rows=county_rows,
            tribal_rows=tribal_rows,
            pad_rows=pad_rows,
            logger=self.logger,
        )

    def classify_dataset(
        self,
        dataset: OwnershipDataset,
        *,
        owner1_col: str = "owner1",
        owner2_col: str = "owner2",
        state_col: str = "state",
        max_workers: int | None = None,
        chunk_size: int | None = None,
    ) -> OwnershipDataset:
        self.logger.emit(
            LogDefinitions.STAGE_STARTED,
            stage_name="classification",
            source_package=PACKAGE_NAME,
        )
        started = perf_counter()
        start_ids = self._id_set(dataset.table, dataset.id_col)
        context_frame = dataset.classification_context_frame(
            owner1_col=owner1_col,
            owner2_col=owner2_col,
            state_col=state_col,
        )
        unique_context_frame = context_frame.drop_duplicates(ignore_index=True)
        rows: list[ClassificationRow] = []
        for index, row in enumerate(unique_context_frame.itertuples(index=False), start=1):
            rows.append(
                ClassificationRow(
                    source_id=str(index),
                    owner1=row.owner1 or None,
                    owner2=row.owner2 or None,
                    state=row.state or None,
                )
            )
        result = self.classifier.classify_rows(
            tuple(rows),
            max_workers=max_workers or self.runtime.num_processes,
            chunk_size=chunk_size or self.runtime.classification_chunk_size,
            logger=self.logger,
        )
        result_by_context = {}
        for context, classification_result in zip(
            unique_context_frame.itertuples(index=False, name=None),
            result.results,
            strict=False,
        ):
            result_by_context[context] = classification_result
        expanded_results = []
        for context in context_frame.itertuples(index=False, name=None):
            expanded_results.append(result_by_context[context])
        classified = dataset.with_classification_results(expanded_results)
        self._assert_coverage("classification", start_ids, classified.table, classified.id_col)
        self._log_dataset_metrics(
            "classification",
            classified,
            extra_metrics={
                MetricNames.CLASS_DISTRIBUTION: classified.table["owncd"].value_counts(dropna=False).to_dict(),
            },
        )
        log_step_timing(
            self.logger,
            stage_name="classification",
            step_name="classification_total",
            elapsed_seconds=perf_counter() - started,
            row_count=len(classified.table),
        )
        self.logger.emit(
            LogDefinitions.STAGE_COMPLETED,
            stage_name="classification",
            source_package=PACKAGE_NAME,
            details={"target_stage": classified.stage},
        )
        self.logger.flush()
        return classified

    def match_dataset(
        self,
        dataset: OwnershipDataset,
        *,
        owncd_col: str = "owncd",
        owner1_col: str = "owner1",
        owner2_col: str = "owner2",
        cleaned_owner_col: str = "cleaned_owner",
        combined_address_col: str = "combined_address",
        is_junior_col: str = "is_junior",
        is_unavailable_col: str = "is_unavailable",
        max_workers: int | None = None,
    ) -> OwnershipDataset:
        self.logger.emit(
            LogDefinitions.STAGE_STARTED,
            stage_name="name_matching",
            source_package=PACKAGE_NAME,
        )
        started = perf_counter()
        start_ids = self._id_set(dataset.table, dataset.id_col)
        columns = dataset.to_name_match_columns(
            owncd_col=owncd_col,
            owner1_col=owner1_col,
            owner2_col=owner2_col,
            cleaned_owner_col=cleaned_owner_col,
            combined_address_col=combined_address_col,
            is_junior_col=is_junior_col,
            is_unavailable_col=is_unavailable_col,
        )
        result = self.name_matcher.run_columns(
            columns,
            max_workers=max_workers or self.runtime.num_processes,
            logger=self.logger,
        )
        del columns
        matched = dataset.with_name_match_columns(result)
        del result
        self._assert_coverage("name_matching", start_ids, matched.table, matched.id_col)
        ownership_id_count = (
            int(matched.table["ownership_id"].nunique(dropna=True)) if "ownership_id" in matched.table.columns else 0
        )
        self._log_dataset_metrics(
            "name_matching",
            matched,
            extra_metrics={MetricNames.OWNERSHIP_ID_COUNT: ownership_id_count},
        )
        log_step_timing(
            self.logger,
            stage_name="name_matching",
            step_name="name_matching_total",
            elapsed_seconds=perf_counter() - started,
            row_count=len(matched.table),
        )
        self.logger.emit(
            LogDefinitions.STAGE_COMPLETED,
            stage_name="name_matching",
            source_package=PACKAGE_NAME,
            details={"target_stage": matched.stage},
        )
        self.logger.flush()
        return matched

    def build_final_output_table(
        self,
        dataset: OwnershipDataset,
    ) -> OwnershipDataset:
        self.logger.emit(
            LogDefinitions.STAGE_STARTED,
            stage_name="final_output",
            source_package=PACKAGE_NAME,
        )
        started = perf_counter()
        start_ids = self._id_set(dataset.table, dataset.id_col)
        final_output = build_final_output_table(dataset)
        self._assert_coverage("final_output", start_ids, final_output.table, final_output.id_col)
        self._log_dataset_metrics("final_output", final_output)
        log_step_timing(
            self.logger,
            stage_name="final_output",
            step_name="final_output_total",
            elapsed_seconds=perf_counter() - started,
            row_count=len(final_output.table),
        )
        self.logger.emit(
            LogDefinitions.STAGE_COMPLETED,
            stage_name="final_output",
            source_package=PACKAGE_NAME,
            details={"target_stage": final_output.stage},
        )
        self.logger.flush()
        return final_output

    def resolve_ownership_overrides(
        self,
        dataset: OwnershipDataset,
    ) -> OwnershipDataset:
        self.logger.emit(
            LogDefinitions.STAGE_STARTED,
            stage_name="ownership_overrides",
            source_package=PACKAGE_NAME,
        )
        started = perf_counter()
        start_ids = self._id_set(dataset.table, dataset.id_col)
        resolved = apply_ownership_overrides(dataset)
        self._assert_coverage("ownership_overrides", start_ids, resolved.table, resolved.id_col)
        if "owncd" in resolved.table.columns:
            self._log_dataset_metrics(
                "ownership_overrides",
                resolved,
                extra_metrics={
                    MetricNames.CLASS_DISTRIBUTION: resolved.table["owncd"].value_counts(dropna=False).to_dict(),
                },
            )
        else:
            self._log_dataset_metrics("ownership_overrides", resolved)
        log_step_timing(
            self.logger,
            stage_name="ownership_overrides",
            step_name="ownership_overrides_total",
            elapsed_seconds=perf_counter() - started,
            row_count=len(resolved.table),
        )
        self.logger.emit(
            LogDefinitions.STAGE_COMPLETED,
            stage_name="ownership_overrides",
            source_package=PACKAGE_NAME,
            details={"target_stage": resolved.stage},
        )
        self.logger.flush()
        return resolved

    def apply_landcover_distributions(
        self,
        dataset: OwnershipDataset,
        *,
        parcel_raster_path: str | Path,
        landcover_raster_path: str | Path,
    ) -> OwnershipDataset:
        self.logger.emit(
            LogDefinitions.STAGE_STARTED,
            stage_name="landcover_distribution",
            source_package=PACKAGE_NAME,
        )
        started = perf_counter()
        start_ids = self._id_set(dataset.table, dataset.id_col)
        distributed = apply_landcover_distributions(
            dataset,
            parcel_raster_path=parcel_raster_path,
            landcover_raster_path=landcover_raster_path,
        )
        self._assert_coverage("landcover_distribution", start_ids, distributed.table, distributed.id_col)
        self._log_dataset_metrics("landcover_distribution", distributed)
        log_step_timing(
            self.logger,
            stage_name="landcover_distribution",
            step_name="landcover_distribution_total",
            elapsed_seconds=perf_counter() - started,
            row_count=len(distributed.table),
        )
        self.logger.emit(
            LogDefinitions.STAGE_COMPLETED,
            stage_name="landcover_distribution",
            source_package=PACKAGE_NAME,
            details={"target_stage": distributed.stage},
        )
        self.logger.flush()
        return distributed

    def _assert_coverage(self, stage_name: str, before_ids: set[str], after_table, id_col: str) -> None:
        after_ids = self._id_set(after_table, id_col)
        metrics = coverage_metrics(before_ids, after_ids)
        for name, value in metrics.items():
            self.logger.metric(
                stage_name,
                name,
                value,
                source_package=PACKAGE_NAME,
                details={"id_col": id_col},
            )
        if metrics[MetricNames.MISSING_ID_COUNT] > 0 or metrics[MetricNames.EXTRA_ID_COUNT] > 0:
            self.logger.emit(
                LogDefinitions.PARCEL_COVERAGE_CHANGED,
                stage_name=stage_name,
                source_package=PACKAGE_NAME,
                details={
                    **metrics,
                    "id_col": id_col,
                    "sample_missing_ids": sorted(before_ids - after_ids)[:25],
                    "sample_extra_ids": sorted(after_ids - before_ids)[:25],
                },
            )
            raise RuntimeError(
                f"{stage_name} changed coverage for {id_col}: "
                f"missing={metrics[MetricNames.MISSING_ID_COUNT]} extra={metrics[MetricNames.EXTRA_ID_COUNT]}"
            )

    def _log_dataset_metrics(
        self,
        stage_name: str,
        dataset: OwnershipDataset,
        *,
        extra_metrics: dict[str, object] | None = None,
    ) -> None:
        metrics = dataframe_metrics(dataset.table, id_col=dataset.id_col)
        for name, value in metrics.items():
            self.logger.metric(
                stage_name,
                name,
                value,
                source_package=PACKAGE_NAME,
                details={"dataset_stage": dataset.stage},
            )
        for name, value in (extra_metrics or {}).items():
            self.logger.metric(
                stage_name,
                name,
                value,
                source_package=PACKAGE_NAME,
            )

    @staticmethod
    def _id_set(table, id_col: str) -> set[str]:
        return set(table[id_col].dropna().astype(str))


@lru_cache(maxsize=1)
def default_ownership_pipeline_orchestrator() -> OwnershipPipelineOrchestrator:
    runtime = RuntimeSettings.from_system()
    classifier = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
    )
    return OwnershipPipelineOrchestrator(
        runtime=runtime,
        classifier=classifier,
        logger=default_structured_logger(),
    )
