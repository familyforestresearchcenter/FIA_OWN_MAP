from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter
from typing import Iterable

from ownership_shared.logging import StructuredLogger

from ..features.builder import ClassificationFeatureBuilder
from ..keywords.keyword_resources import ClassificationKeywordResources
from ..logging import log_batch_failed, log_batch_progress, log_batch_result, log_batch_start
from ..model.inference import LinearClassifierInference
from ..model.model_assets import ClassificationModelAssets
from ..model.reconcile import ClassificationReconciler
from ..schemas.io import ClassificationRow
from ..schemas.results import (
    ClassificationBatchResult,
    ClassificationFeatureResult,
    ClassificationResult,
    HardGateResult,
    LinearModelInferenceResult,
)
from ..text_cleaning.normalization import OwnershipNormalizer
from ..text_cleaning.normalization_resources import NormalizationResources
from .parallel import (
    ChunkWorkItem,
    ParallelWorkerSpec,
    chunk_rows,
    normalization_source_path,
    resolve_worker_count,
    run_chunks_in_pool,
)


@dataclass(slots=True)
class ClassificationPipelineAdapter:
    keyword_resources: ClassificationKeywordResources
    normalization_resources: NormalizationResources
    model_assets: ClassificationModelAssets
    normalizer: OwnershipNormalizer = field(default_factory=OwnershipNormalizer)
    feature_builder: ClassificationFeatureBuilder = field(default_factory=ClassificationFeatureBuilder)
    inference: LinearClassifierInference = field(default_factory=LinearClassifierInference)
    reconciler: ClassificationReconciler = field(default_factory=ClassificationReconciler)
    progress_log_interval_seconds: float = 30.0

    def classify_rows(
        self,
        rows: Iterable[ClassificationRow],
        *,
        max_workers: int | None = None,
        chunk_size: int = 1000,
        logger: StructuredLogger | None = None,
    ) -> ClassificationBatchResult:
        started = perf_counter()
        try:
            return self._classify_rows(
                rows, max_workers=max_workers, chunk_size=chunk_size, logger=logger, started=started
            )
        except Exception as exc:
            if logger is not None:
                log_batch_failed(logger, exc, elapsed_seconds=perf_counter() - started)
            raise

    def _classify_rows(
        self,
        rows: Iterable[ClassificationRow],
        *,
        max_workers: int | None,
        chunk_size: int,
        logger: StructuredLogger | None,
        started: float,
    ) -> ClassificationBatchResult:
        rows = tuple(rows)
        resolved_chunk_size = max(1, chunk_size)
        if logger is not None:
            log_batch_start(
                logger,
                row_count=len(rows),
                chunk_size=resolved_chunk_size,
                max_workers=max_workers,
            )
        worker_count = resolve_worker_count(
            max_workers=max_workers,
            row_count=len(rows),
            chunk_size=resolved_chunk_size,
            can_parallelize=self._can_parallelize(),
        )
        if worker_count == 1:
            results = tuple(self.classify_row(row) for row in rows)
            batch_result = ClassificationBatchResult.from_results(
                results,
                used_parallelism=False,
                worker_count=1,
                chunk_size=resolved_chunk_size,
            )
            if logger is not None:
                log_batch_result(logger, batch_result, elapsed_seconds=perf_counter() - started)
            return batch_result

        normalization_path = normalization_source_path(self.normalization_resources)
        if normalization_path is None:
            raise ValueError("Parallel classification requires file-backed normalization resources.")
        spec = ParallelWorkerSpec(
            keyword_path=str(self.keyword_resources.source_path),
            normalization_path=str(normalization_path),
            model_path=str(self.model_assets.model_path),
        )
        work_items = tuple(
            ChunkWorkItem(worker_spec=spec, rows=chunk) for chunk in chunk_rows(rows, resolved_chunk_size)
        )
        total_chunks = len(work_items)
        last_progress_logged = started

        def log_progress(completed_chunks: int, completed_rows: int) -> None:
            nonlocal last_progress_logged
            now = perf_counter()
            should_log_progress = (
                logger is not None
                and completed_chunks < total_chunks
                and now - last_progress_logged >= self.progress_log_interval_seconds
            )
            if should_log_progress:
                log_batch_progress(
                    logger,
                    completed_chunks=completed_chunks,
                    total_chunks=total_chunks,
                    completed_rows=completed_rows,
                    total_rows=len(rows),
                    worker_count=worker_count,
                    chunk_size=resolved_chunk_size,
                    elapsed_seconds=now - started,
                )
                last_progress_logged = now

        results = run_chunks_in_pool(
            work_items,
            _classify_chunk_in_worker,
            worker_count=worker_count,
            on_chunk_done=log_progress,
        )
        batch_result = ClassificationBatchResult.from_results(
            results,
            used_parallelism=True,
            worker_count=worker_count,
            chunk_size=resolved_chunk_size,
        )
        if logger is not None:
            log_batch_result(logger, batch_result, elapsed_seconds=perf_counter() - started)
        return batch_result

    def classify_row(self, row: ClassificationRow) -> ClassificationResult:
        normalized = self.normalizer.normalize_row(row, self.normalization_resources)

        hard_gate = self._evaluate_hard_gate(normalized.owner1, normalized.owner2)
        if hard_gate.locked:
            features = ClassificationFeatureResult()
            model_result = LinearModelInferenceResult(
                available=False,
                top_label=None,
                scores=tuple(),
                reason="hard_gate_skipped_model",
            )
        else:
            built_features = self.feature_builder.build(row, normalized, self.keyword_resources)
            model_result = self.inference.score(built_features, self.model_assets)
            features = ClassificationFeatureResult(
                feature_values={name: value for name, value in built_features.feature_values.items() if value},
                matched_groups={name: terms for name, terms in built_features.matched_groups.items() if terms},
                feature_count=len(built_features.feature_values),
            )

        reconciliation = self.reconciler.reconcile(hard_gate, model_result)

        return ClassificationResult(
            row=row,
            normalized=normalized.combined_text,
            hard_gate=hard_gate,
            features=features,
            model=model_result,
            reconciliation=reconciliation,
        )

    def _evaluate_hard_gate(self, owner1: str, owner2: str) -> HardGateResult:
        combined_text = " ".join(part for part in (owner1, owner2) if part).strip()
        if not combined_text:
            return HardGateResult(assigned_class=-99, reason="explicit_unavailable_owner", locked=True)
        for definition in self.keyword_resources.hard_match_definitions((owner1, owner2)):
            if definition.owncd is not None:
                return HardGateResult(
                    assigned_class=definition.owncd,
                    reason=f"hard_match:{definition.name}",
                    locked=True,
                )
        return HardGateResult()

    def _can_parallelize(self) -> bool:
        normalization_path = normalization_source_path(self.normalization_resources)
        return (
            self.keyword_resources.source_path is not None
            and self.keyword_resources.source_path.exists()
            and self.model_assets.model_path is not None
            and self.model_assets.model_path.exists()
            and normalization_path is not None
            and normalization_path.exists()
        )


@lru_cache(maxsize=1)
def _worker_adapter(spec: ParallelWorkerSpec) -> ClassificationPipelineAdapter:
    # Built once per worker process; every chunk after the first reuses it.
    return ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_json(spec.keyword_path),
        normalization_resources=NormalizationResources.from_csv(spec.normalization_path),
        model_assets=ClassificationModelAssets.from_json(spec.model_path),
    )


def _classify_chunk_in_worker(work_item: ChunkWorkItem) -> tuple[ClassificationResult, ...]:
    adapter = _worker_adapter(work_item.worker_spec)
    return tuple(adapter.classify_row(row) for row in work_item.rows)
