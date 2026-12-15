from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
import os
from time import perf_counter
from typing import Iterable

from ownership_shared.logging import StructuredLogger

from .core.features import ClassificationFeatureBuilder
from .core.inference import LinearClassifierInference
from .logging import log_batch_failed, log_batch_progress, log_batch_result, log_batch_start
from .core.normalization import OwnershipNormalizer
from .core.reconcile import ClassificationReconciler
from .resources.keyword_resources import ClassificationKeywordResources
from .resources.model_assets import ClassificationModelAssets
from .resources.normalization_resources import NormalizationResources
from .schemas.io import ClassificationRow
from .schemas.results import (
    ClassificationBatchResult,
    ClassificationFeatureResult,
    ClassificationResult,
    HardGateResult,
    LinearModelInferenceResult,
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
        worker_count = _resolve_worker_count(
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

        normalization_path = _normalization_source_path(self.normalization_resources)
        if normalization_path is None:
            raise ValueError("Parallel classification requires file-backed normalization resources.")
        spec = _ParallelWorkerSpec(
            keyword_path=str(self.keyword_resources.source_path),
            normalization_path=str(normalization_path),
            model_path=str(self.model_assets.model_path),
        )
        work_items = tuple(_chunk_rows(rows, resolved_chunk_size))
        total_chunks = len(work_items)
        completed_chunks = 0
        completed_rows = 0
        last_progress_logged = started
        chunk_results: list[tuple[ClassificationResult, ...] | None] = [None] * total_chunks
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            pending = {
                executor.submit(_classify_chunk_in_worker, _ChunkWorkItem(worker_spec=spec, rows=work_items[index])): index
                for index in range(min(worker_count, total_chunks))
            }
            next_index = len(pending)
            while pending:
                done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    chunk_result = future.result()
                    chunk_results[index] = chunk_result
                    completed_chunks += 1
                    completed_rows += len(chunk_result)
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
                    if next_index < total_chunks:
                        pending[executor.submit(
                            _classify_chunk_in_worker,
                            _ChunkWorkItem(worker_spec=spec, rows=work_items[next_index]),
                        )] = next_index
                        next_index += 1
        results = tuple(result for chunk_result in chunk_results if chunk_result is not None for result in chunk_result)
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
        normalization_path = _normalization_source_path(self.normalization_resources)
        return (
            self.keyword_resources.source_path is not None
            and self.keyword_resources.source_path.exists()
            and self.model_assets.model_path is not None
            and self.model_assets.model_path.exists()
            and normalization_path is not None
            and normalization_path.exists()
        )


@dataclass(frozen=True, slots=True)
class _ParallelWorkerSpec:
    keyword_path: str
    normalization_path: str
    model_path: str


@dataclass(frozen=True, slots=True)
class _ChunkWorkItem:
    worker_spec: _ParallelWorkerSpec
    rows: tuple[ClassificationRow, ...]


@lru_cache(maxsize=1)
def _worker_adapter(spec: _ParallelWorkerSpec) -> ClassificationPipelineAdapter:
    # Built once per worker process; every chunk after the first reuses it.
    return ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_json(spec.keyword_path),
        normalization_resources=NormalizationResources.from_csv(spec.normalization_path),
        model_assets=ClassificationModelAssets.from_json(spec.model_path),
    )


def _classify_chunk_in_worker(work_item: _ChunkWorkItem) -> tuple[ClassificationResult, ...]:
    adapter = _worker_adapter(work_item.worker_spec)
    return tuple(adapter.classify_row(row) for row in work_item.rows)


def _chunk_rows(
    rows: tuple[ClassificationRow, ...],
    chunk_size: int,
) -> tuple[tuple[ClassificationRow, ...], ...]:
    return tuple(
        rows[index : index + chunk_size]
        for index in range(0, len(rows), chunk_size)
    )


def _resolve_worker_count(
    *,
    max_workers: int | None,
    row_count: int,
    chunk_size: int,
    can_parallelize: bool,
) -> int:
    if not can_parallelize or row_count <= chunk_size:
        return 1
    work_item_count = max(1, (row_count + chunk_size - 1) // chunk_size)
    if max_workers is not None:
        return max(1, min(max_workers, work_item_count))
    cpu_total = os.cpu_count() or 1
    return max(1, min(max(cpu_total - 1, 1), work_item_count))


def _normalization_source_path(resources: NormalizationResources):
    if resources.source_path is None:
        return None
    return resources.source_path
