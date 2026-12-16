from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import os
from typing import Callable, TypeVar

from ..schemas.io import ClassificationRow
from ..text_cleaning.normalization_resources import NormalizationResources

ChunkResult = TypeVar("ChunkResult")


@dataclass(frozen=True, slots=True)
class ParallelWorkerSpec:
    keyword_path: str
    normalization_path: str
    model_path: str


@dataclass(frozen=True, slots=True)
class ChunkWorkItem:
    worker_spec: ParallelWorkerSpec
    rows: tuple[ClassificationRow, ...]


def chunk_rows(
    rows: tuple[ClassificationRow, ...],
    chunk_size: int,
) -> tuple[tuple[ClassificationRow, ...], ...]:
    return tuple(
        rows[index : index + chunk_size]
        for index in range(0, len(rows), chunk_size)
    )


def resolve_worker_count(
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


def normalization_source_path(resources: NormalizationResources):
    return resources.source_path


def run_chunks_in_pool(
    work_items: tuple[ChunkWorkItem, ...],
    worker_fn: Callable[[ChunkWorkItem], tuple[ChunkResult, ...]],
    *,
    worker_count: int,
    on_chunk_done: Callable[[int, int], None],
) -> tuple[ChunkResult, ...]:
    """Run chunks on a process pool; keep at most worker_count in flight and return results in input order.

    on_chunk_done receives (completed_chunks, completed_rows) after each chunk. A failing chunk raises
    from future.result(); the executor still waits for chunks already in flight before the error propagates.
    """
    total_chunks = len(work_items)
    completed_chunks = 0
    completed_rows = 0
    chunk_results: list[tuple[ChunkResult, ...] | None] = [None] * total_chunks
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        pending = {
            executor.submit(worker_fn, work_items[index]): index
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
                on_chunk_done(completed_chunks, completed_rows)
                if next_index < total_chunks:
                    pending[executor.submit(worker_fn, work_items[next_index])] = next_index
                    next_index += 1
    return tuple(result for chunk_result in chunk_results if chunk_result is not None for result in chunk_result)
