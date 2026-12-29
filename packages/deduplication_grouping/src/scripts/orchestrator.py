from __future__ import annotations

from array import array
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
import multiprocessing
import os
from time import perf_counter
from typing import Callable

from shared.src.helpers.logging import StructuredLogger

from ..helpers.logging import log_columns_run_result, log_run_progress, log_run_start
from ..helpers.matching import default_deduplication_grouping_helper
from ..schemas.models import (
    FamilyAddressBatchPlan,
    GroupingColumns,
    GroupingColumnsResult,
    GroupingInputRow,
    OwnershipClassMatcherPlan,
)

_ERROR_SAMPLE_LIMIT = 10


def _default_block_plan_set() -> tuple[OwnershipClassMatcherPlan, ...]:
    return default_block_plans()


@dataclass(frozen=True, slots=True)
class DeduplicationGroupingOrchestrator:
    block_plans: tuple[OwnershipClassMatcherPlan, ...] = field(default_factory=_default_block_plan_set)

    def run_columns(
        self,
        columns: GroupingColumns,
        *,
        max_workers: int | None = None,
        logger: StructuredLogger | None = None,
    ) -> GroupingColumnsResult:
        """Assign ownership and household ids from column slices so no per-parcel row objects pile up.

        Raises ValueError, before any work or logging, when source ids repeat or when an owncd
        (for rows not flagged is_unavailable) has no configured block plan.
        """
        row_count = len(columns)
        _require_unique_source_ids(columns)
        plans_by_owncd = self._plan_by_owncd()
        indices_by_owncd = self._partition_indices(columns, plans_by_owncd)

        if logger is not None:
            log_run_start(logger, row_count=row_count)
        started = perf_counter()

        ownership_seed_keys: list[str | None] = [None] * row_count
        household_seed_keys: list[str | None] = [None] * row_count

        block_count = 0
        matching_blocks: list[tuple[OwnershipClassMatcherPlan, array]] = []
        for plan in self.block_plans:
            indices = indices_by_owncd.pop(plan.owncd, None)
            if not indices:
                continue
            block_count += 1
            if plan.assign_singletons_directly:
                # Same key _execute_block_rows gives these rows; they need no name work.
                for index in indices:
                    ownership_seed_keys[index] = f"BLOCK:{plan.block_name.upper()}|SINGLETON:{columns.source_id[index]}"
                continue
            matching_blocks.append((plan, indices))
        del indices_by_owncd

        family_groups: dict[str, array] = {}
        task_estimate = 0
        matching_rows = 0
        for plan, indices in matching_blocks:
            matching_rows += len(indices)
            if plan.block_name == "family":
                family_groups = self._group_by_address(columns, indices)
                task_estimate += max(1, -(-len(indices) // _FAMILY_TASK_ROWS))
            else:
                task_estimate += 1

        worker_count = _resolve_worker_count(max_workers=max_workers, work_item_count=task_estimate)
        completed_rows = 0
        last_progress_logged = perf_counter()

        def record(result: tuple[array, list[str], list[str | None]]) -> None:
            nonlocal completed_rows, last_progress_logged
            indices, ownership_keys, household_keys = result
            for index, ownership_key, household_key in zip(indices, ownership_keys, household_keys):
                ownership_seed_keys[index] = ownership_key
                household_seed_keys[index] = household_key
            completed_rows += len(indices)
            now = perf_counter()
            if logger is not None and now - last_progress_logged >= _PROGRESS_LOG_INTERVAL_SECONDS:
                log_run_progress(
                    logger,
                    completed_items=completed_rows,
                    total_items=matching_rows,
                    worker_count=worker_count,
                    elapsed_seconds=now - started,
                )
                last_progress_logged = now

        tasks = _iter_column_tasks(columns, matching_blocks, family_groups)
        _run_column_tasks(tasks, worker_count=worker_count, on_result=record)
        family_batch_count = len(family_groups)
        del family_groups, matching_blocks

        if None in ownership_seed_keys:
            raise RuntimeError("Deduplication and grouping left rows without an ownership seed key.")
        ownership_ids = _number_seed_keys(ownership_seed_keys, "OWN")
        household_ids = _number_seed_keys(household_seed_keys, "HOUSE")
        result = GroupingColumnsResult(
            ownership_id=ownership_ids,
            ownership_seed_key=ownership_seed_keys,
            household_id=household_ids,
            household_seed_key=household_seed_keys,
            used_parallelism=worker_count > 1,
            worker_count=worker_count,
        )
        if logger is not None:
            log_columns_run_result(
                logger,
                row_count=row_count,
                ownership_id_count=len(set(ownership_ids)),
                worker_count=worker_count,
                used_parallelism=result.used_parallelism,
                block_count=block_count,
                family_batch_count=family_batch_count,
                elapsed_seconds=perf_counter() - started,
            )
        return result

    @staticmethod
    def _partition_indices(
        columns: GroupingColumns,
        plans_by_owncd: dict[int, OwnershipClassMatcherPlan],
    ) -> dict[int, array]:
        indices_by_owncd: dict[int, array] = {}
        for index, (owncd, is_unavailable) in enumerate(zip(columns.owncd, columns.is_unavailable)):
            key = -99 if is_unavailable else owncd
            indices = indices_by_owncd.get(key)
            if indices is None:
                indices_by_owncd[key] = array("q", (index,))
            else:
                indices.append(index)
        unsupported = [key for key in indices_by_owncd if key not in plans_by_owncd]
        if unsupported:
            unsupported.sort(key=lambda key: (key is None, key or 0))
            raise ValueError(
                f"Unsupported ownership class for deduplication and grouping (no block plan for owncd): {unsupported!r}"
            )
        return indices_by_owncd

    @staticmethod
    def _group_by_address(columns: GroupingColumns, indices: array) -> dict[str, array]:
        groups: dict[str, array] = {}
        for index in indices:
            contact_address = " ".join(columns.combined_address[index].split())
            group = groups.get(contact_address)
            if group is None:
                groups[contact_address] = array("q", (index,))
            else:
                group.append(index)
        return groups

    def _plan_by_owncd(self) -> dict[int, OwnershipClassMatcherPlan]:
        plans_by_owncd: dict[int, OwnershipClassMatcherPlan] = {}
        for plan in self.block_plans:
            plans_by_owncd[plan.owncd] = plan
        return plans_by_owncd

    @staticmethod
    def build_household_seed_key(
        contact_address: str,
        rows: tuple[GroupingInputRow, ...] | list[GroupingInputRow],
    ) -> str:
        if contact_address:
            return f"HOUSE:{contact_address.upper()}"
        source_ids: list[str] = []
        for row in rows:
            source_ids.append(row.source_id)
        source_ids.sort()
        return f"HOUSE:SINGLETON:{'|'.join(source_ids)}"

    @staticmethod
    def build_family_ownership_seed_keys(
        rows: tuple[GroupingInputRow, ...] | list[GroupingInputRow],
        reduction_plan,
    ) -> dict[str, str]:
        index_to_cleaned_name: dict[int, str] = {}
        for cleaned_name, indices in reduction_plan.cleaned_name_index.items():
            for index in indices:
                index_to_cleaned_name[index] = cleaned_name

        ownership_seed_keys: dict[str, str] = {}
        for index, row in enumerate(rows):
            normalized_cleaned_owner = " ".join(str(row.cleaned_owner or "").upper().split())
            if normalized_cleaned_owner:
                base_seed_key = f"NAME:{normalized_cleaned_owner}"
            else:
                cleaned_name = index_to_cleaned_name.get(index)
                if cleaned_name is None:
                    base_seed_key = f"SKIP:{row.source_id}"
                else:
                    base_seed_key = reduction_plan.seed_lookup.name_to_seed_key[cleaned_name]
            generation_key = "GENERATIONAL" if row.is_junior else "PRIMARY"
            ownership_seed_keys[row.source_id] = f"{base_seed_key}|{generation_key}"
        return ownership_seed_keys


def _require_unique_source_ids(columns: GroupingColumns) -> None:
    counts = Counter(columns.source_id)
    duplicates = [source_id for source_id, count in counts.items() if count > 1]
    if duplicates:
        sample = duplicates[:_ERROR_SAMPLE_LIMIT]
        raise ValueError(
            f"Deduplication and grouping requires unique source_id values; "
            f"{len(duplicates)} duplicated id(s), e.g. {sample!r}"
        )


@dataclass(frozen=True, slots=True)
class _SeedAssignment:
    source_id: str
    ownership_seed_key: str
    owncd: int | None
    block_name: str
    household_seed_key: str | None = None


_PROGRESS_LOG_INTERVAL_SECONDS = 30.0
_DEFAULT_MAX_WORKERS = 24
_FAMILY_TASK_ROWS = 20_000


@dataclass(frozen=True, slots=True)
class _ColumnTask:
    plan: OwnershipClassMatcherPlan
    indices: array
    columns: GroupingColumns
    # Family tasks only: (contact_address, row_count) per address, rows laid out back to back.
    groups: tuple[tuple[str, int], ...] | None = None


_ColumnTaskResult = tuple[array, list[str], list[str | None]]


def _iter_column_tasks(
    columns: GroupingColumns,
    matching_blocks: list[tuple[OwnershipClassMatcherPlan, array]],
    family_groups: dict[str, array],
) -> Iterator[_ColumnTask]:
    # Lazy on purpose: each task carries its own column slice, so only the in-flight ones exist.
    for plan, indices in matching_blocks:
        if plan.block_name != "family":
            yield _ColumnTask(plan=plan, indices=indices, columns=columns.take(indices))
            continue
        chunk_indices = array("q")
        chunk_groups: list[tuple[str, int]] = []
        for contact_address, group in family_groups.items():
            chunk_indices.extend(group)
            chunk_groups.append((contact_address, len(group)))
            if len(chunk_indices) >= _FAMILY_TASK_ROWS:
                yield _ColumnTask(plan, chunk_indices, columns.take(chunk_indices), tuple(chunk_groups))
                chunk_indices = array("q")
                chunk_groups = []
        if chunk_groups:
            yield _ColumnTask(plan, chunk_indices, columns.take(chunk_indices), tuple(chunk_groups))


def _run_column_tasks(
    tasks: Iterator[_ColumnTask],
    *,
    worker_count: int,
    on_result: Callable[[_ColumnTaskResult], None],
) -> None:
    if worker_count == 1:
        for task in tasks:
            on_result(_execute_column_task(task))
        return
    # Bounded in-flight window: submitting every task up front would hold the whole state's slices in memory.
    max_in_flight = worker_count * 2
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=multiprocessing.get_context("spawn")) as executor:
        pending: set = set()
        for task in tasks:
            pending.add(executor.submit(_execute_column_task, task))
            while len(pending) >= max_in_flight:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    on_result(future.result())
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                on_result(future.result())


def _execute_column_task(task: _ColumnTask) -> _ColumnTaskResult:
    rows = task.columns.to_rows()
    if task.groups is None:
        assignments = list(_execute_block_rows(task.plan, rows))
    else:
        assignments = []
        start = 0
        for contact_address, count in task.groups:
            address_rows = rows[start : start + count]
            start += count
            batch = FamilyAddressBatchPlan(
                household_seed_key=DeduplicationGroupingOrchestrator.build_household_seed_key(contact_address, address_rows),
                contact_address=contact_address,
                source_ids=tuple(row.source_id for row in address_rows),
                rows=address_rows,
            )
            assignments.extend(_execute_family_batch(batch))
    return (
        task.indices,
        [assignment.ownership_seed_key for assignment in assignments],
        [assignment.household_seed_key for assignment in assignments],
    )


def _number_seed_keys(seed_keys: list[str | None], prefix: str) -> list[str | None]:
    unique_seed_keys = {seed_key for seed_key in seed_keys if seed_key is not None}
    id_by_seed = {
        seed_key: f"{prefix}-{index:07d}" for index, seed_key in enumerate(sorted(unique_seed_keys), start=1)
    }
    return [None if seed_key is None else id_by_seed[seed_key] for seed_key in seed_keys]


def _resolve_worker_count(*, max_workers: int | None, work_item_count: int) -> int:
    if work_item_count <= 1:
        return 1
    if max_workers is None:
        max_workers = max((os.cpu_count() or 1) - 1, 1)
    # The cap applies to explicit values too: the pipeline passes runtime.num_processes (~cpu count).
    return max(1, min(max_workers, _DEFAULT_MAX_WORKERS, work_item_count))


def _execute_family_batch(batch: FamilyAddressBatchPlan) -> tuple[_SeedAssignment, ...]:
    helper = default_deduplication_grouping_helper()
    raw_owner_texts = tuple(str(row.owner1 or "") for row in batch.rows)
    reduction_plan = helper.build_name_reduction_plan_for_owncd(raw_owner_texts, owncd=45)
    ownership_seed_keys = DeduplicationGroupingOrchestrator.build_family_ownership_seed_keys(batch.rows, reduction_plan)
    assignments: list[_SeedAssignment] = []
    for source_id in batch.source_ids:
        assignments.append(
            _SeedAssignment(
                source_id=source_id,
                ownership_seed_key=f"BLOCK:FAMILY|{ownership_seed_keys[source_id]}",
                owncd=45,
                block_name="family",
                household_seed_key=f"BLOCK:FAMILY|{batch.household_seed_key}",
            )
        )
    return tuple(assignments)


def _execute_block_rows(
    plan: OwnershipClassMatcherPlan,
    rows: tuple[GroupingInputRow, ...],
) -> tuple[_SeedAssignment, ...]:
    helper = default_deduplication_grouping_helper()
    if plan.assign_singletons_directly:
        assignments: list[_SeedAssignment] = []
        for row in rows:
            assignments.append(
                _SeedAssignment(
                    source_id=row.source_id,
                    ownership_seed_key=f"BLOCK:{plan.block_name.upper()}|SINGLETON:{row.source_id}",
                    owncd=row.owncd,
                    block_name=plan.block_name,
                )
            )
        return tuple(assignments)

    raw_owner_text_list: list[str] = []
    for row in rows:
        raw_owner_text_list.append(
            helper.build_matching_text(
                cleaned_owner=row.cleaned_owner,
                owner1=row.owner1,
                owner2=row.owner2,
            )
        )
    raw_owner_texts = tuple(raw_owner_text_list)
    reduction_plan = helper.build_name_reduction_plan_for_owncd(raw_owner_texts, owncd=plan.owncd)
    assignments: list[_SeedAssignment] = []
    for row in rows:
        assignments.append(
            _SeedAssignment(
                source_id=row.source_id,
                ownership_seed_key=_build_block_seed_key(
                    helper=helper,
                    block_name=plan.block_name,
                    row=row,
                    reduction_plan=reduction_plan,
                ),
                owncd=row.owncd,
                block_name=plan.block_name,
            ),
        )
    return tuple(assignments)


def _build_block_seed_key(
    *,
    helper,
    block_name: str,
    row: GroupingInputRow,
    reduction_plan,
) -> str:
    matching_text = helper.build_matching_text(
        cleaned_owner=row.cleaned_owner,
        owner1=row.owner1,
        owner2=row.owner2,
    )
    # matching_text is already whitespace-normalized.
    if not matching_text:
        return f"BLOCK:{block_name.upper()}|SINGLETON:{row.source_id}"

    cleaned_owner = helper.build_cleaned_owner_key(matching_text)
    if not cleaned_owner:
        return f"BLOCK:{block_name.upper()}|SINGLETON:{row.source_id}"

    seed_key = reduction_plan.seed_lookup.name_to_seed_key.get(cleaned_owner)
    if seed_key is None:
        return f"BLOCK:{block_name.upper()}|NAME:{cleaned_owner}"
    return f"BLOCK:{block_name.upper()}|{seed_key}"


@lru_cache(maxsize=1)
def default_block_plans() -> tuple[OwnershipClassMatcherPlan, ...]:
    return (
        OwnershipClassMatcherPlan(25, "federal"),
        OwnershipClassMatcherPlan(31, "state"),
        OwnershipClassMatcherPlan(32, "local"),
        OwnershipClassMatcherPlan(41, "corporate"),
        OwnershipClassMatcherPlan(42, "conservation"),
        OwnershipClassMatcherPlan(43, "nonprofit"),
        OwnershipClassMatcherPlan(45, "family", disambiguate_by_address=True, preserve_junior_flag=True),
        OwnershipClassMatcherPlan(-99, "unavailable", assign_singletons_directly=True),
    )


@lru_cache(maxsize=1)
def default_deduplication_grouping_orchestrator() -> DeduplicationGroupingOrchestrator:
    return DeduplicationGroupingOrchestrator()
