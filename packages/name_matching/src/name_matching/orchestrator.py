from __future__ import annotations

from array import array
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
import multiprocessing
import os
from time import perf_counter
from typing import Callable, Iterable

from ownership_shared.logging import StructuredLogger

from .logging import log_columns_run_result, log_run_progress, log_run_result, log_run_start
from .matching import default_ownership_name_matching_helper
from .models import (
    ConservationOwnershipMatcherPlan,
    CorporateOwnershipMatcherPlan,
    FamilyOwnershipMatcherPlan,
    FederalOwnershipMatcherPlan,
    LocalOwnershipMatcherPlan,
    NameMatchColumns,
    NameMatchColumnsResult,
    NameMatchInputRow,
    NameMatchAssignment,
    NameMatchingPlan,
    NameMatchingRunResult,
    NonprofitOwnershipMatcherPlan,
    OwnershipClassMatcherPlan,
    OwnershipMatchBlock,
    StateOwnershipMatcherPlan,
    UnavailableOwnershipMatcherPlan,
)
from .reduction_models import FamilyAddressBatchPlan


def _default_block_plan_set() -> tuple[OwnershipClassMatcherPlan, ...]:
    return default_block_plans()


@dataclass(frozen=True, slots=True)
class NameMatchingOrchestrator:
    block_plans: tuple[OwnershipClassMatcherPlan, ...] = field(default_factory=_default_block_plan_set)

    def build_plan(self, rows: Iterable[NameMatchInputRow]) -> NameMatchingPlan:
        materialized_rows = tuple(rows)
        has_class_labels = self._has_class_labels(materialized_rows)
        if not has_class_labels:
            return NameMatchingPlan(
                blocks=tuple(),
                family_address_batches=tuple(),
                unlabeled_rows=materialized_rows,
                has_class_labels=False,
            )
        blocks = self.partition_rows(materialized_rows)
        family_block = None
        for block in blocks:
            if block.plan.block_name == "family":
                family_block = block
                break
        family_address_batches = (
            self.build_family_address_batches(family_block.rows) if family_block is not None else tuple()
        )
        return NameMatchingPlan(
            blocks=blocks,
            family_address_batches=family_address_batches,
            unlabeled_rows=tuple(),
            has_class_labels=True,
        )

    def partition_rows(self, rows: tuple[NameMatchInputRow, ...]) -> tuple[OwnershipMatchBlock, ...]:
        plans_by_owncd = self._plan_by_owncd()
        grouped_rows: dict[int, list[NameMatchInputRow]] = {}
        for row in rows:
            plan = self.resolve_plan(row, plans_by_owncd=plans_by_owncd)
            grouped_rows.setdefault(plan.owncd, []).append(row)

        blocks: list[OwnershipMatchBlock] = []
        for plan in self.block_plans:
            plan_rows = grouped_rows.get(plan.owncd)
            if plan_rows:
                blocks.append(OwnershipMatchBlock(plan=plan, rows=tuple(plan_rows)))
        return tuple(blocks)

    def resolve_plan(
        self,
        row: NameMatchInputRow,
        *,
        plans_by_owncd: dict[int, OwnershipClassMatcherPlan] | None = None,
    ) -> OwnershipClassMatcherPlan:
        plans_by_owncd = plans_by_owncd or self._plan_by_owncd()
        if row.is_unavailable:
            unavailable_plan = plans_by_owncd.get(-99)
            if unavailable_plan is None:
                raise KeyError("Unavailable matcher plan is not configured.")
            return unavailable_plan

        plan = plans_by_owncd.get(row.owncd)
        if plan is None:
            raise KeyError(f"Unsupported ownership class for name matching: {row.owncd}")
        return plan

    def run(
        self,
        rows: Iterable[NameMatchInputRow],
        *,
        max_workers: int | None = None,
        logger: StructuredLogger | None = None,
    ) -> NameMatchingRunResult:
        materialized_rows = tuple(rows)
        if logger is not None:
            log_run_start(logger, row_count=len(materialized_rows))
        started = perf_counter()
        plan = self.build_plan(materialized_rows)

        if plan.has_class_labels:
            seed_batches, worker_count = self._run_labeled_plan(plan, max_workers=max_workers, logger=logger)
        else:
            seed_batches = [self._run_unlabeled_rows(plan.unlabeled_rows)]
            worker_count = 1

        unique_ownership_seed_keys: set[str] = set()
        unique_household_seed_keys: set[str] = set()
        for batch in seed_batches:
            for assignment in batch:
                unique_ownership_seed_keys.add(assignment.ownership_seed_key)
                if assignment.household_seed_key is not None:
                    unique_household_seed_keys.add(assignment.household_seed_key)
        ownership_id_by_seed: dict[str, str] = {}
        for index, seed_key in enumerate(sorted(unique_ownership_seed_keys), start=1):
            ownership_id_by_seed[seed_key] = f"OWN-{index:07d}"
        del unique_ownership_seed_keys
        household_id_by_seed: dict[str, str] = {}
        for index, seed_key in enumerate(sorted(unique_household_seed_keys), start=1):
            household_id_by_seed[seed_key] = f"HOUSE-{index:07d}"
        del unique_household_seed_keys

        # Convert batch by batch and drop each worker batch as it is consumed, so the worker-side
        # assignments and the final assignments never both exist in full (CA: ~12.7M of each).
        assignments_list: list[NameMatchAssignment] = []
        for batch_index in range(len(seed_batches)):
            for assignment in seed_batches[batch_index]:
                household_id = None
                if assignment.household_seed_key is not None:
                    household_id = household_id_by_seed[assignment.household_seed_key]
                assignments_list.append(
                    NameMatchAssignment(
                        source_id=assignment.source_id,
                        ownership_id=ownership_id_by_seed[assignment.ownership_seed_key],
                        ownership_seed_key=assignment.ownership_seed_key,
                        owncd=assignment.owncd,
                        block_name=assignment.block_name,
                        household_id=household_id,
                        household_seed_key=assignment.household_seed_key,
                    )
                )
            seed_batches[batch_index] = ()
        del seed_batches, ownership_id_by_seed, household_id_by_seed
        assignments = self._in_source_order(assignments_list, materialized_rows)
        run_result = NameMatchingRunResult(
            assignments=assignments,
            plan=plan,
            used_parallelism=plan.has_class_labels and worker_count > 1,
            worker_count=worker_count,
        )
        if logger is not None:
            log_run_result(logger, run_result, elapsed_seconds=perf_counter() - started)
        return run_result

    def run_columns(
        self,
        columns: NameMatchColumns,
        *,
        max_workers: int | None = None,
        logger: StructuredLogger | None = None,
    ) -> NameMatchColumnsResult:
        """Same assignments as run(), computed from column slices so no per-parcel row objects pile up.

        Inputs run() handles with historical quirks (duplicate source ids, rows without class labels)
        are delegated to run() so their output stays identical.
        """
        if not self._columns_are_batchable(columns):
            return self._run_columns_through_rows(columns, max_workers=max_workers, logger=logger)

        row_count = len(columns)
        if logger is not None:
            log_run_start(logger, row_count=row_count)
        started = perf_counter()

        plans_by_owncd = self._plan_by_owncd()
        indices_by_owncd = self._partition_indices(columns, plans_by_owncd)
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
            raise RuntimeError("Name matching left rows without an ownership seed key.")
        ownership_ids = _number_seed_keys(ownership_seed_keys, "OWN")
        household_ids = _number_seed_keys(household_seed_keys, "HOUSE")
        result = NameMatchColumnsResult(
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
    def _columns_are_batchable(columns: NameMatchColumns) -> bool:
        if len(set(columns.source_id)) != len(columns):
            return False
        for owncd, is_unavailable in zip(columns.owncd, columns.is_unavailable):
            if owncd is None and not is_unavailable:
                return False
        return True

    def _run_columns_through_rows(
        self,
        columns: NameMatchColumns,
        *,
        max_workers: int | None,
        logger: StructuredLogger | None,
    ) -> NameMatchColumnsResult:
        result = self.run(columns.to_rows(), max_workers=max_workers, logger=logger)
        assignment_by_id = {assignment.source_id: assignment for assignment in result.assignments}
        ordered = [assignment_by_id[source_id] for source_id in columns.source_id]
        return NameMatchColumnsResult(
            ownership_id=[assignment.ownership_id for assignment in ordered],
            ownership_seed_key=[assignment.ownership_seed_key for assignment in ordered],
            household_id=[assignment.household_id for assignment in ordered],
            household_seed_key=[assignment.household_seed_key for assignment in ordered],
            used_parallelism=result.used_parallelism,
            worker_count=result.worker_count,
        )

    @staticmethod
    def _partition_indices(
        columns: NameMatchColumns,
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
        for key in indices_by_owncd:
            if key not in plans_by_owncd:
                if key == -99:
                    raise KeyError("Unavailable matcher plan is not configured.")
                raise KeyError(f"Unsupported ownership class for name matching: {key}")
        return indices_by_owncd

    @staticmethod
    def _group_by_address(columns: NameMatchColumns, indices: array) -> dict[str, array]:
        groups: dict[str, array] = {}
        for index in indices:
            contact_address = " ".join(columns.combined_address[index].split())
            group = groups.get(contact_address)
            if group is None:
                groups[contact_address] = array("q", (index,))
            else:
                group.append(index)
        return groups

    @staticmethod
    def _in_source_order(
        assignments_list: list[NameMatchAssignment],
        rows: tuple[NameMatchInputRow, ...],
    ) -> tuple[NameMatchAssignment, ...]:
        by_source_id = {assignment.source_id: assignment for assignment in assignments_list}
        if len(by_source_id) == len(assignments_list):
            return tuple(by_source_id[row.source_id] for row in rows)
        # Duplicate source ids: keep the historical rule that every duplicate sorts to its last row position.
        source_order = {row.source_id: index for index, row in enumerate(rows)}
        return tuple(sorted(assignments_list, key=lambda assignment: source_order[assignment.source_id]))

    def _plan_by_owncd(self) -> dict[int, OwnershipClassMatcherPlan]:
        plans_by_owncd: dict[int, OwnershipClassMatcherPlan] = {}
        for plan in self.block_plans:
            plans_by_owncd[plan.owncd] = plan
        return plans_by_owncd

    def build_family_address_batches(
        self,
        rows: tuple[NameMatchInputRow, ...],
    ) -> tuple[FamilyAddressBatchPlan, ...]:
        helper_rows_by_address: dict[str, list[NameMatchInputRow]] = {}
        for row in rows:
            contact_address = " ".join(row.combined_address.split())
            helper_rows_by_address.setdefault(contact_address, []).append(row)

        batches: list[FamilyAddressBatchPlan] = []
        for contact_address, address_rows in helper_rows_by_address.items():
            batches.append(
                FamilyAddressBatchPlan(
                    household_seed_key=self.build_household_seed_key(contact_address, address_rows),
                    contact_address=contact_address,
                    source_ids=tuple(row.source_id for row in address_rows),
                    rows=tuple(address_rows),
                )
            )
        return tuple(batches)

    @staticmethod
    def build_household_seed_key(
        contact_address: str,
        rows: tuple[NameMatchInputRow, ...] | list[NameMatchInputRow],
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
        rows: tuple[NameMatchInputRow, ...] | list[NameMatchInputRow],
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

    @staticmethod
    def _has_class_labels(rows: tuple[NameMatchInputRow, ...]) -> bool:
        for row in rows:
            if not row.is_unavailable and row.owncd is None:
                return False
        return True

    def _run_labeled_plan(
        self,
        plan: NameMatchingPlan,
        *,
        max_workers: int | None,
        logger: StructuredLogger | None = None,
    ) -> tuple[list[tuple[_SeedAssignment, ...]], int]:
        work_items = self._build_labeled_work_items(plan)
        worker_count = _resolve_worker_count(max_workers=max_workers, work_item_count=len(work_items))
        started = perf_counter()
        results_list: list[tuple[_SeedAssignment, ...]] = []
        last_progress_logged = started

        def record(result: tuple[_SeedAssignment, ...]) -> None:
            nonlocal last_progress_logged
            results_list.append(result)
            now = perf_counter()
            if logger is not None and now - last_progress_logged >= _PROGRESS_LOG_INTERVAL_SECONDS:
                log_run_progress(
                    logger,
                    completed_items=len(results_list),
                    total_items=len(work_items),
                    worker_count=worker_count,
                    elapsed_seconds=now - started,
                )
                last_progress_logged = now

        if worker_count == 1:
            for item in work_items:
                record(_execute_labeled_work_item(item))
        else:
            # spawn, not fork. chunksize keeps submissions few: one task per family batch filled the
            # executor's wakeup pipe and blocked submit() forever on large states (AL, 2025 run).
            chunksize = max(1, -(-len(work_items) // (worker_count * 8)))
            with ProcessPoolExecutor(max_workers=worker_count, mp_context=multiprocessing.get_context("spawn")) as executor:
                for result in executor.map(_execute_labeled_work_item, work_items, chunksize=chunksize):
                    record(result)
        return results_list, worker_count

    def _run_unlabeled_rows(
        self,
        rows: tuple[NameMatchInputRow, ...],
    ) -> tuple[_SeedAssignment, ...]:
        return _execute_unlabeled_rows(rows)

    @staticmethod
    def _build_labeled_work_items(
        plan: NameMatchingPlan,
    ) -> tuple[_LabeledWorkItem, ...]:
        work_items: list[_LabeledWorkItem] = []
        for block in plan.blocks:
            if block.plan.block_name == "family":
                for batch in plan.family_address_batches:
                    work_items.append(
                        _LabeledWorkItem(
                            kind="family_batch",
                            plan=block.plan,
                            rows=tuple(),
                            batch=batch,
                        )
                    )
                continue
            work_items.append(_LabeledWorkItem(kind="block", plan=block.plan, rows=block.rows, batch=None))
        return tuple(work_items)


@dataclass(frozen=True, slots=True)
class _SeedAssignment:
    source_id: str
    ownership_seed_key: str
    owncd: int | None
    block_name: str
    household_seed_key: str | None = None


@dataclass(frozen=True, slots=True)
class _LabeledWorkItem:
    kind: str
    plan: OwnershipClassMatcherPlan
    rows: tuple[NameMatchInputRow, ...]
    batch: FamilyAddressBatchPlan | None = None


_PROGRESS_LOG_INTERVAL_SECONDS = 30.0
_DEFAULT_MAX_WORKERS = 24
_FAMILY_TASK_ROWS = 20_000


@dataclass(frozen=True, slots=True)
class _ColumnTask:
    plan: OwnershipClassMatcherPlan
    indices: array
    columns: NameMatchColumns
    # Family tasks only: (contact_address, row_count) per address, rows laid out back to back.
    groups: tuple[tuple[str, int], ...] | None = None


_ColumnTaskResult = tuple[array, list[str], list[str | None]]


def _iter_column_tasks(
    columns: NameMatchColumns,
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
                household_seed_key=NameMatchingOrchestrator.build_household_seed_key(contact_address, address_rows),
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


def _execute_labeled_work_item(work_item: _LabeledWorkItem) -> tuple[_SeedAssignment, ...]:
    if work_item.kind == "family_batch":
        if work_item.batch is None:
            raise ValueError("Family batch work item must include a batch plan.")
        return _execute_family_batch(work_item.batch)
    return _execute_block_rows(work_item.plan, work_item.rows)


def _execute_family_batch(batch: FamilyAddressBatchPlan) -> tuple[_SeedAssignment, ...]:
    helper = default_ownership_name_matching_helper()
    raw_owner_texts = tuple(str(row.owner1 or "") for row in batch.rows)
    reduction_plan = helper.build_name_reduction_plan_for_owncd(raw_owner_texts, owncd=45)
    ownership_seed_keys = NameMatchingOrchestrator.build_family_ownership_seed_keys(batch.rows, reduction_plan)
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
    rows: tuple[NameMatchInputRow, ...],
) -> tuple[_SeedAssignment, ...]:
    helper = default_ownership_name_matching_helper()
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


def _execute_unlabeled_rows(rows: tuple[NameMatchInputRow, ...]) -> tuple[_SeedAssignment, ...]:
    helper = default_ownership_name_matching_helper()
    available_rows_list: list[NameMatchInputRow] = []
    for row in rows:
        if not row.is_unavailable:
            available_rows_list.append(row)
    available_rows = tuple(available_rows_list)
    raw_owner_text_list: list[str] = []
    for row in available_rows:
        raw_owner_text_list.append(
            helper.build_matching_text(
                cleaned_owner=row.cleaned_owner,
                owner1=row.owner1,
                owner2=row.owner2,
            )
        )
    raw_owner_texts = tuple(raw_owner_text_list)
    reduction_plan = helper.build_name_reduction_plan(raw_owner_texts, canonical_entity_lookup={})
    assignments: list[_SeedAssignment] = []
    for row in rows:
        if row.is_unavailable:
            assignments.append(
                _SeedAssignment(
                    source_id=row.source_id,
                    ownership_seed_key=f"UNLABELED|SINGLETON:{row.source_id}",
                    owncd=row.owncd,
                    block_name="unlabeled",
                )
            )
            continue
        assignments.append(
            _SeedAssignment(
                source_id=row.source_id,
                ownership_seed_key=_build_block_seed_key(
                    helper=helper,
                    block_name="unlabeled",
                    row=row,
                    reduction_plan=reduction_plan,
                ),
                owncd=row.owncd,
                block_name="unlabeled",
            )
        )
    return tuple(assignments)


def _build_block_seed_key(
    *,
    helper,
    block_name: str,
    row: NameMatchInputRow,
    reduction_plan,
) -> str:
    matching_text = helper.build_matching_text(
        cleaned_owner=row.cleaned_owner,
        owner1=row.owner1,
        owner2=row.owner2,
    )
    normalized_raw_owner = helper.normalize_raw_owner_key(matching_text)
    if not normalized_raw_owner:
        return f"BLOCK:{block_name.upper()}|SINGLETON:{row.source_id}"

    cleaned_owner = helper.build_cleaned_owner_key(normalized_raw_owner)
    if not cleaned_owner:
        return f"BLOCK:{block_name.upper()}|SINGLETON:{row.source_id}"

    seed_key = reduction_plan.seed_lookup.name_to_seed_key.get(cleaned_owner)
    if seed_key is None:
        return f"BLOCK:{block_name.upper()}|NAME:{cleaned_owner}"
    return f"BLOCK:{block_name.upper()}|{seed_key}"


@lru_cache(maxsize=1)
def default_block_plans() -> tuple[OwnershipClassMatcherPlan, ...]:
    return (
        FederalOwnershipMatcherPlan(),
        StateOwnershipMatcherPlan(),
        LocalOwnershipMatcherPlan(),
        CorporateOwnershipMatcherPlan(),
        ConservationOwnershipMatcherPlan(),
        NonprofitOwnershipMatcherPlan(),
        FamilyOwnershipMatcherPlan(),
        UnavailableOwnershipMatcherPlan(),
    )


@lru_cache(maxsize=1)
def default_name_matching_orchestrator() -> NameMatchingOrchestrator:
    return NameMatchingOrchestrator()
