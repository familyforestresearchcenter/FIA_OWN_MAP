import json
from dataclasses import FrozenInstanceError

import pytest

from deduplication_grouping import (
    GroupingColumns,
    GroupingInputRow,
    DeduplicationGroupingOrchestrator,
    default_deduplication_grouping_logger,
    default_block_plans,
)


def _plan_flags(block_name: str, *, singletons=False, address=False, junior=False) -> dict:
    return {
        "block_name": block_name,
        "assign_singletons_directly": singletons,
        "disambiguate_by_address": address,
        "preserve_junior_flag": junior,
    }


def test_default_block_plans_cover_current_ownership_classes() -> None:
    got = {
        plan.owncd: {
            "block_name": plan.block_name,
            "assign_singletons_directly": plan.assign_singletons_directly,
            "disambiguate_by_address": plan.disambiguate_by_address,
            "preserve_junior_flag": plan.preserve_junior_flag,
        }
        for plan in default_block_plans()
    }
    expected = {
        25: _plan_flags("federal"),
        31: _plan_flags("state"),
        32: _plan_flags("local"),
        41: _plan_flags("corporate"),
        42: _plan_flags("conservation"),
        43: _plan_flags("nonprofit"),
        45: _plan_flags("family", address=True, junior=True),
        -99: _plan_flags("unavailable", singletons=True),
    }

    assert got == expected


def _as_columns(rows) -> GroupingColumns:
    rows = tuple(rows)
    return GroupingColumns(
        source_id=[row.source_id for row in rows],
        owncd=[row.owncd for row in rows],
        owner1=[row.owner1 for row in rows],
        owner2=[row.owner2 for row in rows],
        cleaned_owner=[row.cleaned_owner for row in rows],
        combined_address=[row.combined_address for row in rows],
        is_junior=[row.is_junior for row in rows],
        is_unavailable=[row.is_unavailable for row in rows],
    )


def _run(rows, *, max_workers: int = 1, logger=None):
    """Run run_columns and index the result by source_id."""
    rows = tuple(rows)
    result = DeduplicationGroupingOrchestrator().run_columns(
        _as_columns(rows), max_workers=max_workers, logger=logger
    )
    by_id = {
        source_id: {
            "ownership_id": result.ownership_id[i],
            "ownership_seed_key": result.ownership_seed_key[i],
            "household_id": result.household_id[i],
            "household_seed_key": result.household_seed_key[i],
        }
        for i, source_id in enumerate(row.source_id for row in rows)
    }
    return result, by_id


def test_orchestrator_partitions_rows_by_ownership_class_block() -> None:
    cases = [
        GroupingInputRow(source_id="federal-1", owncd=25, cleaned_owner="FOREST SERVICE", combined_address="1 FEDERAL WAY"),
        GroupingInputRow(
            source_id="family-1", owncd=45, cleaned_owner="ROSS E GELLER", combined_address="90 BEDFORD ST", is_junior=True
        ),
        GroupingInputRow(source_id="family-2", owncd=45, cleaned_owner="RACHEL GREEN TR", combined_address="90 BEDFORD ST"),
        GroupingInputRow(source_id="corp-1", owncd=41, cleaned_owner="ALPHA TIMBER LLC", combined_address="500 MARKET ST"),
        GroupingInputRow(source_id="missing-owner-1", owncd=-99, is_unavailable=True),
    ]

    _, got = _run(cases)
    block_by_id = {source_id: seeds["ownership_seed_key"].split("|")[0] for source_id, seeds in got.items()}

    assert block_by_id == {
        "federal-1": "BLOCK:FEDERAL",
        "family-1": "BLOCK:FAMILY",
        "family-2": "BLOCK:FAMILY",
        "corp-1": "BLOCK:CORPORATE",
        "missing-owner-1": "BLOCK:UNAVAILABLE",
    }
    assert got["missing-owner-1"]["ownership_seed_key"] == "BLOCK:UNAVAILABLE|SINGLETON:missing-owner-1"


def test_orchestrator_preserves_family_junior_flags_without_rebucketing() -> None:
    cases = [
        GroupingInputRow(
            source_id="family-jr-1", owncd=45, cleaned_owner="ROSS E GELLER", combined_address="90 BEDFORD ST", is_junior=True
        ),
        GroupingInputRow(
            source_id="family-non-jr-1",
            owncd=45,
            cleaned_owner="MONICA E GELLER",
            combined_address="90 BEDFORD ST",
            is_junior=False,
        ),
    ]

    _, got = _run(cases)

    assert got["family-jr-1"]["ownership_seed_key"].endswith("|GENERATIONAL")
    assert got["family-non-jr-1"]["ownership_seed_key"].endswith("|PRIMARY")
    # Same address, so one household.
    assert got["family-jr-1"]["household_id"] == got["family-non-jr-1"]["household_id"]


def test_orchestrator_batches_family_rows_by_contact_address() -> None:
    cases = [
        GroupingInputRow(
            source_id="family-a-0", owncd=45, owner1="Rowan Alder", cleaned_owner="ROWAN ALDER", combined_address="90 BEDFORD ST"
        ),
        GroupingInputRow(
            source_id="family-a-1",
            owncd=45,
            owner1="Rowan E. Alder",
            cleaned_owner="ROWAN ALDER",
            combined_address="90 BEDFORD ST",
            is_junior=True,
        ),
        GroupingInputRow(
            source_id="family-b-0",
            owncd=45,
            owner1="Rachel Green TR",
            cleaned_owner="RACHEL GREEN TR",
            combined_address="91 BEDFORD ST",
        ),
    ]

    _, got = _run(cases)

    assert {source_id: seeds["household_seed_key"] for source_id, seeds in got.items()} == {
        "family-a-0": "BLOCK:FAMILY|HOUSE:90 BEDFORD ST",
        "family-a-1": "BLOCK:FAMILY|HOUSE:90 BEDFORD ST",
        "family-b-0": "BLOCK:FAMILY|HOUSE:91 BEDFORD ST",
    }
    assert got["family-a-0"]["household_id"] != got["family-b-0"]["household_id"]
    assert got["family-a-0"]["ownership_seed_key"].endswith("|PRIMARY")
    assert got["family-a-1"]["ownership_seed_key"].endswith("|GENERATIONAL")


def test_orchestrator_merges_family_rows_with_same_cleaned_owner_at_one_address() -> None:
    cases = [
        GroupingInputRow(
            source_id="family-a-0", owncd=45, owner1="Rowan Alder", cleaned_owner="ROWAN ALDER", combined_address="90 BEDFORD ST"
        ),
        GroupingInputRow(
            source_id="family-a-1",
            owncd=45,
            owner1="Rowan E. Alder",
            cleaned_owner="ROWAN ALDER",
            combined_address="90 BEDFORD ST",
        ),
    ]

    result, got = _run(cases)

    assert len({seeds["ownership_seed_key"] for seeds in got.values()}) == 1
    assert set(result.ownership_id) == {"OWN-0000001"}


def test_orchestrator_keeps_family_junior_rows_in_distinct_ownership_seeds_at_same_address() -> None:
    cases = [
        GroupingInputRow(
            source_id="family-senior-0",
            owncd=45,
            owner1="Riley Carter",
            cleaned_owner="RILEY CARTER",
            combined_address="900 TURK AVE",
            is_junior=False,
        ),
        GroupingInputRow(
            source_id="family-junior-0",
            owncd=45,
            owner1="Riley Carter Jr",
            cleaned_owner="RILEY CARTER",
            combined_address="900 TURK AVE",
            is_junior=True,
        ),
        GroupingInputRow(
            source_id="family-third-0",
            owncd=45,
            owner1="Riley Carter III",
            cleaned_owner="RILEY CARTER",
            combined_address="900 TURK AVE",
            is_junior=True,
        ),
    ]

    _, got = _run(cases)
    senior = got["family-senior-0"]
    junior = got["family-junior-0"]
    third = got["family-third-0"]

    assert senior["ownership_seed_key"].endswith("|PRIMARY")
    assert junior["ownership_seed_key"].endswith("|GENERATIONAL")
    assert third["ownership_seed_key"].endswith("|GENERATIONAL")
    assert senior["ownership_seed_key"] != junior["ownership_seed_key"]
    assert junior["ownership_seed_key"] == third["ownership_seed_key"]
    # One household, two ownerships (primary vs generational).
    assert senior["household_id"] is not None
    assert senior["household_id"] == junior["household_id"] == third["household_id"]
    assert senior["ownership_id"] != junior["ownership_id"]
    assert junior["ownership_id"] == third["ownership_id"]


def test_orchestrator_defaults_are_immutable() -> None:
    orchestrator = DeduplicationGroupingOrchestrator()

    with pytest.raises(FrozenInstanceError):
        orchestrator.block_plans = ()


def test_orchestrator_emits_progress_checkpoints(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from deduplication_grouping.src.scripts import orchestrator as orchestrator_module

    monkeypatch.setattr(orchestrator_module, "_PROGRESS_LOG_INTERVAL_SECONDS", 0.0)
    cases = [
        GroupingInputRow(source_id="fed-0", owncd=25, owner1="US FOREST SERVICE", cleaned_owner="US FOREST SERVICE"),
        GroupingInputRow(source_id="corp-0", owncd=41, owner1="ALPHA TIMBER LLC", cleaned_owner="ALPHA TIMBER LLC"),
    ]
    logger = MagicMock()

    _run(cases, logger=logger)

    got = [
        call.kwargs["details"]
        for call in logger.emit.call_args_list
        if call.args[0].code == "DEDUPLICATION_GROUPING_PROGRESS_CAPTURED"
    ]
    assert [details["completed_items"] for details in got] == [1, 2]
    assert {details["total_items"] for details in got} == {2}


def test_orchestrator_returns_results_in_input_order() -> None:
    def row(source_id: str,     owner: str) -> GroupingInputRow:
            return GroupingInputRow(source_id=source_id, owncd=41, owner1=owner, cleaned_owner=owner)

    rows = [row("c", "ZETA LLC"), row("a", "ALPHA LLC"), row("b", "BETA LLC")]

    result, _ = _run(rows)
    reversed_result, _ = _run(reversed(rows))

    # Results are positional: entry i describes input row i, whatever the order.
    assert len(set(result.ownership_id)) == 3
    assert result.ownership_seed_key == reversed_result.ownership_seed_key[::-1]
    assert result.ownership_id == reversed_result.ownership_id[::-1]
    # Ids are numbered by sorted seed key, not by row position.
    assert result.ownership_id == [
        f"OWN-{sorted(result.ownership_seed_key).index(key) + 1:07d}" for key in result.ownership_seed_key
    ]


def test_orchestrator_assigns_same_ownership_id_to_duplicate_names_within_a_class() -> None:
    cases = [
        GroupingInputRow(source_id="fed-0", owncd=25, owner1="US FOREST SERVICE", cleaned_owner="US FOREST SERVICE"),
        GroupingInputRow(source_id="fed-1", owncd=25, owner1="USFS", cleaned_owner="USFS"),
        GroupingInputRow(source_id="corp-0", owncd=41, owner1="ALPHA TIMBER LLC", cleaned_owner="ALPHA TIMBER LLC"),
    ]

    result, got = _run(cases)

    assert result.used_parallelism is False
    assert result.worker_count == 1
    assert got["fed-0"]["ownership_id"] == got["fed-1"]["ownership_id"]
    assert got["fed-0"]["ownership_seed_key"] == got["fed-1"]["ownership_seed_key"]
    assert got["corp-0"]["ownership_id"] != got["fed-0"]["ownership_id"]


def test_orchestrator_isolates_identical_names_across_class_blocks() -> None:
    cases = [
        GroupingInputRow(source_id="corp-0", owncd=41, owner1="ALPHA TIMBER LLC", cleaned_owner="ALPHA TIMBER LLC"),
        GroupingInputRow(source_id="nonprofit-0", owncd=43, owner1="ALPHA TIMBER LLC", cleaned_owner="ALPHA TIMBER LLC"),
    ]

    _, got = _run(cases)

    assert got["corp-0"]["ownership_seed_key"].startswith("BLOCK:CORPORATE|")
    assert got["nonprofit-0"]["ownership_seed_key"].startswith("BLOCK:NONPROFIT|")
    assert got["corp-0"]["ownership_id"] != got["nonprofit-0"]["ownership_id"]


def test_orchestrator_emits_structured_logs(tmp_path) -> None:
    cases = [
        GroupingInputRow(source_id="row-0", owncd=45, owner1="Rowan Alder", cleaned_owner="ROWAN ALDER"),
        GroupingInputRow(source_id="row-1", owncd=45, owner1="Rowan E. Alder", cleaned_owner="ROWAN ALDER"),
    ]
    logger = default_deduplication_grouping_logger(base_dir=tmp_path, debug_enabled=True, console_output=False)

    result, _ = _run(cases, max_workers=2, logger=logger)
    payload = json.loads(logger.settings.json_path.read_text(encoding="utf-8"))

    assert result.worker_count == 1
    assert payload["summary"]["metric_count_by_stage"]["deduplication_grouping"] >= 6
    codes = {event["issue_code"] for event in payload["events"]["DEBUG"]}
    assert {
        "DEDUPLICATION_GROUPING_STARTED",
        "DEDUPLICATION_GROUPING_COMPLETED",
        "DEDUPLICATION_GROUPING_TIMING_CAPTURED",
    } <= codes
    assert not payload["events"].get("WARN")


def _mixed_rows() -> tuple[GroupingInputRow, ...]:
    def row(source_id, owncd, owner1, address="", cleaned=None, junior=False, unavailable=False):
        return GroupingInputRow(
            source_id=source_id,
            owncd=owncd,
            owner1=owner1,
            owner2=None,
            cleaned_owner=owner1.upper() if cleaned is None else cleaned,
            combined_address=address,
            is_junior=junior,
            is_unavailable=unavailable,
        )

    return (
        row("s1", 45, "Rowan Alder", "1 Oak  St"),
        row("s2", 45, "Rowan E. Alder", "1 Oak St"),
        row("s3", 45, "Rowan Alder Jr", "1 Oak St", junior=True),
        row("s4", 45, "Mina Vale", ""),
        row("s5", 45, "Mina Vale", ""),
        row("s6", 45, "Ivo Marsh", "9 Elm Rd", cleaned=""),
        row("s7", 41, "Alder Timber LLC"),
        row("s8", 41, "Alder Timber L.L.C."),
        row("s9", 41, "Vale Holdings Inc"),
        row("s10", 25, "United States of America"),
        row("s11", 31, "State of Oregon"),
        row("s12", 32, "Lane County"),
        row("s13", 43, "Oak Land Trust"),
        row("s14", 42, "Marsh Conservancy"),
        row("s15", -99, "Unknown"),
        row("s16", 45, "Anyone", "5 Pine Ave", unavailable=True),
    )


def _assert_mixed_grouping(got: dict) -> None:
    def groups(field: str) -> set[frozenset[str]]:
        by_value: dict = {}
        for source_id, seeds in got.items():
            by_value.setdefault(seeds[field], set()).add(source_id)
        return {frozenset(ids) for ids in by_value.values()}

    # Only the two Mina Vale rows and the two Alder Timber spellings share an ownership.
    assert groups("ownership_id") == {
        frozenset({"s4", "s5"}),
        frozenset({"s7", "s8"}),
        *(frozenset({f"s{n}"}) for n in (1, 2, 3, 6, 9, 10, 11, 12, 13, 14, 15, 16)),
    }
    # Households exist for family rows only; s1-s3 share one, s4/s5 share a no-address singleton household.
    assert groups("household_id") == {
        frozenset({"s1", "s2", "s3"}),
        frozenset({"s4", "s5"}),
        frozenset({"s6"}),
        frozenset({"s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15", "s16"}),
    }
    assert got["s4"]["household_seed_key"] == "BLOCK:FAMILY|HOUSE:SINGLETON:s4|s5"
    assert got["s3"]["ownership_seed_key"].endswith("|GENERATIONAL")
    assert got["s15"]["ownership_seed_key"] == "BLOCK:UNAVAILABLE|SINGLETON:s15"
    # is_unavailable wins over the owncd label.
    assert got["s16"]["ownership_seed_key"] == "BLOCK:UNAVAILABLE|SINGLETON:s16"
    assert got["s15"]["household_id"] is None and got["s16"]["household_id"] is None
    assert got["s7"]["household_id"] is None


@pytest.mark.parametrize("max_workers", [1, 2])
def test_run_columns_groups_every_class(max_workers: int) -> None:
    result, got = _run(_mixed_rows(), max_workers=max_workers)

    _assert_mixed_grouping(got)
    assert result.used_parallelism is (max_workers > 1)


def test_run_columns_process_pool_matches_single_process() -> None:
    serial, _ = _run(_mixed_rows(), max_workers=1)
    pooled, _ = _run(_mixed_rows(), max_workers=2)

    assert pooled.worker_count == 2
    assert (pooled.ownership_id, pooled.ownership_seed_key, pooled.household_id, pooled.household_seed_key) == (
        serial.ownership_id,
        serial.ownership_seed_key,
        serial.household_id,
        serial.household_seed_key,
    )


def test_run_columns_groups_correctly_across_many_family_task_chunks(monkeypatch) -> None:
    monkeypatch.setattr("deduplication_grouping.src.scripts.orchestrator._FAMILY_TASK_ROWS", 2)

    _, got = _run(_mixed_rows(), max_workers=2)

    _assert_mixed_grouping(got)


def test_run_columns_gives_unavailable_rows_singleton_keys_without_matching() -> None:
    result, _ = _run(_mixed_rows())

    assert result.ownership_seed_key[14] == "BLOCK:UNAVAILABLE|SINGLETON:s15"
    assert result.household_seed_key[14] is None


def test_run_columns_rejects_duplicate_source_ids_before_logging() -> None:
    from unittest.mock import MagicMock

    rows = _mixed_rows() + (GroupingInputRow(source_id="s7", owncd=41, owner1="Other Corp"),)
    logger = MagicMock()

    with pytest.raises(ValueError, match=r"unique source_id.*'s7'"):
        DeduplicationGroupingOrchestrator().run_columns(_as_columns(rows), max_workers=1, logger=logger)

    logger.emit.assert_not_called()
    logger.metric.assert_not_called()


def test_run_columns_rejects_unknown_owncd_listing_offenders_before_logging() -> None:
    from unittest.mock import MagicMock

    rows = (
        GroupingInputRow(source_id="ok", owncd=41, owner1="Alpha LLC"),
        GroupingInputRow(source_id="x", owncd=77, owner1="Anyone"),
        GroupingInputRow(source_id="y", owncd=12, owner1="Anyone"),
    )
    logger = MagicMock()

    with pytest.raises(ValueError, match=r"\[12, 77\]"):
        DeduplicationGroupingOrchestrator().run_columns(_as_columns(rows), max_workers=1, logger=logger)

    logger.emit.assert_not_called()
    logger.metric.assert_not_called()


def test_run_columns_rejects_missing_owncd_unless_row_is_unavailable() -> None:
    orchestrator = DeduplicationGroupingOrchestrator()
    missing = (GroupingInputRow(source_id="x", owncd=None, owner1="Anyone"),)
    unavailable = (GroupingInputRow(source_id="x", owncd=None, owner1="Anyone", is_unavailable=True),)

    with pytest.raises(ValueError, match="None"):
        orchestrator.run_columns(_as_columns(missing), max_workers=1)

    result = orchestrator.run_columns(_as_columns(unavailable), max_workers=1)
    assert result.ownership_seed_key == ["BLOCK:UNAVAILABLE|SINGLETON:x"]
