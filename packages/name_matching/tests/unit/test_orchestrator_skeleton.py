import json
from dataclasses import FrozenInstanceError

import pytest

from name_matching import (
    NameMatchColumns,
    NameMatchInputRow,
    NameMatchingOrchestrator,
    default_name_matching_logger,
    default_block_plans,
)


def test_default_block_plans_cover_current_ownership_classes() -> None:
    cases = list(default_block_plans())
    got = {
        plan.owncd: {
            "block_name": plan.block_name,
            "assign_singletons_directly": plan.assign_singletons_directly,
            "disambiguate_by_address": plan.disambiguate_by_address,
            "preserve_junior_flag": plan.preserve_junior_flag,
        }
        for plan in cases
    }
    expected = {
        25: {
            "block_name": "federal",
            "assign_singletons_directly": False,
            "disambiguate_by_address": False,
            "preserve_junior_flag": False,
        },
        31: {
            "block_name": "state",
            "assign_singletons_directly": False,
            "disambiguate_by_address": False,
            "preserve_junior_flag": False,
        },
        32: {
            "block_name": "local",
            "assign_singletons_directly": False,
            "disambiguate_by_address": False,
            "preserve_junior_flag": False,
        },
        41: {
            "block_name": "corporate",
            "assign_singletons_directly": False,
            "disambiguate_by_address": False,
            "preserve_junior_flag": False,
        },
        42: {
            "block_name": "conservation",
            "assign_singletons_directly": False,
            "disambiguate_by_address": False,
            "preserve_junior_flag": False,
        },
        43: {
            "block_name": "nonprofit",
            "assign_singletons_directly": False,
            "disambiguate_by_address": False,
            "preserve_junior_flag": False,
        },
        45: {
            "block_name": "family",
            "assign_singletons_directly": False,
            "disambiguate_by_address": True,
            "preserve_junior_flag": True,
        },
        -99: {
            "block_name": "unavailable",
            "assign_singletons_directly": True,
            "disambiguate_by_address": False,
            "preserve_junior_flag": False,
        },
    }

    assert got == expected


def test_name_matching_orchestrator_partitions_fixture_rows_by_ownership_class() -> None:
    cases = [
        NameMatchInputRow(
            source_id="federal-1",
            owncd=25,
            cleaned_owner="FOREST SERVICE",
            combined_address="1 FEDERAL WAY",
        ),
        NameMatchInputRow(
            source_id="family-1",
            owncd=45,
            cleaned_owner="ROSS E GELLER",
            combined_address="90 BEDFORD ST",
            is_junior=True,
        ),
        NameMatchInputRow(
            source_id="family-2",
            owncd=45,
            cleaned_owner="RACHEL GREEN TR",
            combined_address="90 BEDFORD ST",
        ),
        NameMatchInputRow(
            source_id="corp-1",
            owncd=41,
            cleaned_owner="ALPHA TIMBER LLC",
            combined_address="500 MARKET ST",
        ),
        NameMatchInputRow(
            source_id="missing-owner-1",
            owncd=-99,
            is_unavailable=True,
        ),
    ]
    expected = {
        "federal": ["federal-1"],
        "family": ["family-1", "family-2"],
        "corporate": ["corp-1"],
        "unavailable": ["missing-owner-1"],
    }

    orchestrator = NameMatchingOrchestrator()
    plan = orchestrator.build_plan(cases)
    got = {
        block.plan.block_name: [row.source_id for row in block.rows]
        for block in plan.blocks
    }

    assert got == expected


def test_name_matching_orchestrator_preserves_family_junior_flags_without_rebucketing() -> None:
    cases = [
        NameMatchInputRow(
            source_id="family-jr-1",
            owncd=45,
            cleaned_owner="ROSS E GELLER",
            combined_address="90 BEDFORD ST",
            is_junior=True,
        ),
        NameMatchInputRow(
            source_id="family-non-jr-1",
            owncd=45,
            cleaned_owner="MONICA E GELLER",
            combined_address="90 BEDFORD ST",
            is_junior=False,
        ),
    ]
    expected = {
        "family-jr-1": True,
        "family-non-jr-1": False,
    }

    orchestrator = NameMatchingOrchestrator()
    plan = orchestrator.build_plan(cases)
    family_block = None
    for block in plan.blocks:
        if block.plan.block_name == "family":
            family_block = block
            break
    assert family_block is not None
    got = {row.source_id: row.is_junior for row in family_block.rows}

    assert got == expected


def test_name_matching_orchestrator_batches_family_rows_by_contact_address() -> None:
    cases = [
        NameMatchInputRow(
            source_id="family-a-0",
            owncd=45,
            owner1="Rowan Alder",
            cleaned_owner="ROWAN ALDER",
            combined_address="90 BEDFORD ST",
        ),
        NameMatchInputRow(
            source_id="family-a-1",
            owncd=45,
            owner1="Rowan E. Alder",
            cleaned_owner="ROWAN ALDER",
            combined_address="90 BEDFORD ST",
            is_junior=True,
        ),
        NameMatchInputRow(
            source_id="family-b-0",
            owncd=45,
            owner1="Rachel Green TR",
            cleaned_owner="RACHEL GREEN TR",
            combined_address="91 BEDFORD ST",
        ),
    ]
    orchestrator = NameMatchingOrchestrator()

    plan = orchestrator.build_plan(cases)
    got = {
        batch.contact_address: {
            "source_ids": list(batch.source_ids),
            "household_seed_key": batch.household_seed_key,
        }
        for batch in plan.family_address_batches
    }
    expected = {
        "90 BEDFORD ST": {
            "source_ids": ["family-a-0", "family-a-1"],
            "household_seed_key": "HOUSE:90 BEDFORD ST",
        },
        "91 BEDFORD ST": {
            "source_ids": ["family-b-0"],
            "household_seed_key": "HOUSE:91 BEDFORD ST",
        },
    }

    assert got == expected
    seed_by_source_id = {
        assignment.source_id: assignment.ownership_seed_key
        for assignment in orchestrator.run(cases, max_workers=1).assignments
    }
    assert seed_by_source_id["family-a-0"].endswith("|PRIMARY")
    assert seed_by_source_id["family-a-1"].endswith("|GENERATIONAL")


def test_name_matching_orchestrator_skips_family_metaphone_when_address_batch_resolves_during_dedupe() -> None:
    cases = [
        NameMatchInputRow(
            source_id="family-a-0",
            owncd=45,
            owner1="Rowan Alder",
            cleaned_owner="ROWAN ALDER",
            combined_address="90 BEDFORD ST",
        ),
        NameMatchInputRow(
            source_id="family-a-1",
            owncd=45,
            owner1="Rowan E. Alder",
            cleaned_owner="ROWAN ALDER",
            combined_address="90 BEDFORD ST",
        ),
    ]
    orchestrator = NameMatchingOrchestrator()

    result = orchestrator.run(cases, max_workers=1)

    assert len({assignment.ownership_seed_key for assignment in result.assignments}) == 1
    assert {assignment.ownership_id for assignment in result.assignments} == {"OWN-0000001"}


def test_name_matching_orchestrator_keeps_family_junior_rows_in_distinct_ownership_seeds_at_same_address() -> None:
    cases = [
        NameMatchInputRow(
            source_id="family-senior-0",
            owncd=45,
            owner1="Riley Carter",
            cleaned_owner="RILEY CARTER",
            combined_address="900 TURK AVE",
            is_junior=False,
        ),
        NameMatchInputRow(
            source_id="family-junior-0",
            owncd=45,
            owner1="Riley Carter Jr",
            cleaned_owner="RILEY CARTER",
            combined_address="900 TURK AVE",
            is_junior=True,
        ),
        NameMatchInputRow(
            source_id="family-third-0",
            owncd=45,
            owner1="Riley Carter III",
            cleaned_owner="RILEY CARTER",
            combined_address="900 TURK AVE",
            is_junior=True,
        ),
    ]
    orchestrator = NameMatchingOrchestrator()

    seeds = {
        assignment.source_id: assignment.ownership_seed_key
        for assignment in orchestrator.run(cases, max_workers=1).assignments
    }
    senior_seed = seeds["family-senior-0"]
    junior_seed = seeds["family-junior-0"]
    third_seed = seeds["family-third-0"]

    assert senior_seed.endswith("|PRIMARY")
    assert junior_seed.endswith("|GENERATIONAL")
    assert third_seed.endswith("|GENERATIONAL")
    assert senior_seed != junior_seed
    assert junior_seed == third_seed
def test_name_matching_orchestrator_defaults_are_immutable() -> None:
    orchestrator = NameMatchingOrchestrator()

    with pytest.raises(FrozenInstanceError):
        orchestrator.block_plans = ()


def test_name_matching_orchestrator_falls_back_to_unlabeled_plan_when_any_class_labels_are_missing() -> None:
    cases = [
        NameMatchInputRow(
            source_id="row-0",
            owncd=41,
            owner1="ALPHA TIMBER LLC",
            cleaned_owner="ALPHA TIMBER LLC",
        ),
        NameMatchInputRow(
            source_id="row-1",
            owncd=None,
            owner1="ALPHA TIMBER LLC",
            cleaned_owner="ALPHA TIMBER LLC",
        ),
    ]

    orchestrator = NameMatchingOrchestrator()
    plan = orchestrator.build_plan(cases)

    assert plan.has_class_labels is False
    assert plan.blocks == ()
    assert plan.family_address_batches == ()
    assert [row.source_id for row in plan.unlabeled_rows] == ["row-0", "row-1"]


def test_name_matching_orchestrator_run_emits_progress_checkpoints(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from name_matching import orchestrator as orchestrator_module

    monkeypatch.setattr(orchestrator_module, "_PROGRESS_LOG_INTERVAL_SECONDS", 0.0)
    cases = [
        NameMatchInputRow(source_id="fed-0", owncd=25, owner1="US FOREST SERVICE", cleaned_owner="US FOREST SERVICE"),
        NameMatchInputRow(source_id="corp-0", owncd=41, owner1="ALPHA TIMBER LLC", cleaned_owner="ALPHA TIMBER LLC"),
    ]
    logger = MagicMock()

    NameMatchingOrchestrator().run(cases, max_workers=1, logger=logger)

    got = [
        call.kwargs["details"]
        for call in logger.emit.call_args_list
        if call.args[0].code == "NAME_MATCHING_PROGRESS_CAPTURED"
    ]
    assert [details["completed_items"] for details in got] == [1, 2]
    assert {details["total_items"] for details in got} == {2}


def test_name_matching_orchestrator_run_returns_assignments_in_input_order_including_duplicate_ids() -> None:
    def row(source_id: str, owner: str) -> NameMatchInputRow:
        return NameMatchInputRow(source_id=source_id, owncd=41, owner1=owner, cleaned_owner=owner)

    orchestrator = NameMatchingOrchestrator()
    unique = orchestrator.run([row("c", "ZETA LLC"), row("a", "ALPHA LLC"), row("b", "BETA LLC")], max_workers=1)
    duplicated = orchestrator.run([row("a", "ALPHA LLC"), row("b", "BETA LLC"), row("a", "ALPHA LLC")], max_workers=1)

    assert [assignment.source_id for assignment in unique.assignments] == ["c", "a", "b"]
    assert len(duplicated.assignments) == 3
    assert sorted(assignment.source_id for assignment in duplicated.assignments) == ["a", "a", "b"]


def test_name_matching_orchestrator_run_assigns_same_ownership_id_to_labeled_duplicates() -> None:
    cases = [
        NameMatchInputRow(
            source_id="fed-0",
            owncd=25,
            owner1="US FOREST SERVICE",
            cleaned_owner="US FOREST SERVICE",
        ),
        NameMatchInputRow(
            source_id="fed-1",
            owncd=25,
            owner1="USFS",
            cleaned_owner="USFS",
        ),
        NameMatchInputRow(
            source_id="corp-0",
            owncd=41,
            owner1="ALPHA TIMBER LLC",
            cleaned_owner="ALPHA TIMBER LLC",
        ),
    ]

    orchestrator = NameMatchingOrchestrator()
    result = orchestrator.run(cases, max_workers=1)
    assignments = {assignment.source_id: assignment for assignment in result.assignments}

    assert result.used_parallelism is False
    assert result.worker_count == 1
    assert assignments["fed-0"].ownership_id == assignments["fed-1"].ownership_id
    assert assignments["fed-0"].ownership_seed_key == assignments["fed-1"].ownership_seed_key
    assert assignments["corp-0"].ownership_id != assignments["fed-0"].ownership_id


def test_name_matching_orchestrator_run_preserves_family_household_and_generational_split() -> None:
    cases = [
        NameMatchInputRow(
            source_id="family-primary-0",
            owncd=45,
            owner1="Riley Carter",
            cleaned_owner="RILEY CARTER",
            combined_address="900 TURK AVE",
        ),
        NameMatchInputRow(
            source_id="family-junior-0",
            owncd=45,
            owner1="Riley Carter Jr",
            cleaned_owner="RILEY CARTER",
            combined_address="900 TURK AVE",
            is_junior=True,
        ),
        NameMatchInputRow(
            source_id="family-third-0",
            owncd=45,
            owner1="Riley Carter III",
            cleaned_owner="RILEY CARTER",
            combined_address="900 TURK AVE",
            is_junior=True,
        ),
    ]

    orchestrator = NameMatchingOrchestrator()
    result = orchestrator.run(cases, max_workers=1)
    assignments = {assignment.source_id: assignment for assignment in result.assignments}

    assert assignments["family-primary-0"].household_id is not None
    assert assignments["family-primary-0"].household_id == assignments["family-junior-0"].household_id
    assert assignments["family-junior-0"].household_id == assignments["family-third-0"].household_id
    assert assignments["family-primary-0"].ownership_id != assignments["family-junior-0"].ownership_id
    assert assignments["family-junior-0"].ownership_id == assignments["family-third-0"].ownership_id


def test_name_matching_orchestrator_run_disables_parallelism_for_unlabeled_rows() -> None:
    cases = [
        NameMatchInputRow(
            source_id="row-0",
            owncd=None,
            owner1="Rowan Alder",
            cleaned_owner="ROWAN ALDER",
        ),
        NameMatchInputRow(
            source_id="row-1",
            owncd=None,
            owner1="Rowan E. Alder",
            cleaned_owner="ROWAN ALDER",
        ),
        NameMatchInputRow(
            source_id="row-2",
            owncd=None,
            is_unavailable=True,
        ),
    ]

    orchestrator = NameMatchingOrchestrator()
    result = orchestrator.run(cases, max_workers=4)
    assignments = {assignment.source_id: assignment for assignment in result.assignments}

    assert result.plan.has_class_labels is False
    assert result.used_parallelism is False
    assert result.worker_count == 1
    assert assignments["row-0"].ownership_id == assignments["row-1"].ownership_id
    assert assignments["row-0"].block_name == "unlabeled"
    assert assignments["row-2"].ownership_id != assignments["row-0"].ownership_id


def test_name_matching_orchestrator_emits_structured_logs(tmp_path) -> None:
    cases = [
        NameMatchInputRow(
            source_id="row-0",
            owncd=None,
            owner1="Rowan Alder",
            cleaned_owner="ROWAN ALDER",
        ),
        NameMatchInputRow(
            source_id="row-1",
            owncd=None,
            owner1="Rowan E. Alder",
            cleaned_owner="ROWAN ALDER",
        ),
    ]
    orchestrator = NameMatchingOrchestrator()
    logger = default_name_matching_logger(base_dir=tmp_path, debug_enabled=True, console_output=False)

    result = orchestrator.run(cases, max_workers=2, logger=logger)
    payload = json.loads(logger.settings.json_path.read_text(encoding="utf-8"))

    assert result.worker_count == 1
    assert payload["summary"]["metric_count_by_stage"]["name_matching"] >= 7
    assert any(event["issue_code"] == "NAME_MATCHING_TIMING_CAPTURED" for event in payload["events"]["DEBUG"])
    assert any(event["source_package"] == "name_matching" for event in payload["events"]["WARN"])


def _mixed_rows() -> tuple[NameMatchInputRow, ...]:
    def row(source_id, owncd, owner1, address="", cleaned=None, junior=False, unavailable=False):
        return NameMatchInputRow(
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


def _as_columns(rows: tuple[NameMatchInputRow, ...]) -> NameMatchColumns:
    return NameMatchColumns(
        source_id=[row.source_id for row in rows],
        owncd=[row.owncd for row in rows],
        owner1=[row.owner1 for row in rows],
        owner2=[row.owner2 for row in rows],
        cleaned_owner=[row.cleaned_owner for row in rows],
        combined_address=[row.combined_address for row in rows],
        is_junior=[row.is_junior for row in rows],
        is_unavailable=[row.is_unavailable for row in rows],
    )


def _assignment_columns(rows: tuple[NameMatchInputRow, ...], *, max_workers: int):
    orchestrator = NameMatchingOrchestrator()
    by_rows = orchestrator.run(rows, max_workers=max_workers)
    by_columns = orchestrator.run_columns(_as_columns(rows), max_workers=max_workers)
    # The pipeline has always read run() output by source id (with_name_match_assignments).
    by_id = {a.source_id: a for a in by_rows.assignments}
    ordered = [by_id[row.source_id] for row in rows]
    expected = (
        [a.ownership_id for a in ordered],
        [a.ownership_seed_key for a in ordered],
        [a.household_id for a in ordered],
        [a.household_seed_key for a in ordered],
    )
    got = (
        by_columns.ownership_id,
        by_columns.ownership_seed_key,
        by_columns.household_id,
        by_columns.household_seed_key,
    )
    return expected, got


@pytest.mark.parametrize("max_workers", [1, 2])
def test_run_columns_matches_run_for_every_class(max_workers: int) -> None:
    expected, got = _assignment_columns(_mixed_rows(), max_workers=max_workers)

    assert got == expected


def test_run_columns_matches_run_across_many_family_task_chunks(monkeypatch) -> None:
    monkeypatch.setattr("name_matching.orchestrator._FAMILY_TASK_ROWS", 2)

    expected, got = _assignment_columns(_mixed_rows(), max_workers=2)

    assert got == expected


def test_run_columns_matches_run_with_duplicate_source_ids() -> None:
    rows = _mixed_rows() + (NameMatchInputRow(source_id="s7", owncd=41, owner1="Other Corp"),)

    expected, got = _assignment_columns(rows, max_workers=1)

    assert got == expected


def test_run_columns_matches_run_for_unlabeled_rows() -> None:
    rows = (
        NameMatchInputRow(source_id="u1", owncd=None, owner1="Rowan Alder", cleaned_owner="ROWAN ALDER"),
        NameMatchInputRow(source_id="u2", owncd=None, owner1="Rowan E. Alder", cleaned_owner="ROWAN ALDER"),
    )

    expected, got = _assignment_columns(rows, max_workers=1)

    assert got == expected


def test_run_columns_gives_unavailable_rows_singleton_keys_without_matching() -> None:
    columns = _as_columns(_mixed_rows())

    result = NameMatchingOrchestrator().run_columns(columns, max_workers=1)

    assert result.ownership_seed_key[14] == "BLOCK:UNAVAILABLE|SINGLETON:s15"
    assert result.household_seed_key[14] is None


def test_run_columns_rejects_unsupported_class() -> None:
    columns = _as_columns((NameMatchInputRow(source_id="x", owncd=77, owner1="Anyone"),))

    with pytest.raises(KeyError, match="Unsupported ownership class"):
        NameMatchingOrchestrator().run_columns(columns, max_workers=1)
