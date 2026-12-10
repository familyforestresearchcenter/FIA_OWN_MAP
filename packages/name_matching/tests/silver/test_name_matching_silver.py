from __future__ import annotations

import csv
from pathlib import Path

import pytest

from name_matching import NameMatchInputRow


DATASET_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "name_matching_silver_dataset.csv"


def _build_rows(cases: list[dict[str, object]]) -> list[NameMatchInputRow]:
    return [
        NameMatchInputRow(
            source_id=str(case["source_id"]),
            owncd=int(case.get("owncd", 45)),
            owner1=case.get("owner1"),
            owner2=case.get("owner2"),
            cleaned_owner=str(case.get("cleaned_owner", "")),
            combined_address=str(case.get("combined_address", "")),
            is_junior=bool(case.get("is_junior", False)),
            is_unavailable=bool(case.get("is_unavailable", False)),
        )
        for case in cases
    ]


def _expected_uuid_map(expected: list[tuple[str, str]]) -> dict[str, str]:
    return {source_id: uuid_group for source_id, uuid_group in expected}


def _load_silver_dataset_rows() -> list[dict[str, str]]:
    with DATASET_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_name_matching_silver_dataset_covers_all_classes_and_core_scenarios() -> None:
    rows = _load_silver_dataset_rows()
    got_classes = {int(row["owncd"]) for row in rows}
    got_scenarios = {row["scenario_tag"] for row in rows}
    expected_classes = {25, 31, 32, 41, 42, 43, 45, -99}
    expected_scenarios = {
        "raw_duplicate",
        "cleaned_duplicate",
        "known_entity_alias",
        "known_entity_metaphone_bridge",
        "metaphone_match",
        "preserved_junior_flag",
        "estate_family",
        "unavailable_singleton",
        "unique_name",
    }

    assert len(rows) >= 200
    assert got_classes == expected_classes
    assert expected_scenarios.issubset(got_scenarios)


@pytest.mark.skip(reason="Silver test placeholder: name-matching UUID assignment is not implemented yet.")
def test_name_matching_silver_assigns_three_unique_names_three_unique_uuids() -> None:
    cases = _build_rows(
        [
            {"source_id": "row-0", "owncd": 41, "owner1": "ALPHA TIMBER LLC", "cleaned_owner": "ALPHA TIMBER LLC"},
            {"source_id": "row-1", "owncd": 42, "owner1": "NATIONAL AUDUBON SOCIETY", "cleaned_owner": "NATIONAL AUDUBON SOCIETY"},
            {"source_id": "row-2", "owncd": 45, "owner1": "ROWAN E ALDER", "cleaned_owner": "ROWAN E ALDER"},
        ]
    )
    expected = _expected_uuid_map(
        [
            ("row-0", "uuid-0"),
            ("row-1", "uuid-1"),
            ("row-2", "uuid-2"),
        ]
    )

    # got = run_silver_name_matching(cases)
    # assert got == expected
    assert expected["row-0"] != expected["row-1"] != expected["row-2"]


@pytest.mark.skip(reason="Silver test placeholder: name-matching UUID assignment is not implemented yet.")
def test_name_matching_silver_assigns_same_uuid_for_raw_duplicate_names() -> None:
    cases = _build_rows(
        [
            {"source_id": "row-0", "owncd": 25, "owner1": "u.s. forest service", "cleaned_owner": "US FOREST SERVICE"},
            {"source_id": "row-1", "owncd": 25, "owner1": "u.s. forest service", "cleaned_owner": "US FOREST SERVICE"},
        ]
    )
    expected = _expected_uuid_map(
        [
            ("row-0", "uuid-0"),
            ("row-1", "uuid-0"),
        ]
    )

    # got = run_silver_name_matching(cases)
    # assert got == expected
    assert expected["row-0"] == expected["row-1"]


@pytest.mark.skip(reason="Silver test placeholder: name-matching UUID assignment is not implemented yet.")
def test_name_matching_silver_assigns_same_uuid_for_cleaned_duplicate_names() -> None:
    cases = _build_rows(
        [
            {"source_id": "row-0", "owncd": 45, "owner1": "Avery Rowan", "cleaned_owner": "AVERY ROWAN"},
            {"source_id": "row-1", "owncd": 45, "owner1": "Avery R. Rowan", "cleaned_owner": "AVERY ROWAN"},
        ]
    )
    expected = _expected_uuid_map(
        [
            ("row-0", "uuid-0"),
            ("row-1", "uuid-0"),
        ]
    )

    # got = run_silver_name_matching(cases)
    # assert got == expected
    assert expected["row-0"] == expected["row-1"]


@pytest.mark.skip(reason="Silver test placeholder: name-matching UUID assignment is not implemented yet.")
def test_name_matching_silver_assigns_same_uuid_for_known_entity_variations() -> None:
    cases = _build_rows(
        [
            {"source_id": "row-0", "owncd": 25, "owner1": "u.s. forest service", "cleaned_owner": "US FOREST SERVICE"},
            {"source_id": "row-1", "owncd": 25, "owner1": "us forest service", "cleaned_owner": "US FOREST SERVICE"},
            {"source_id": "row-2", "owncd": 25, "owner1": "USFS", "cleaned_owner": "USFS"},
        ]
    )
    expected = _expected_uuid_map(
        [
            ("row-0", "entity-us-forest-service"),
            ("row-1", "entity-us-forest-service"),
            ("row-2", "entity-us-forest-service"),
        ]
    )

    # got = run_silver_name_matching(cases)
    # assert got == expected
    assert len(set(expected.values())) == 1


@pytest.mark.skip(reason="Silver test placeholder: name-matching UUID assignment is not implemented yet.")
def test_name_matching_silver_assigns_same_uuid_for_matching_primary_metaphones() -> None:
    cases = _build_rows(
        [
            {"source_id": "row-0", "owncd": 45, "owner1": "Casey Vale", "cleaned_owner": "CASEY VALE"},
            {"source_id": "row-1", "owncd": 45, "owner1": "Casey Vail", "cleaned_owner": "CASEY VAIL"},
        ]
    )
    expected = _expected_uuid_map(
        [
            ("row-0", "uuid-0"),
            ("row-1", "uuid-0"),
        ]
    )

    # got = run_silver_name_matching(cases)
    # assert got == expected
    assert expected["row-0"] == expected["row-1"]


@pytest.mark.skip(reason="Silver test placeholder: name-matching UUID assignment is not implemented yet.")
def test_name_matching_silver_assigns_known_entity_uuid_when_new_name_matches_entity_metaphone() -> None:
    cases = _build_rows(
        [
            {"source_id": "row-0", "owncd": 25, "owner1": "US FOREST SERVICE", "cleaned_owner": "US FOREST SERVICE"},
            {"source_id": "row-1", "owncd": 25, "owner1": "USFS", "cleaned_owner": "USFS"},
            {"source_id": "row-2", "owncd": 25, "owner1": "US FOREST SERVCE", "cleaned_owner": "US FOREST SERVCE"},
        ]
    )
    expected = _expected_uuid_map(
        [
            ("row-0", "entity-us-forest-service"),
            ("row-1", "entity-us-forest-service"),
            ("row-2", "entity-us-forest-service"),
        ]
    )

    # got = run_silver_name_matching(cases)
    # assert got == expected
    assert len(set(expected.values())) == 1


@pytest.mark.skip(reason="Silver test placeholder: name-matching UUID assignment is not implemented yet.")
def test_name_matching_silver_keeps_generational_family_rows_distinct_from_primary_family_rows() -> None:
    cases = _build_rows(
        [
            {"source_id": "row-0", "owncd": 45, "owner1": "Riley Carter", "cleaned_owner": "RILEY CARTER", "combined_address": "900 TURK AVE"},
            {"source_id": "row-1", "owncd": 45, "owner1": "Riley Carter Jr", "cleaned_owner": "RILEY CARTER", "combined_address": "900 TURK AVE", "is_junior": True},
            {"source_id": "row-2", "owncd": 45, "owner1": "Riley Carter III", "cleaned_owner": "RILEY CARTER", "combined_address": "900 TURK AVE", "is_junior": True},
        ]
    )
    expected = _expected_uuid_map(
        [
            ("row-0", "uuid-primary"),
            ("row-1", "uuid-generational"),
            ("row-2", "uuid-generational"),
        ]
    )

    # got = run_silver_name_matching(cases)
    # assert got == expected
    assert expected["row-0"] != expected["row-1"]
    assert expected["row-1"] == expected["row-2"]


FUTURE_SILVER_SCENARIOS = (
    "family names with different addresses should split after address disambiguation",
    "junior or generational family names should stay distinct from primary family rows even at the same address",
    "unavailable names should each receive singleton UUIDs and skip matching",
    "known entity acronym collisions should not merge across ownership classes",
    "corp/corps known-entity variants should merge through canonical entity grouping",
    "large noisy metaphone buckets should emit audit records for problematic tokens",
)
