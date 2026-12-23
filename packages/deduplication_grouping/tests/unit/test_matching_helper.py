from deduplication_grouping import DeduplicationGroupingHelper


def test_matching_helper_builds_metaphone_code_sets() -> None:
    helper = DeduplicationGroupingHelper()
    cases = [
        {"row_id": "forest-service", "cleaned_owner": "US FOREST SERVICE"},
        {"row_id": "family-name", "cleaned_owner": "ROWAN E ALDER"},
    ]
    expected = {
        "forest-service": {
            "cleaned_owner": "US FOREST SERVICE",
            "has_primary_codes": True,
        },
        "family-name": {
            "cleaned_owner": "ROWAN E ALDER",
            "has_primary_codes": True,
        },
    }

    got = {}
    for case in cases:
        code_set = helper.build_metaphone_code_set(case["cleaned_owner"])
        got[case["row_id"]] = {
            "cleaned_owner": code_set.cleaned_owner,
            "has_primary_codes": bool(code_set.primary_codes),
        }

    assert got == expected
def test_matching_helper_builds_name_reduction_plan_for_review_scenario() -> None:
    helper = DeduplicationGroupingHelper()
    raw_owner_texts = (
        "u.s. forest service",
        "u.s. forest service",
        "us forest service",
        "USFS",
        "Avery Rowan",
        "Avery Rowan",
        "Avery R. Rowan",
        "Casey Vale",
        "Casey Vail",
    )
    canonical_entity_lookup = {
        "US FOREST SERVICE": "U.S. FOREST SERVICE",
        "USFS": "U.S. FOREST SERVICE",
    }

    plan = helper.build_name_reduction_plan(raw_owner_texts, canonical_entity_lookup)

    assert dict(plan.cleaned_name_index) == {
        "US FOREST SERVICE": (0, 1, 2),
        "USFS": (3,),
        "AVERY ROWAN": (4, 5, 6),
        "CASEY VALE": (7,),
        "CASEY VAIL": (8,),
    }
    assert plan.seed_lookup.name_to_seed_key["US FOREST SERVICE"] == "ENTITY:U.S. FOREST SERVICE"
    assert plan.seed_lookup.name_to_seed_key["USFS"] == "ENTITY:U.S. FOREST SERVICE"
    assert plan.seed_lookup.name_to_seed_key["CASEY VALE"] == plan.seed_lookup.name_to_seed_key["CASEY VAIL"]
    assert plan.seed_lookup.name_to_seed_key["AVERY ROWAN"].startswith("MPH:")
def test_matching_helper_skips_blank_raw_names_and_preserves_seed_coverage() -> None:
    helper = DeduplicationGroupingHelper()
    plan = helper.build_name_reduction_plan(
        ("", " ", "USFS"),
        {"USFS": "U.S. FOREST SERVICE"},
    )

    assert dict(plan.cleaned_name_index) == {"USFS": (2,)}
    assert set(plan.cleaned_name_index) == set(plan.seed_lookup.name_to_seed_key)


def test_matching_helper_merges_rows_with_same_cleaned_name() -> None:
    helper = DeduplicationGroupingHelper()
    plan = helper.build_name_reduction_plan(
        ("Rowan Alder", "Rowan E. Alder"),
        {},
    )

    assert dict(plan.cleaned_name_index) == {"ROWAN ALDER": (0, 1)}
