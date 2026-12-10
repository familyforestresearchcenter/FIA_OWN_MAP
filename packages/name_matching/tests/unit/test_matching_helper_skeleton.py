from name_matching import OwnershipNameMatchingHelper


def test_matching_helper_builds_metaphone_code_sets() -> None:
    helper = OwnershipNameMatchingHelper()
    cases = [
        {"row_id": "forest-service", "cleaned_owner": "US FOREST SERVICE"},
        {"row_id": "family-name", "cleaned_owner": "ROWAN E ALDER"},
    ]
    expected = {
        "forest-service": {
            "cleaned_owner": "US FOREST SERVICE",
            "has_primary_codes": True,
            "has_any_codes": True,
        },
        "family-name": {
            "cleaned_owner": "ROWAN E ALDER",
            "has_primary_codes": True,
            "has_any_codes": True,
        },
    }

    got = {}
    for case in cases:
        code_set = helper.build_metaphone_code_set(case["cleaned_owner"])
        got[case["row_id"]] = {
            "cleaned_owner": code_set.cleaned_owner,
            "has_primary_codes": bool(code_set.primary_codes),
            "has_any_codes": bool(code_set.all_codes),
        }

    assert got == expected
def test_matching_helper_builds_name_reduction_plan_for_review_scenario() -> None:
    helper = OwnershipNameMatchingHelper()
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

    assert dict(plan.raw_name_index) == {
        "u.s. forest service": (0, 1),
        "us forest service": (2,),
        "USFS": (3,),
        "Avery Rowan": (4, 5),
        "Avery R. Rowan": (6,),
        "Casey Vale": (7,),
        "Casey Vail": (8,),
    }
    assert dict(plan.cleaned_name_index) == {
        "US FOREST SERVICE": (0, 1, 2),
        "USFS": (3,),
        "AVERY ROWAN": (4, 5, 6),
        "CASEY VALE": (7,),
        "CASEY VAIL": (8,),
    }
    assert dict(plan.canonical_name_index) == {
        "U.S. FOREST SERVICE": ("US FOREST SERVICE", "USFS"),
        "AVERY ROWAN": ("AVERY ROWAN",),
        "CASEY VALE": ("CASEY VALE",),
        "CASEY VAIL": ("CASEY VAIL",),
    }
    candidate_names = set().union(*plan.candidate_metaphone_index.values())

    assert "US FOREST SERVICE" not in candidate_names
    assert "USFS" not in candidate_names
    assert "AVERY ROWAN" in candidate_names
    assert "CASEY VALE" in candidate_names
    assert "CASEY VAIL" in candidate_names
    assert plan.seed_lookup.name_to_seed_key["US FOREST SERVICE"] == "ENTITY:U.S. FOREST SERVICE"
    assert plan.seed_lookup.name_to_seed_key["USFS"] == "ENTITY:U.S. FOREST SERVICE"
    assert plan.seed_lookup.name_to_seed_key["CASEY VALE"] == plan.seed_lookup.name_to_seed_key["CASEY VAIL"]
    assert plan.seed_lookup.name_to_seed_key["AVERY ROWAN"].startswith("MPH:")
    assert "ENTITY:U.S. FOREST SERVICE" in set().union(*plan.seed_lookup.metaphone_lookup_index.values())
    assert "CASEY VALE" in set(plan.candidate_metaphone_representatives.values())
    assert plan.should_run_metaphone is True


def test_matching_helper_keeps_entity_names_in_lookup_but_out_of_candidate_metaphone_index() -> None:
    helper = OwnershipNameMatchingHelper()
    plan = helper.build_name_reduction_plan(
        ("US FOREST SERVICE", "USFS", "AVERY ROWAN"),
        {"US FOREST SERVICE": "U.S. FOREST SERVICE", "USFS": "U.S. FOREST SERVICE"},
    )

    candidate_names = set().union(*plan.candidate_metaphone_index.values())
    lookup_seed_keys = set(plan.seed_lookup.name_to_seed_key.values())
    metaphone_lookup_seed_keys = set().union(*plan.seed_lookup.metaphone_lookup_index.values())

    assert "US FOREST SERVICE" not in candidate_names
    assert "USFS" not in candidate_names
    assert "ENTITY:U.S. FOREST SERVICE" in lookup_seed_keys
    assert "ENTITY:U.S. FOREST SERVICE" in metaphone_lookup_seed_keys


def test_matching_helper_skips_blank_raw_names_and_preserves_seed_coverage() -> None:
    helper = OwnershipNameMatchingHelper()
    plan = helper.build_name_reduction_plan(
        ("", " ", "USFS"),
        {"USFS": "U.S. FOREST SERVICE"},
    )

    assert plan.skipped_raw_indices == (0, 1)
    assert dict(plan.raw_name_index) == {"USFS": (2,)}
    assert set(plan.cleaned_name_index) == set(plan.seed_lookup.name_to_seed_key)


def test_matching_helper_skips_metaphone_when_only_one_unresolved_name_remains() -> None:
    helper = OwnershipNameMatchingHelper()
    plan = helper.build_name_reduction_plan(
        ("Rowan Alder", "Rowan E. Alder"),
        {},
    )

    assert dict(plan.cleaned_name_index) == {"ROWAN ALDER": (0, 1)}
    assert plan.unresolved_names == ("ROWAN ALDER",)
    assert plan.should_run_metaphone is False
