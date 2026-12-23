from deduplication_grouping import KnownEntityResources, DeduplicationGroupingHelper


def test_known_entity_resources_load_default_json() -> None:
    resources = KnownEntityResources.from_default_json()

    assert resources.validate() == ()
    assert "Forest Service" in resources.definitions
    assert resources.definitions["Forest Service"].owncd == 25
    assert "USFS" in resources.definitions["Forest Service"].search_terms


def test_matching_helper_builds_known_entity_lookup_by_owncd() -> None:
    helper = DeduplicationGroupingHelper()
    lookup = helper.build_canonical_entity_lookup_for_owncd(25)

    assert lookup["USFS"] == "Forest Service"
    assert lookup["USFWS"] == "U.S. Fish and Wildlife Service"
    assert lookup["US FOREST SERVICE"] == "Forest Service"
    assert lookup["BIA"] == "Bureau OF Indian Affairs"
    assert "ADM" not in lookup


def test_matching_helper_seeds_known_entities_before_metaphone_for_matching_blocks() -> None:
    helper = DeduplicationGroupingHelper()
    plan = helper.build_name_reduction_plan_for_owncd(
        (
            "u.s. forest service",
            "USFS",
            "US FOREST SERVCE",
            "BIA",
            "Bureau of Indian Affairs",
        ),
        owncd=25,
    )

    assert plan.seed_lookup.name_to_seed_key["US FOREST SERVICE"] == "ENTITY:Forest Service"
    assert plan.seed_lookup.name_to_seed_key["USFS"] == "ENTITY:Forest Service"
    assert plan.seed_lookup.name_to_seed_key["BIA"] == "ENTITY:Bureau OF Indian Affairs"
    assert plan.seed_lookup.name_to_seed_key["BUREAU OF INDIAN AFFAIRS"] == "ENTITY:Bureau OF Indian Affairs"
    assert not plan.seed_lookup.name_to_seed_key["USFS"].startswith("MPH:")


def test_matching_helper_seeds_usfws_to_fish_and_wildlife_entity() -> None:
    helper = DeduplicationGroupingHelper()
    plan = helper.build_name_reduction_plan_for_owncd(
        (
            "US FISH AND WILDLIFE SERVICE",
            "USFWS",
        ),
        owncd=25,
    )

    assert plan.seed_lookup.name_to_seed_key["US FISH AND WILDLIFE SERVICE"] == "ENTITY:U.S. Fish and Wildlife Service"
    assert plan.seed_lookup.name_to_seed_key["USFWS"] == "ENTITY:U.S. Fish and Wildlife Service"


def test_matching_helper_does_not_seed_generic_wildlife_service_terms_as_usfws_entity() -> None:
    helper = DeduplicationGroupingHelper()
    plan = helper.build_name_reduction_plan_for_owncd(
        (
            "FISH AND WILDLIFE SERVICE",
            "WILDLIFE SERVICE",
            "FWS",
        ),
        owncd=25,
    )

    assert plan.seed_lookup.name_to_seed_key["FISH AND WILDLIFE SERVICE"] != "ENTITY:U.S. Fish and Wildlife Service"
    assert plan.seed_lookup.name_to_seed_key["WILDLIFE SERVICE"] != "ENTITY:U.S. Fish and Wildlife Service"
    assert plan.seed_lookup.name_to_seed_key["FWS"] != "ENTITY:U.S. Fish and Wildlife Service"


def test_matching_helper_bridges_entity_typo_variants_back_to_seeded_entity_bucket() -> None:
    helper = DeduplicationGroupingHelper()
    plan = helper.build_name_reduction_plan_for_owncd(
        (
            "US FOREST SERVICE",
            "US FOREST SERVCE",
            "BUREAU OF INDIAN AFFAIRS",
            "BUREAU OF INDIAN AFFRS",
            "NATIONAL PARK SERVICE",
            "NATL PARK SERVICE",
        ),
        owncd=25,
    )

    assert plan.seed_lookup.name_to_seed_key["US FOREST SERVICE"] == "ENTITY:Forest Service"
    assert plan.seed_lookup.name_to_seed_key["US FOREST SERVCE"] == "ENTITY:Forest Service"
    assert plan.seed_lookup.name_to_seed_key["BUREAU OF INDIAN AFFAIRS"] == "ENTITY:Bureau OF Indian Affairs"
    assert plan.seed_lookup.name_to_seed_key["BUREAU OF INDIAN AFFRS"] == "ENTITY:Bureau OF Indian Affairs"
    assert plan.seed_lookup.name_to_seed_key["NATIONAL PARK SERVICE"] == "ENTITY:National Park Service"
    assert plan.seed_lookup.name_to_seed_key["NATL PARK SERVICE"] == "ENTITY:National Park Service"
