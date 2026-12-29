from classifier.src.helpers.features.state_reference_resources import StateReferenceResources


def test_state_reference_resources_detect_exact_state_name_owner() -> None:
    resources = StateReferenceResources.from_default_json()

    result = resources.analyze("NEW, JERSEY L")

    assert result.contains_state_reference
    assert result.contains_state_full_name
    assert result.contains_state_government_context
    assert result.exact_state_name_only


def test_state_reference_resources_single_word_state_with_initial_is_not_exact_state_name() -> None:
    resources = StateReferenceResources.from_default_json()

    got_person = resources.analyze("WASHINGTON, J")
    got_state = resources.analyze("WASHINGTON")

    assert not got_person.exact_state_name_only
    assert got_state.exact_state_name_only


def test_state_reference_resources_detect_context_bound_state_abbreviation() -> None:
    resources = StateReferenceResources.from_default_json()

    result = resources.analyze("SD GAME FISH SD GAME PARKS")

    assert result.contains_state_reference
    assert result.contains_state_abbreviation
    assert result.contains_state_government_context


def test_state_reference_resources_skip_ambiguous_colorado_abbreviation() -> None:
    resources = StateReferenceResources.from_default_json()

    result = resources.analyze("JEFFERSON CO GAME AUTHORITY")

    assert not result.contains_state_reference
    assert not result.contains_state_abbreviation
    assert not result.contains_state_government_context
