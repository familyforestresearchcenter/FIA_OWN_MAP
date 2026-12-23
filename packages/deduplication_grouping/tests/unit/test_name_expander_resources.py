from deduplication_grouping import NameExpanderResources, DeduplicationGroupingHelper


def test_name_expander_resources_load_default_json() -> None:
    resources = NameExpanderResources.from_default_json()

    assert resources.validate() == ()
    assert resources.abbreviation_to_canonical["Benj."] == "Benjamin"
    assert resources.abbreviation_to_canonical["Eliz."] == "Elizabeth"
    assert resources.abbreviation_to_canonical["Chas"] == "Charles"
    assert resources.abbreviation_to_canonical["GEO"] == "George"
    assert resources.abbreviation_to_canonical["EDW"] == "Edward"
    assert resources.abbreviation_to_canonical["JON"] == "Jonathan"


def test_name_expander_resources_expand_known_abbreviations_but_not_single_initials() -> None:
    resources = NameExpanderResources.from_default_json()

    assert resources.expand_text("Benj. Wyatt") == "Benjamin Wyatt"
    assert resources.expand_text("Eliz. Lemon") == "Elizabeth Lemon"
    assert resources.expand_text("GEO Washington") == "George Washington"
    assert resources.expand_text("EDW Johnson") == "Edward Johnson"
    assert resources.expand_text("JON Stewart") == "Jonathan Stewart"
    assert resources.expand_text("C. Bing") == "C. Bing"


def test_name_expander_resources_match_sequential_regex_reference_with_cache() -> None:
    resources = NameExpanderResources.from_default_json()
    texts = [
        "Benj. Wyatt", "GEO Washington", "edw johnson", "JON JON Stewart", "C. Bing", "Plain Name",
        "Chas. & Eliz. Lemon", "", "José Benj.", "Benj. Wyatt",
    ]
    expected = []
    for text in texts:
        reference = text
        for pattern, canonical_name, _ in resources._compiled_patterns:
            reference = pattern.sub(canonical_name, reference)
        expected.append(reference)

    got = [resources.expand_text(text) for text in texts]
    got_cached = [resources.expand_text(text) for text in texts]

    assert got == expected
    assert got_cached == expected


def test_matching_helper_uses_name_expander_during_cleaning() -> None:
    helper = DeduplicationGroupingHelper()
    plan = helper.build_name_reduction_plan(
        (
            "Benj. Wyatt",
            "Benjamin Wyatt",
            "C. Bing",
            "Chandler Bing",
        ),
        {},
    )

    assert dict(plan.cleaned_name_index) == {
        "BENJAMIN WYATT": (0, 1),
        "BING": (2,),
        "CHANDLER BING": (3,),
    }


def test_matching_helper_expands_added_undotted_aliases_from_master_data() -> None:
    helper = DeduplicationGroupingHelper()
    plan = helper.build_name_reduction_plan(
        (
            "GEO Smith",
            "George Smith",
            "EDW Baker",
            "Edward Baker",
            "JON Carter",
            "Jonathan Carter",
        ),
        {},
    )

    assert dict(plan.cleaned_name_index) == {
        "GEORGE SMITH": (0, 1),
        "EDWARD BAKER": (2, 3),
        "JONATHAN CARTER": (4, 5),
    }
