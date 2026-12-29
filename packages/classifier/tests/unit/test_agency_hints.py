from classifier.src.helpers.features.agency_hints import build_no_match_hint_texts, has_port_authority_pattern


def test_has_port_authority_pattern_needs_both_tokens() -> None:
    assert has_port_authority_pattern("SEATTLE PORT AUTHORITY") is True
    assert has_port_authority_pattern("SEATTLE PORT") is False


def test_hints_cover_fish_agencies_and_prefer_wildlife() -> None:
    assert build_no_match_hint_texts("", "", "FISH WILDLIFE DEPT") == ("FISH WILDLIFE DEPT FISH AND WILDLIFE",)
    assert build_no_match_hint_texts("", "", "FISH GAME DEPT") == ("FISH GAME DEPT FISH AND GAME",)


def test_hints_cover_commonwealth_and_town_fragments() -> None:
    assert build_no_match_hint_texts("COMM, MASSACHUSETTS OF", "", "COMM MASSACHUSETTS") == (
        "COMM MASSACHUSETTS COMMONWEALTH OF",
    )
    assert build_no_match_hint_texts("EAST, BRIDGEWATER T", "", "EAST BRIDGEWATER") == (
        "EAST BRIDGEWATER TOWN OF",
    )


def test_hints_are_empty_when_owner2_present_or_no_pattern() -> None:
    assert build_no_match_hint_texts("EAST, BRIDGEWATER T", "SMITH", "EAST BRIDGEWATER") == ()
    assert build_no_match_hint_texts("ACME TIMBER", "", "ACME TIMBER") == ()
