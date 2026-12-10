from ownership_shared import join_parts, normalize_whitespace


def test_normalize_whitespace_collapses_spaces_and_handles_none() -> None:
    assert normalize_whitespace("  ALPHA   TIMBER  LLC ") == "ALPHA TIMBER LLC"
    assert normalize_whitespace(None) == ""


def test_join_parts_skips_blank_parts() -> None:
    assert join_parts("ALPHA", "", "TIMBER", "LLC") == "ALPHA TIMBER LLC"
