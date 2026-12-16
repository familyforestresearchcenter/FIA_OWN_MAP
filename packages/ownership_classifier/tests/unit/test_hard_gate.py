from ownership_classifier.gating.hard_gate import evaluate_hard_gate
from ownership_classifier.keywords import CanonicalKeyword, Keyword, KeywordGroup
from ownership_classifier.keywords.keyword_resources import ClassificationKeywordResources


def _resources() -> ClassificationKeywordResources:
    forest = CanonicalKeyword(
        name="Forest Service",
        keyword_group="federal",
        owncd=25,
        unique_owner=True,
        search_terms=(Keyword(value="FOREST SERVICE", hard_match=True),),
    )
    ranch = CanonicalKeyword(
        name="Ranch",
        keyword_group="agriculture",
        owncd=41,
        unique_owner=False,
        search_terms=(Keyword(value="RANCH"),),
    )
    return ClassificationKeywordResources(
        groups={
            "federal": KeywordGroup(name="federal", keywords=forest.search_terms),
            "agriculture": KeywordGroup(name="agriculture", keywords=ranch.search_terms),
        },
        keyword_definitions={"Forest Service": forest, "Ranch": ranch},
    )


def test_hard_gate_locks_unavailable_class_for_empty_owners() -> None:
    got = evaluate_hard_gate("", "", _resources())

    assert (got.locked, got.assigned_class, got.reason) == (True, -99, "explicit_unavailable_owner")


def test_hard_gate_locks_hard_matched_keyword_class() -> None:
    got = evaluate_hard_gate("US FOREST SERVICE", "", _resources())

    assert (got.locked, got.assigned_class, got.reason) == (True, 25, "hard_match:Forest Service")


def test_hard_gate_stays_open_without_hard_match() -> None:
    got = evaluate_hard_gate("SMITH RANCH", "", _resources())

    assert got.locked is False
