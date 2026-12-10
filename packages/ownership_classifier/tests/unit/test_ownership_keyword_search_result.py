from ownership_classifier.core.models import (
    CanonicalKeyword,
    Keyword,
    KeywordGroup,
    OwnershipKeywordSearchResult,
)
from ownership_classifier.resources.keyword_resources import ClassificationKeywordResources


def test_keyword_search_result_tracks_flags_without_hard_match() -> None:
    federal = CanonicalKeyword(
        name="United States OF America",
        keyword_group="federal",
        owncd=25,
        unique_owner=True,
        search_terms=(Keyword(value="AMERICA"),),
    )
    corporate = CanonicalKeyword(
        name="Limited Liability Company",
        keyword_group="corporate",
        owncd=41,
        unique_owner=False,
        search_terms=(Keyword(value="LLC", acronym=True),),
    )
    resources = ClassificationKeywordResources(
        groups={
            "federal": KeywordGroup(name="federal", keywords=federal.search_terms),
            "corporate": KeywordGroup(name="corporate", keywords=corporate.search_terms),
        },
        keyword_definitions={
            "United States OF America": federal,
            "Limited Liability Company": corporate,
        },
    )

    result = OwnershipKeywordSearchResult(
        cleaned_owner="AMERICA GYMNASTICS LLC",
        keyword_resources=resources,
    )

    assert result.contains_government
    assert result.contains_federal
    assert result.contains_corporate
    assert result.has_non_government_match
    assert result.government_match_count == 1
    assert result.non_government_match_count == 1
    assert not result.government_word_only
    assert not result.single_government_term_match
    assert result.has_acronym_match
    assert not result.has_hard_match
    assert not result.no_keyword_match
    assert result.audit is None
    assert result.to_feature_dict()["contains_corporate"]
    assert "matched_terms" not in result.to_feature_dict()


def test_keyword_search_result_distinguishes_family_from_trust_flags() -> None:
    family = CanonicalKeyword(
        name="Family",
        keyword_group="family",
        owncd=45,
        unique_owner=False,
        search_terms=(Keyword(value="FAMILY"),),
    )
    trust = CanonicalKeyword(
        name="Trust",
        keyword_group="trust",
        owncd=45,
        unique_owner=False,
        search_terms=(Keyword(value="TRUST"),),
    )
    resources = ClassificationKeywordResources(
        groups={
            "family": KeywordGroup(name="family", keywords=family.search_terms),
            "trust": KeywordGroup(name="trust", keywords=trust.search_terms),
        },
        keyword_definitions={
            "Family": family,
            "Trust": trust,
        },
    )

    result = OwnershipKeywordSearchResult(
        cleaned_owner="SMITH FAMILY TRUST",
        keyword_resources=resources,
    )

    assert result.contains_family
    assert result.contains_trust
    assert result.to_feature_dict()["contains_family"]
    assert result.to_feature_dict()["contains_trust"]


def test_keyword_search_result_exposes_agriculture_feature() -> None:
    agriculture = CanonicalKeyword(
        name="Ranch",
        keyword_group="agriculture",
        owncd=41,
        unique_owner=False,
        search_terms=(Keyword(value="RANCH"),),
    )
    resources = ClassificationKeywordResources(
        groups={
            "agriculture": KeywordGroup(name="agriculture", keywords=agriculture.search_terms),
        },
        keyword_definitions={
            "Ranch": agriculture,
        },
    )

    result = OwnershipKeywordSearchResult(
        cleaned_owner="DOUBLE EAGLE RANCH LLC",
        keyword_resources=resources,
    )

    assert result.contains_agriculture
    assert result.to_feature_dict()["contains_agriculture"]


def test_keyword_search_result_exposes_hoa_family_features() -> None:
    housing_association = CanonicalKeyword(
        name="Community Association",
        keyword_group="housing_association_43",
        owncd=43,
        unique_owner=False,
        search_terms=(Keyword(value="COMMUNITY ASSOCIATION"),),
    )
    condominium = CanonicalKeyword(
        name="Condominium",
        keyword_group="condominium_43",
        owncd=43,
        unique_owner=False,
        search_terms=(Keyword(value="CONDOMINIUM"),),
    )
    owners_association = CanonicalKeyword(
        name="Owners Association",
        keyword_group="owners_association_43",
        owncd=43,
        unique_owner=False,
        search_terms=(Keyword(value="OWNERS ASSOCIATION"),),
    )
    resources = ClassificationKeywordResources(
        groups={
            "housing_association_43": KeywordGroup(
                name="housing_association_43",
                keywords=housing_association.search_terms,
            ),
            "condominium_43": KeywordGroup(name="condominium_43", keywords=condominium.search_terms),
            "owners_association_43": KeywordGroup(
                name="owners_association_43",
                keywords=owners_association.search_terms,
            ),
        },
        keyword_definitions={
            "Community Association": housing_association,
            "Condominium": condominium,
            "Owners Association": owners_association,
        },
    )

    result = OwnershipKeywordSearchResult(
        cleaned_owner="WHITETAIL COMMUNITY ASSOCIATION OWNERS ASSOCIATION CONDOMINIUM",
        keyword_resources=resources,
    )

    assert result.contains_association
    assert result.contains_housing_association
    assert result.contains_condominium
    assert result.contains_owners_association
    assert result.to_feature_dict()["contains_housing_association"]
    assert result.to_feature_dict()["contains_condominium"]
    assert result.to_feature_dict()["contains_owners_association"]


def test_keyword_search_result_exposes_audit_when_debug_enabled() -> None:
    federal = CanonicalKeyword(
        name="United States OF America",
        keyword_group="federal",
        owncd=25,
        unique_owner=True,
        search_terms=(Keyword(value="AMERICA"),),
    )
    corporate = CanonicalKeyword(
        name="Limited Liability Company",
        keyword_group="corporate",
        owncd=41,
        unique_owner=False,
        search_terms=(Keyword(value="LLC", acronym=True),),
    )
    resources = ClassificationKeywordResources(
        groups={
            "federal": KeywordGroup(name="federal", keywords=federal.search_terms),
            "corporate": KeywordGroup(name="corporate", keywords=corporate.search_terms),
        },
        keyword_definitions={
            "United States OF America": federal,
            "Limited Liability Company": corporate,
        },
    )

    result = OwnershipKeywordSearchResult(
        cleaned_owner="AMERICA GYMNASTICS LLC",
        keyword_resources=resources,
        debug=True,
    )

    assert result.audit is not None
    assert result.audit.match_count == 2
    assert result.audit.matched_keyword_count == 2


def test_keyword_search_result_returns_hard_match_details() -> None:
    federal = CanonicalKeyword(
        name="Forest Service",
        keyword_group="federal",
        owncd=25,
        unique_owner=True,
        search_terms=(
            Keyword(value="FOREST SERVICE", hard_match=True),
            Keyword(value="FS", acronym=True),
        ),
    )
    resources = ClassificationKeywordResources(
        groups={"federal": KeywordGroup(name="federal", keywords=federal.search_terms)},
        keyword_definitions={"Forest Service": federal},
    )

    result = OwnershipKeywordSearchResult(
        cleaned_owner="UNITED STATES FOREST SERVICE",
        keyword_resources=resources,
        debug=True,
    )

    assert result.has_hard_match
    assert result.hard_match_owncd == 25
    assert result.hard_match_keyword_name == "Forest Service"
    assert result.hard_match_term == "FOREST SERVICE"
    assert result.audit.to_log_details()["matched_terms"] == ["FOREST SERVICE"]


def test_keyword_search_result_collapses_overlapping_hard_matches_to_specific_canonical() -> None:
    broad_department = CanonicalKeyword(
        name="United States Department",
        keyword_group="federal",
        owncd=25,
        unique_owner=False,
        search_terms=(Keyword(value="US DEPT", hard_match=True),),
    )
    transportation = CanonicalKeyword(
        name="US Department OF Transportation",
        keyword_group="federal",
        owncd=25,
        unique_owner=True,
        search_terms=(Keyword(value="US DEPT OF TRANSPORTATION", hard_match=True),),
    )
    resources = ClassificationKeywordResources(
        groups={"federal": KeywordGroup(name="federal", keywords=())},
        keyword_definitions={
            "United States Department": broad_department,
            "US Department OF Transportation": transportation,
        },
    )

    result = OwnershipKeywordSearchResult(
        cleaned_owner="US DEPT OF TRANSPORTATION",
        keyword_resources=resources,
    )

    assert result.has_hard_match
    assert not result.multiple_hard_matches
    assert result.hard_match_keyword_name == "US Department OF Transportation"
    assert result.hard_match_term == "US DEPT OF TRANSPORTATION"


def test_keyword_search_result_keeps_dot_match_strict() -> None:
    dot = CanonicalKeyword(
        name="Department OF Transportation",
        keyword_group="general_government",
        owncd=0,
        unique_owner=False,
        search_terms=(
            Keyword(value="DOT", acronym=True),
            Keyword(value="US DOT"),
            Keyword(value="USDOT", acronym=True),
        ),
    )
    resources = ClassificationKeywordResources(
        groups={"general_government": KeywordGroup(name="general_government", keywords=dot.search_terms)},
        keyword_definitions={"Department OF Transportation": dot},
    )

    result = OwnershipKeywordSearchResult(
        cleaned_owner="DOT",
        keyword_resources=resources,
        debug=True,
    )

    assert result.contains_government
    assert result.contains_general_government
    assert result.government_word_only
    assert result.single_government_term_match
    assert result.government_match_count == 1
    assert result.non_government_match_count == 0
    assert result.audit.matched_terms == ("DOT",)


def test_keyword_search_result_marks_no_keyword_match() -> None:
    resources = ClassificationKeywordResources.empty()

    result = OwnershipKeywordSearchResult(
        cleaned_owner="JANE SMITH",
        keyword_resources=resources,
        debug=True,
    )

    assert result.no_keyword_match
    assert not result.contains_government
    assert not result.contains_corporate
    assert result.audit.match_count == 0


def test_keyword_search_result_distinguishes_single_government_term_from_supported_case() -> None:
    federal = CanonicalKeyword(
        name="Federal",
        keyword_group="general_government",
        owncd=0,
        unique_owner=False,
        search_terms=(Keyword(value="FEDERAL"),),
    )
    forest_service = CanonicalKeyword(
        name="Forest Service",
        keyword_group="federal",
        owncd=25,
        unique_owner=True,
        search_terms=(
            Keyword(value="FOREST SERVICE"),
            Keyword(value="US FOREST SERVICE"),
        ),
    )
    resources = ClassificationKeywordResources(
        groups={
            "general_government": KeywordGroup(name="general_government", keywords=federal.search_terms),
            "federal": KeywordGroup(name="federal", keywords=forest_service.search_terms),
        },
        keyword_definitions={
            "Federal": federal,
            "Forest Service": forest_service,
        },
    )

    weak_result = OwnershipKeywordSearchResult(
        cleaned_owner="FEDERAL",
        keyword_resources=resources,
    )
    supported_result = OwnershipKeywordSearchResult(
        cleaned_owner="US FOREST SERVICE",
        keyword_resources=resources,
    )

    assert weak_result.government_word_only
    assert weak_result.single_government_term_match
    assert weak_result.government_match_count == 1
    assert supported_result.government_match_count == 1
    assert not supported_result.government_word_only
    assert not supported_result.single_government_term_match
