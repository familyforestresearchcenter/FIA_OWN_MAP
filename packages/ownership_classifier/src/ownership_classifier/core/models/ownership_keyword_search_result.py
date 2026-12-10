from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .keyword_search_audit import KeywordSearchAudit
from .keyword_search_hit import KeywordSearchHit

if TYPE_CHECKING:
    from ...resources.keyword_resources import ClassificationKeywordResources

# account for farm and trust logic failing
# add ranch and cattle similar to farm
# vineyard and orchards treated as family
# run the models just the master 
# i need to validate the original testing sets, those seem to be incorrect
# i need to look at us postal 
# "us service" as a specific search term
# look at "kenneth towne"


_GOVERNMENT_GROUPS = {
    "general_government",
    "federal",
    "state_government",
    "local_government",
}
_GROUP_FLAG_SOURCES = {
    "contains_general_government": ("general_government",),
    "contains_federal": ("federal",),
    "contains_state_government": ("state_government",),
    "contains_local_government": ("local_government",),
    "contains_corporate": ("corporate", "corporate_known"),
    "contains_agriculture": ("agriculture",),
    "contains_family": ("family",),
    "contains_religious": ("religious",),
    "contains_trust": ("trust",),
    "contains_conservation": ("conservation_42",),
    "contains_family_farm": ("family_farm",),
    "contains_association": (
        "association_43",
        "housing_association_43",
        "condominium_43",
        "owners_association_43",
    ),
    "contains_housing_association": ("housing_association_43",),
    "contains_condominium": ("condominium_43",),
    "contains_owners_association": ("owners_association_43",),
    "contains_junior": ("junior",),
}


@dataclass(frozen=True, slots=True)
class OwnershipKeywordSearchResult:
    cleaned_owner: str
    keyword_resources: "ClassificationKeywordResources" = field(repr=False, compare=False)
    debug: bool = False

    audit: KeywordSearchAudit | None = field(init=False, repr=False, compare=False)

    contains_government: bool = field(init=False)
    contains_general_government: bool = field(init=False)
    contains_federal: bool = field(init=False)
    contains_state_government: bool = field(init=False)
    contains_local_government: bool = field(init=False)
    contains_corporate: bool = field(init=False)
    contains_agriculture: bool = field(init=False)
    contains_family: bool = field(init=False)
    contains_religious: bool = field(init=False)
    contains_trust: bool = field(init=False)
    contains_conservation: bool = field(init=False)
    contains_family_farm: bool = field(init=False)
    contains_association: bool = field(init=False)
    contains_housing_association: bool = field(init=False)
    contains_condominium: bool = field(init=False)
    contains_owners_association: bool = field(init=False)
    contains_junior: bool = field(init=False)

    no_keyword_match: bool = field(init=False)
    government_match_count: int = field(init=False)
    non_government_match_count: int = field(init=False)
    has_non_government_match: bool = field(init=False)
    government_word_only: bool = field(init=False)
    single_government_term_match: bool = field(init=False)
    has_acronym_match: bool = field(init=False)
    has_hard_match: bool = field(init=False)
    hard_match_owncd: int | None = field(init=False)
    hard_match_keyword_name: str | None = field(init=False)
    hard_match_term: str | None = field(init=False)
    multiple_keyword_matches: bool = field(init=False)
    multiple_hard_matches: bool = field(init=False)

    def __post_init__(self) -> None:
        matches = self.keyword_resources.search_hits(self.cleaned_owner)
        canonical_matches = self._collapse_matches_by_canonical(matches)
        hard_matches = tuple(match for match in matches if match.matched_term_is_hard_match)
        resolved_hard_matches = self._collapse_matches_by_canonical(
            self._collapse_redundant_hard_matches(hard_matches)
        )
        has_acronym_match = any(match.matched_term_is_acronym for match in matches)
        multiple_keyword_matches = len(canonical_matches) > 1
        multiple_hard_matches = len(resolved_hard_matches) > 1
        audit = self._build_audit(matches, has_acronym_match, multiple_hard_matches) if self.debug else None
        canonical_groups: set[str] = set()
        for match in canonical_matches:
            canonical_groups.add(match.keyword_group)
        group_features = self._build_group_features(canonical_groups)
        government_match_count = sum(
            1 for match in canonical_matches if match.keyword_group in _GOVERNMENT_GROUPS
        )
        non_government_match_count = sum(
            1 for match in canonical_matches if match.keyword_group not in _GOVERNMENT_GROUPS
        )
        has_non_government_match = non_government_match_count > 0
        government_word_only = (
            group_features["contains_government"]
            and non_government_match_count == 0
            and all(not match.unique_owner for match in canonical_matches)
        )
        single_hard_match = resolved_hard_matches[0] if len(resolved_hard_matches) == 1 else None
        self._set_attributes(
            {
                "audit": audit,
                **group_features,
                "no_keyword_match": not matches,
                "government_match_count": government_match_count,
                "non_government_match_count": non_government_match_count,
                "has_non_government_match": has_non_government_match,
                "government_word_only": government_word_only,
                "single_government_term_match": government_word_only and government_match_count == 1,
                "has_acronym_match": has_acronym_match,
                "has_hard_match": bool(resolved_hard_matches),
                "hard_match_owncd": single_hard_match.owncd if single_hard_match else None,
                "hard_match_keyword_name": (
                    single_hard_match.canonical_name if single_hard_match else None
                ),
                "hard_match_term": single_hard_match.matched_term if single_hard_match else None,
                "multiple_keyword_matches": multiple_keyword_matches,
                "multiple_hard_matches": multiple_hard_matches,
            }
        )

    @staticmethod
    def _collapse_matches_by_canonical(
        matches: tuple[KeywordSearchHit, ...],
    ) -> tuple[KeywordSearchHit, ...]:
        collapsed: dict[str, KeywordSearchHit] = {}
        for match in matches:
            current = collapsed.get(match.canonical_name)
            if current is None or OwnershipKeywordSearchResult._match_rank(match) > OwnershipKeywordSearchResult._match_rank(current):
                collapsed[match.canonical_name] = match
        return tuple(collapsed.values())

    @staticmethod
    def _collapse_redundant_hard_matches(
        matches: tuple[KeywordSearchHit, ...],
    ) -> tuple[KeywordSearchHit, ...]:
        return tuple(
            match
            for match in matches
            if not any(
                OwnershipKeywordSearchResult._is_redundant_hard_match(match, other)
                for other in matches
                if other is not match
            )
        )

    @staticmethod
    def _is_redundant_hard_match(match: KeywordSearchHit, other: KeywordSearchHit) -> bool:
        return (
            match.canonical_name != other.canonical_name
            and len(other.matched_term) > len(match.matched_term)
            and match.matched_term in other.matched_term
        )

    @staticmethod
    def _match_rank(match: KeywordSearchHit) -> tuple[int, int, int]:
        return (
            int(match.matched_term_is_hard_match),
            len(match.matched_term),
            int(not match.matched_term_is_acronym),
        )

    @staticmethod
    def _unique_tuple(values) -> tuple[str, ...]:
        unique_values: list[str] = []
        for value in values:
            if value not in unique_values:
                unique_values.append(value)
        return tuple(unique_values)

    @staticmethod
    def _build_group_features(canonical_groups: set[str]) -> dict[str, bool]:
        features: dict[str, bool] = {}
        for field_name, group_names in _GROUP_FLAG_SOURCES.items():
            matched = False
            for group_name in group_names:
                if group_name in canonical_groups:
                    matched = True
                    break
            features[field_name] = matched
        features["contains_government"] = bool(canonical_groups & _GOVERNMENT_GROUPS)
        return features

    def _set_attributes(self, values: dict[str, object]) -> None:
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def _build_audit(
        self,
        matches: tuple[KeywordSearchHit, ...],
        has_acronym_match: bool,
        multiple_hard_matches: bool,
    ) -> KeywordSearchAudit:
        matched_keyword_names = self._unique_tuple(match.canonical_name for match in matches)
        return KeywordSearchAudit(
            cleaned_owner=self.cleaned_owner,
            matches=matches,
            matched_keyword_names=matched_keyword_names,
            matched_groups=self._unique_tuple(match.keyword_group for match in matches),
            matched_terms=tuple(match.matched_term for match in matches),
            match_count=len(matches),
            matched_keyword_count=len(matched_keyword_names),
            has_acronym_match=has_acronym_match,
            multiple_keyword_matches=len(matched_keyword_names) > 1,
            multiple_hard_matches=multiple_hard_matches,
        )

    def to_feature_dict(self) -> dict[str, object]:
        return {
            "contains_government": self.contains_government,
            "contains_general_government": self.contains_general_government,
            "contains_federal": self.contains_federal,
            "contains_state_government": self.contains_state_government,
            "contains_local_government": self.contains_local_government,
            "contains_corporate": self.contains_corporate,
            "contains_agriculture": self.contains_agriculture,
            "contains_family": self.contains_family,
            "contains_religious": self.contains_religious,
            "contains_trust": self.contains_trust,
            "contains_conservation": self.contains_conservation,
            "contains_family_farm": self.contains_family_farm,
            "contains_association": self.contains_association,
            "contains_housing_association": self.contains_housing_association,
            "contains_condominium": self.contains_condominium,
            "contains_owners_association": self.contains_owners_association,
            "contains_junior": self.contains_junior,
            "no_keyword_match": self.no_keyword_match,
            "government_match_count": self.government_match_count,
            "non_government_match_count": self.non_government_match_count,
            "has_non_government_match": self.has_non_government_match,
            "government_word_only": self.government_word_only,
            "single_government_term_match": self.single_government_term_match,
            "has_acronym_match": self.has_acronym_match,
            "multiple_keyword_matches": self.multiple_keyword_matches,
            "multiple_hard_matches": self.multiple_hard_matches,
        }
