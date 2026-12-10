from __future__ import annotations

from dataclasses import dataclass

from .keyword_search_hit import KeywordSearchHit


@dataclass(frozen=True, slots=True)
class KeywordSearchAudit:
    cleaned_owner: str
    matches: tuple[KeywordSearchHit, ...]
    matched_keyword_names: tuple[str, ...]
    matched_groups: tuple[str, ...]
    matched_terms: tuple[str, ...]
    match_count: int
    matched_keyword_count: int
    has_acronym_match: bool
    multiple_keyword_matches: bool
    multiple_hard_matches: bool

    def to_log_details(self) -> dict[str, object]:
        return {
            "cleaned_owner": self.cleaned_owner,
            "match_count": self.match_count,
            "matched_keyword_count": self.matched_keyword_count,
            "matched_terms": list(self.matched_terms),
            "matched_keyword_names": list(self.matched_keyword_names),
            "matched_groups": list(self.matched_groups),
            "has_acronym_match": self.has_acronym_match,
            "multiple_keyword_matches": self.multiple_keyword_matches,
            "multiple_hard_matches": self.multiple_hard_matches,
            "matches": [
                {
                    "canonical_name": match.canonical_name,
                    "keyword_group": match.keyword_group,
                    "owncd": match.owncd,
                    "unique_owner": match.unique_owner,
                    "matched_term": match.matched_term,
                    "matched_term_is_acronym": match.matched_term_is_acronym,
                    "matched_term_is_hard_match": match.matched_term_is_hard_match,
                }
                for match in self.matches
            ],
        }
