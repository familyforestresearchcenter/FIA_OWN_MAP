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
