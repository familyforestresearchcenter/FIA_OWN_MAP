from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class KeywordSearchHit:
    canonical_name: str
    keyword_group: str
    owncd: int | None
    unique_owner: bool
    matched_term: str
    matched_term_is_acronym: bool = False
    matched_term_is_hard_match: bool = False
