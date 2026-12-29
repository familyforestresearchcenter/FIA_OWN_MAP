from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Pattern

from ...schemas.canonical_keyword import CanonicalKeyword
from ...schemas.keyword import Keyword
from ...schemas.keyword_search_hit import KeywordSearchHit


def normalize_search_text(text: object) -> str:
    return " ".join(str(text).upper().split())


def compile_keyword_pattern(keyword: Keyword) -> Pattern[str]:
    if keyword.acronym:
        normalized = keyword.value.replace(".", "").replace(" ", "").upper()
        letters = [re.escape(letter) for letter in normalized]
        pattern = r"\b" + r"\s*\.?\s*".join(letters) + r"\b"
        return re.compile(pattern, flags=re.IGNORECASE)

    keyword_value = " ".join(keyword.value.upper().split())
    if " " in keyword_value:
        phrase_tokens = [re.escape(token) for token in keyword_value.split()]
        return re.compile(r"\b" + r"\s+".join(phrase_tokens) + r"\b", flags=re.IGNORECASE)
    return re.compile(rf"\b{re.escape(keyword_value)}\b", flags=re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class CompiledKeywordMatcher:
    canonical_name: str
    keyword_group: str
    owncd: int | None
    unique_owner: bool
    matched_term: str
    matched_term_is_acronym: bool
    matched_term_is_hard_match: bool
    pattern: Pattern[str] = field(repr=False, compare=False)

    @classmethod
    def from_definition(
        cls,
        definition: CanonicalKeyword,
        keyword: Keyword,
    ) -> "CompiledKeywordMatcher":
        return cls(
            canonical_name=definition.name,
            keyword_group=definition.keyword_group,
            owncd=definition.owncd,
            unique_owner=definition.unique_owner,
            matched_term=keyword.value,
            matched_term_is_acronym=keyword.acronym,
            matched_term_is_hard_match=keyword.hard_match,
            pattern=compile_keyword_pattern(keyword),
        )

    @classmethod
    def from_group_keyword(
        cls,
        group_name: str,
        keyword: Keyword,
    ) -> "CompiledKeywordMatcher":
        return cls(
            canonical_name="",
            keyword_group=group_name,
            owncd=None,
            unique_owner=False,
            matched_term=keyword.value,
            matched_term_is_acronym=keyword.acronym,
            matched_term_is_hard_match=keyword.hard_match,
            pattern=compile_keyword_pattern(keyword),
        )

    def matches(self, normalized_text: str) -> bool:
        return bool(self.pattern.search(normalized_text))

    def to_hit(self) -> KeywordSearchHit:
        return KeywordSearchHit(
            canonical_name=self.canonical_name,
            keyword_group=self.keyword_group,
            owncd=self.owncd,
            unique_owner=self.unique_owner,
            matched_term=self.matched_term,
            matched_term_is_acronym=self.matched_term_is_acronym,
            matched_term_is_hard_match=self.matched_term_is_hard_match,
        )
