from dataclasses import dataclass

from .keyword import Keyword


@dataclass(frozen=True, slots=True)
class CanonicalKeyword:
    name: str
    keyword_group: str
    owncd: int | None
    unique_owner: bool
    search_terms: tuple[Keyword, ...]
