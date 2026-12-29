from dataclasses import dataclass

from .keyword import Keyword


@dataclass(frozen=True, slots=True)
class KeywordGroup:
    name: str
    keywords: tuple[Keyword, ...]
