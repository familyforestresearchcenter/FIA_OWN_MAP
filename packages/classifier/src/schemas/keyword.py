from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Keyword:
    value: str
    acronym: bool = False
    hard_match: bool = False
