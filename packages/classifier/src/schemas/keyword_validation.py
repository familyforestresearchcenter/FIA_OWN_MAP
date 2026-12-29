from __future__ import annotations

from .canonical_keyword import CanonicalKeyword
from .keyword import Keyword


def validate_keyword(keyword: Keyword) -> tuple[str, ...]:
    if keyword.value.strip():
        return tuple()
    return ("Keyword value must not be blank.",)


def validate_definition(definition: CanonicalKeyword) -> tuple[str, ...]:
    errors: list[str] = []
    if not definition.name.strip():
        errors.append("Canonical keyword name must not be blank.")
    if not definition.keyword_group.strip():
        errors.append(f"Canonical keyword {definition.name!r} must declare keyword_group.")
    if not definition.search_terms:
        errors.append(f"Canonical keyword {definition.name!r} must include at least one search term.")
    for keyword in definition.search_terms:
        errors.extend(validate_keyword(keyword))
    return tuple(errors)
