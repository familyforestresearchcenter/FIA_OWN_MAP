from __future__ import annotations

from .canonical_keyword import CanonicalKeyword
from .keyword import Keyword
from .keyword_group import KeywordGroup


def validate_keyword(keyword: Keyword) -> tuple[str, ...]:
    if keyword.value.strip():
        return tuple()
    return ("Keyword value must not be blank.",)


def validate_group(group: KeywordGroup) -> tuple[str, ...]:
    errors: list[str] = []
    if not group.name.strip():
        errors.append("Keyword group name must not be blank.")
    if not group.keywords:
        errors.append(f"Keyword group {group.name!r} must include at least one keyword.")
    for keyword in group.keywords:
        errors.extend(validate_keyword(keyword))
    return tuple(errors)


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
