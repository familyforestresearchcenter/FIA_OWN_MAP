from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .canonical_keyword import CanonicalKeyword
from .keyword_group import KeywordGroup
from .keyword_loader import default_keywords_path, load_keyword_json
from .keyword_matcher import CompiledKeywordMatcher, normalize_search_text
from .keyword_search_hit import KeywordSearchHit
from .keyword_validation import validate_definition, validate_group


@dataclass(frozen=True, slots=True)
class ClassificationKeywordResources:
    groups: Mapping[str, KeywordGroup] = field(default_factory=dict)
    keyword_definitions: Mapping[str, CanonicalKeyword] = field(default_factory=dict)
    source_path: Path | None = None
    _search_matchers: tuple[CompiledKeywordMatcher, ...] = field(init=False, repr=False, compare=False)
    _group_matchers: Mapping[str, tuple[CompiledKeywordMatcher, ...]] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", MappingProxyType(dict(self.groups)))
        object.__setattr__(self, "keyword_definitions", MappingProxyType(dict(self.keyword_definitions)))
        search_matchers = tuple(
            CompiledKeywordMatcher.from_definition(definition, keyword)
            for definition in self.keyword_definitions.values()
            for keyword in definition.search_terms
        )
        group_matchers = {
            group_name: tuple(
                CompiledKeywordMatcher.from_group_keyword(group_name, keyword)
                for keyword in group.keywords
            )
            for group_name, group in self.groups.items()
        }
        object.__setattr__(self, "_search_matchers", search_matchers)
        object.__setattr__(self, "_group_matchers", MappingProxyType(group_matchers))

    @classmethod
    def empty(cls) -> "ClassificationKeywordResources":
        return cls(groups={})

    @classmethod
    def from_default_json(cls) -> "ClassificationKeywordResources":
        return cls.from_json(default_keywords_path())

    @classmethod
    def from_json(cls, path: str | Path) -> "ClassificationKeywordResources":
        groups, definitions = load_keyword_json(path)
        return cls(groups=groups, keyword_definitions=definitions, source_path=Path(path))

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        for definition in self.keyword_definitions.values():
            errors.extend(validate_definition(definition))
        for group in self.groups.values():
            errors.extend(validate_group(group))
        return tuple(errors)

    def validate_required_groups(self, required_groups: tuple[str, ...]) -> tuple[str, ...]:
        missing = [group_name for group_name in required_groups if group_name not in self.groups]
        return tuple(f"Missing required keyword group: {group_name}" for group_name in missing)

    def group(self, name: str) -> KeywordGroup:
        if name not in self.groups:
            raise KeyError(f"Unknown keyword group: {name}")
        return self.groups[name]

    def group_matches_text(self, name: str, text: str) -> bool:
        return bool(self.matched_group_terms(name, text))

    def matched_group_terms(self, name: str, text: str) -> tuple[str, ...]:
        self.group(name)
        normalized_text = normalize_search_text(text)
        return tuple(
            matcher.matched_term
            for matcher in self._group_matchers.get(name, ())
            if matcher.matches(normalized_text)
        )

    def hard_match_names(self, texts: tuple[str, ...]) -> tuple[str, ...]:
        names: list[str] = []
        for text in texts:
            for hit in self.search_hits(text):
                if hit.matched_term_is_hard_match and hit.canonical_name not in names:
                    names.append(hit.canonical_name)
        return tuple(names)

    def hard_match_definitions(self, texts: tuple[str, ...]) -> tuple[CanonicalKeyword, ...]:
        names = self.hard_match_names(texts)
        return tuple(self.keyword_definitions[name] for name in names)

    def search_hits(self, text: str) -> tuple[KeywordSearchHit, ...]:
        normalized_text = normalize_search_text(text)
        return tuple(
            matcher.to_hit()
            for matcher in self._search_matchers
            if matcher.matches(normalized_text)
        )
