from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping, Pattern

from ..core.models import CanonicalKeyword, Keyword, KeywordGroup, KeywordSearchHit


@dataclass(frozen=True, slots=True)
class ClassificationKeywordResources:
    groups: Mapping[str, KeywordGroup] = field(default_factory=dict)
    keyword_definitions: Mapping[str, CanonicalKeyword] = field(default_factory=dict)
    source_path: Path | None = None
    _search_matchers: tuple["_CompiledKeywordMatcher", ...] = field(init=False, repr=False, compare=False)
    _group_matchers: Mapping[str, tuple["_CompiledKeywordMatcher", ...]] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", MappingProxyType(dict(self.groups)))
        object.__setattr__(self, "keyword_definitions", MappingProxyType(dict(self.keyword_definitions)))
        search_matchers: list[_CompiledKeywordMatcher] = []
        group_matchers: dict[str, list[_CompiledKeywordMatcher]] = {
            group_name: [
                _CompiledKeywordMatcher.from_group_keyword(group_name, keyword)
                for keyword in group.keywords
            ]
            for group_name, group in self.groups.items()
        }

        for definition in self.keyword_definitions.values():
            for keyword in definition.search_terms:
                matcher = _CompiledKeywordMatcher.from_definition(definition, keyword)
                search_matchers.append(matcher)

        object.__setattr__(self, "_search_matchers", tuple(search_matchers))
        object.__setattr__(
            self,
            "_group_matchers",
            MappingProxyType(
                {
                    group_name: tuple(matchers)
                    for group_name, matchers in group_matchers.items()
                }
            ),
        )

    @classmethod
    def empty(cls) -> "ClassificationKeywordResources":
        return cls(groups={})

    @classmethod
    def from_default_json(cls) -> "ClassificationKeywordResources":
        return cls.from_json(default_keywords_path())

    @classmethod
    def from_json(cls, path: str | Path) -> "ClassificationKeywordResources":
        source_path = Path(path)
        payload = json.loads(_strip_json_line_comments(source_path.read_text(encoding="utf-8-sig")))

        if not isinstance(payload, dict):
            raise ValueError(f"Keyword JSON at {source_path} must be a dictionary of canonical names.")

        grouped: dict[str, dict[str, object]] = {}
        definitions: dict[str, CanonicalKeyword] = {}

        for canonical_name, raw_definition in payload.items():
            if not isinstance(raw_definition, dict):
                raise ValueError(f"Keyword definition for {canonical_name!r} must be an object.")

            group_name = str(raw_definition.get("keyword_group") or "").strip()
            if not group_name:
                raise ValueError(f"Keyword definition for {canonical_name!r} is missing keyword_group.")
            if "OWNCD" not in raw_definition:
                raise ValueError(f"Keyword definition for {canonical_name!r} is missing OWNCD.")
            if "unique_owner" not in raw_definition:
                raise ValueError(f"Keyword definition for {canonical_name!r} is missing unique_owner.")

            default_hard_match = _parse_bool(raw_definition.get("hard_match"))
            owncd = _parse_owncd(raw_definition.get("OWNCD"))
            unique_owner = _parse_bool(raw_definition.get("unique_owner"))
            search_terms = tuple(
                _parse_search_terms(
                    raw_definition.get("search_terms"),
                    default_hard_match=default_hard_match,
                )
            )
            definition = CanonicalKeyword(
                name=str(canonical_name).strip(),
                keyword_group=group_name,
                owncd=owncd,
                unique_owner=unique_owner,
                search_terms=search_terms,
            )
            validation_errors = _validate_definition(definition)
            if validation_errors:
                raise ValueError(f"Invalid keyword definition for {canonical_name!r}: {validation_errors}")

            entry = grouped.setdefault(
                group_name,
                {
                    "keywords": [],
                },
            )

            entry["keywords"].extend(search_terms)
            definitions[canonical_name] = definition

        groups = {
            name: KeywordGroup(
                name=name,
                keywords=tuple(values["keywords"]),
            )
            for name, values in grouped.items()
        }
        return cls(
            groups=groups,
            keyword_definitions=definitions,
            source_path=source_path,
        )

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        for definition in self.keyword_definitions.values():
            errors.extend(_validate_definition(definition))
        for group in self.groups.values():
            errors.extend(_validate_group(group))
        return tuple(errors)

    def validate_required_groups(self, required_groups: tuple[str, ...]) -> tuple[str, ...]:
        missing = [group_name for group_name in required_groups if group_name not in self.groups]
        return tuple(f"Missing required keyword group: {group_name}" for group_name in missing)

    def group(self, name: str) -> KeywordGroup:
        if name not in self.groups:
            raise KeyError(f"Unknown keyword group: {name}")
        return self.groups[name]

    def has_group(self, name: str) -> bool:
        return name in self.groups

    def group_matches_text(self, name: str, text: str) -> bool:
        return bool(self.matched_group_terms(name, text))

    def matched_group_terms(self, name: str, text: str) -> tuple[str, ...]:
        self.group(name)
        normalized_text = _normalize_search_text(text)
        return tuple(
            matcher.matched_term
            for matcher in self._group_matchers.get(name, ())
            if matcher.matches(normalized_text)
        )

    def group_matches_any(self, name: str, texts: tuple[str, ...]) -> bool:
        return any(self.group_matches_text(name, text) for text in texts)

    def group_match_mask(self, name: str, df, columns: tuple[str, ...] | None = None):
        import pandas as pd

        selected_columns = _resolve_columns(df, columns or ("OWN1", "OWN2"), name)
        mask = pd.Series(False, index=df.index)

        def matches_group(value: object) -> bool:
            return self.group_matches_text(name, str(value))

        for column in selected_columns:
            column_mask = df[column].fillna("").map(matches_group)
            mask = mask | column_mask
        return mask

    def extend_group(self, name: str, keywords: tuple[Keyword, ...]) -> KeywordGroup:
        group = self.group(name)
        return KeywordGroup(name=group.name, keywords=group.keywords + keywords)

    def hard_match_names(self, texts: tuple[str, ...]) -> tuple[str, ...]:
        return self._unique_canonical_names_from_hits(
            hit
            for text in texts
            for hit in self.search_hits(text)
            if hit.matched_term_is_hard_match
        )

    def hard_match_definitions(self, texts: tuple[str, ...]) -> tuple[CanonicalKeyword, ...]:
        names = self.hard_match_names(texts)
        return tuple(self.keyword_definitions[name] for name in names)

    def search_hits(self, text: str) -> tuple[KeywordSearchHit, ...]:
        normalized_text = _normalize_search_text(text)
        return tuple(
            matcher.to_hit()
            for matcher in self._search_matchers
            if matcher.matches(normalized_text)
        )

    @staticmethod
    def _unique_canonical_names_from_hits(hits) -> tuple[str, ...]:
        names: list[str] = []
        for hit in hits:
            if hit.canonical_name not in names:
                names.append(hit.canonical_name)
        return tuple(names)


@dataclass(frozen=True, slots=True)
class _CompiledKeywordMatcher:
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
    ) -> "_CompiledKeywordMatcher":
        return cls(
            canonical_name=definition.name,
            keyword_group=definition.keyword_group,
            owncd=definition.owncd,
            unique_owner=definition.unique_owner,
            matched_term=keyword.value,
            matched_term_is_acronym=keyword.acronym,
            matched_term_is_hard_match=keyword.hard_match,
            pattern=_compile_keyword_pattern(keyword),
        )

    @classmethod
    def from_group_keyword(
        cls,
        group_name: str,
        keyword: Keyword,
    ) -> "_CompiledKeywordMatcher":
        return cls(
            canonical_name="",
            keyword_group=group_name,
            owncd=None,
            unique_owner=False,
            matched_term=keyword.value,
            matched_term_is_acronym=keyword.acronym,
            matched_term_is_hard_match=keyword.hard_match,
            pattern=_compile_keyword_pattern(keyword),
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


def default_keywords_path() -> Path:
    return Path(files("ownership_classifier").joinpath("package_data", "default_keywords.json"))


def _parse_owncd(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return int(value)


def _parse_search_terms(value: object, *, default_hard_match: bool) -> list[Keyword]:
    if isinstance(value, dict):
        return _parse_keyed_search_terms(value)
    if not isinstance(value, list):
        raise ValueError(f"search_terms must be a list or object; got {type(value).__name__}")

    keywords: list[Keyword] = []
    for item in value:
        if isinstance(item, str):
            keywords.append(Keyword(value=_clean_keyword_value(item), hard_match=default_hard_match))
            continue
        if isinstance(item, dict):
            keywords.append(
                Keyword(
                    value=_clean_keyword_value(item.get("value")),
                    acronym=_parse_bool(item.get("acronym")),
                    hard_match=_parse_bool(item.get("hard_match")) if "hard_match" in item else default_hard_match,
                )
            )
            continue
        raise ValueError(f"Unsupported search term entry: {item!r}")
    return keywords


def _parse_keyed_search_terms(value: Mapping[object, object]) -> list[Keyword]:
    keywords: list[Keyword] = []
    for term, metadata in value.items():
        if not isinstance(metadata, dict):
            raise ValueError(f"Search term metadata for {term!r} must be an object.")
        if "acronym" not in metadata:
            raise ValueError(f"Search term metadata for {term!r} is missing acronym.")
        if "hard_match" not in metadata:
            raise ValueError(f"Search term metadata for {term!r} is missing hard_match.")
        keywords.append(
            Keyword(
                value=_clean_keyword_value(term),
                acronym=_parse_bool(metadata.get("acronym")),
                hard_match=_parse_bool(metadata.get("hard_match")),
            )
        )
    return keywords


def _parse_bool(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _strip_json_line_comments(raw_text: str) -> str:
    return "\n".join(
        line
        for line in raw_text.splitlines()
        if not line.lstrip().startswith("//")
    )


def _clean_keyword_value(value: object) -> str:
    return str(value or "").strip().strip("'").strip('"')


def _validate_keyword(keyword: Keyword) -> tuple[str, ...]:
    if keyword.value.strip():
        return tuple()
    return ("Keyword value must not be blank.",)


def _validate_group(group: KeywordGroup) -> tuple[str, ...]:
    errors: list[str] = []
    if not group.name.strip():
        errors.append("Keyword group name must not be blank.")
    if not group.keywords:
        errors.append(f"Keyword group {group.name!r} must include at least one keyword.")
    for keyword in group.keywords:
        errors.extend(_validate_keyword(keyword))
    return tuple(errors)


def _validate_definition(definition: CanonicalKeyword) -> tuple[str, ...]:
    errors: list[str] = []
    if not definition.name.strip():
        errors.append("Canonical keyword name must not be blank.")
    if not definition.keyword_group.strip():
        errors.append(f"Canonical keyword {definition.name!r} must declare keyword_group.")
    if not definition.search_terms:
        errors.append(f"Canonical keyword {definition.name!r} must include at least one search term.")
    for keyword in definition.search_terms:
        errors.extend(_validate_keyword(keyword))
    return tuple(errors)


def _resolve_columns(df, columns: tuple[str, ...], name: str) -> tuple[str, ...]:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for keyword group {name}: {missing}")
    return tuple(columns)


def _keyword_matches_text(keyword: Keyword, text: str) -> bool:
    return bool(_compile_keyword_pattern(keyword).search(_normalize_search_text(text)))


def _normalize_search_text(text: object) -> str:
    return " ".join(str(text).upper().split())


def _compile_keyword_pattern(keyword: Keyword) -> Pattern[str]:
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
