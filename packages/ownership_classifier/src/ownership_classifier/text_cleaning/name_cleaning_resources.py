from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ..keywords.keyword import Keyword
from ..keywords.keyword_group import KeywordGroup


@dataclass(frozen=True, slots=True)
class NameCleaningResources:
    groups: Mapping[str, KeywordGroup] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", MappingProxyType(dict(self.groups)))

    @classmethod
    def empty(cls) -> "NameCleaningResources":
        return cls(groups={})

    @classmethod
    def from_default_json(cls) -> "NameCleaningResources":
        return cls.from_json(default_name_cleaning_path())

    @classmethod
    def from_json(cls, path: str | Path) -> "NameCleaningResources":
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("Name cleaning JSON must be a dictionary of groups.")

        groups: dict[str, KeywordGroup] = {}
        for group_name, raw_terms in payload.items():
            if not isinstance(raw_terms, list):
                raise ValueError(f"Name cleaning group {group_name!r} must be a list.")
            keywords = tuple(Keyword(value=_clean_keyword_value(term)) for term in raw_terms)
            groups[group_name] = KeywordGroup(name=str(group_name).strip(), keywords=keywords)
        return cls(groups=groups)

    def group(self, name: str) -> KeywordGroup:
        if name not in self.groups:
            raise KeyError(f"Unknown name cleaning group: {name}")
        return self.groups[name]


def default_name_cleaning_path() -> Path:
    return Path(files("ownership_classifier").joinpath("package_data", "default_name_cleaning.json"))


def _clean_keyword_value(value: object) -> str:
    return str(value or "").strip().strip("'").strip('"')
