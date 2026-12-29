from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True, slots=True)
class KnownEntityDefinition:
    canonical_name: str
    owncd: int
    search_terms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class KnownEntityResources:
    definitions: Mapping[str, KnownEntityDefinition] = field(default_factory=dict)
    source_path: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "definitions", MappingProxyType(dict(self.definitions)))

    @classmethod
    def empty(cls) -> "KnownEntityResources":
        return cls(definitions={})

    @classmethod
    def from_default_json(cls) -> "KnownEntityResources":
        return cls.from_json(default_known_entities_path())

    @classmethod
    def from_json(cls, path: str | Path) -> "KnownEntityResources":
        source_path = Path(path)
        payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError(f"Known entity JSON at {source_path} must be an object.")

        raw_entities = payload.get("canonical_entities")
        if not isinstance(raw_entities, dict):
            raise ValueError(f"Known entity JSON at {source_path} must contain canonical_entities.")

        definitions: dict[str, KnownEntityDefinition] = {}
        for canonical_name, raw_definition in raw_entities.items():
            if not isinstance(raw_definition, dict):
                raise ValueError(f"Known entity definition for {canonical_name!r} must be an object.")
            if "owncd" not in raw_definition:
                raise ValueError(f"Known entity definition for {canonical_name!r} is missing owncd.")
            if "search_terms" not in raw_definition:
                raise ValueError(f"Known entity definition for {canonical_name!r} is missing search_terms.")

            raw_search_terms = raw_definition["search_terms"]
            if not isinstance(raw_search_terms, list):
                raise ValueError(f"Known entity search_terms for {canonical_name!r} must be a list.")

            canonical_name = str(canonical_name).strip()
            search_terms = tuple(
                str(search_term).strip()
                for search_term in raw_search_terms
                if str(search_term).strip()
            )
            definitions[canonical_name] = KnownEntityDefinition(
                canonical_name=canonical_name,
                owncd=int(raw_definition["owncd"]),
                search_terms=search_terms,
            )

        return cls(definitions=definitions, source_path=source_path)

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        for definition in self.definitions.values():
            if not definition.search_terms:
                errors.append(f"{definition.canonical_name!r} must define at least one search term.")
        return tuple(errors)

    def definitions_for_owncd(self, owncd: int) -> tuple[KnownEntityDefinition, ...]:
        matches: list[KnownEntityDefinition] = []
        for definition in self.definitions.values():
            if definition.owncd == owncd:
                matches.append(definition)
        return tuple(matches)


def default_known_entities_path() -> Path:
    return Path(files("deduplication_grouping.src").joinpath("resources", "default_known_entities.json"))
