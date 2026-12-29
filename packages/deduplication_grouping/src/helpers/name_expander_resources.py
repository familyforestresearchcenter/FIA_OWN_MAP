from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping, Pattern

_EXPAND_CACHE_LIMIT = 200_000


@dataclass(frozen=True, slots=True)
class NameExpanderResources:
    canonical_names: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    source_path: Path | None = None
    abbreviation_to_canonical: Mapping[str, str] = field(init=False)
    _compiled_patterns: tuple[tuple[Pattern[str], str, str], ...] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _expand_cache: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        normalized_canonical_names = {
            str(canonical_name).strip(): tuple(
                str(abbreviation).strip()
                for abbreviation in abbreviations
                if str(abbreviation).strip()
            )
            for canonical_name, abbreviations in dict(self.canonical_names).items()
            if str(canonical_name).strip()
        }
        abbreviation_to_canonical: dict[str, str] = {}
        compiled_patterns: list[tuple[Pattern[str], str, str]] = []
        for canonical_name, abbreviations in normalized_canonical_names.items():
            for abbreviation in abbreviations:
                abbreviation_to_canonical[abbreviation] = canonical_name
        for abbreviation, canonical_name in sorted(
            abbreviation_to_canonical.items(),
            key=lambda item: (-len(item[0]), item[0]),
        ):
            compiled_patterns.append((_compile_abbreviation_pattern(abbreviation), canonical_name, abbreviation.lower()))

        object.__setattr__(self, "canonical_names", MappingProxyType(normalized_canonical_names))
        object.__setattr__(self, "abbreviation_to_canonical", MappingProxyType(abbreviation_to_canonical))
        object.__setattr__(self, "_compiled_patterns", tuple(compiled_patterns))
        object.__setattr__(self, "_expand_cache", {})

    @classmethod
    def empty(cls) -> "NameExpanderResources":
        return cls(canonical_names={})

    @classmethod
    def from_default_json(cls) -> "NameExpanderResources":
        return cls.from_json(default_name_expander_path())

    @classmethod
    def from_json(cls, path: str | Path) -> "NameExpanderResources":
        source_path = Path(path)
        payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError(f"Name expander JSON at {source_path} must be an object.")

        raw_canonical_names = payload.get("canonical_names")
        if not isinstance(raw_canonical_names, dict):
            raise ValueError(f"Name expander JSON at {source_path} must contain canonical_names.")

        canonical_names: dict[str, tuple[str, ...]] = {}
        for canonical_name, raw_abbreviations in raw_canonical_names.items():
            if not isinstance(raw_abbreviations, list):
                raise ValueError(
                    f"Name expander entry for {canonical_name!r} must be a list of abbreviations."
                )
            canonical_names[str(canonical_name).strip()] = tuple(
                str(abbreviation).strip()
                for abbreviation in raw_abbreviations
                if str(abbreviation).strip()
            )

        return cls(canonical_names=canonical_names, source_path=source_path)

    def expand_text(self, text: str) -> str:
        source_text = str(text or "")
        cached = self._expand_cache.get(source_text)
        if cached is not None:
            return cached
        expanded_text = source_text
        for pattern, canonical_name, literal in self._compiled_patterns:
            # A pattern can only match if its literal is present; skip the regex when that is provably false.
            # Only for ASCII, where str.lower() agrees with the regex's IGNORECASE matching.
            if literal.isascii() and expanded_text.isascii() and literal not in expanded_text.lower():
                continue
            expanded_text = pattern.sub(canonical_name, expanded_text)
        if len(self._expand_cache) >= _EXPAND_CACHE_LIMIT:
            self._expand_cache.clear()
        self._expand_cache[source_text] = expanded_text
        return expanded_text

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        seen_abbreviations: dict[str, str] = {}
        for canonical_name, abbreviations in self.canonical_names.items():
            if not abbreviations:
                errors.append(f"{canonical_name!r} must define at least one abbreviation.")
            for abbreviation in abbreviations:
                prior = seen_abbreviations.get(abbreviation.casefold())
                if prior is not None and prior != canonical_name:
                    errors.append(
                        f"Abbreviation {abbreviation!r} is assigned to both {prior!r} and {canonical_name!r}."
                    )
                seen_abbreviations[abbreviation.casefold()] = canonical_name
        return tuple(errors)


def default_name_expander_path() -> Path:
    return Path(files("deduplication_grouping.src").joinpath("resources", "default_common_name_abbreviations.json"))


def _compile_abbreviation_pattern(abbreviation: str) -> Pattern[str]:
    escaped = re.escape(abbreviation)
    return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", flags=re.IGNORECASE)
