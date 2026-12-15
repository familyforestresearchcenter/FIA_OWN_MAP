from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping, Pattern


_STATE_GOVERNMENT_CONTEXT_TERMS = (
    "AUTHORITY",
    "COLLEGE",
    "COMMISSION",
    "DEPARTMENT",
    "DEPT",
    "DOT",
    "FISH",
    "FORESTRY",
    "GAME",
    "HIGHWAY",
    "HIGHWAYS",
    "HWY",
    "PARK",
    "PARKS",
    "PATROL",
    "TPKE",
    "TOLLWAY",
    "TRANSIT",
    "TURNPIKE",
    "UNIVERSITY",
    "WILDLIFE",
)


@dataclass(frozen=True, slots=True)
class StateReference:
    full_name: str
    abbreviation: str | None = None
    allow_abbreviation: bool = False


@dataclass(frozen=True, slots=True)
class StateReferenceSignal:
    source_text: str
    matched_states: tuple[str, ...] = ()
    contains_state_reference: bool = False
    contains_state_full_name: bool = False
    contains_state_abbreviation: bool = False
    contains_state_government_context: bool = False
    exact_state_name_only: bool = False

    def to_feature_dict(self) -> dict[str, bool]:
        return {
            "contains_state_fixture": self.contains_state_reference,
            "contains_state_full_name": self.contains_state_full_name,
            "contains_state_abbreviation": self.contains_state_abbreviation,
            "contains_state_government_context": self.contains_state_government_context,
            "has_exact_state_name_only": self.exact_state_name_only,
        }


@dataclass(frozen=True, slots=True)
class StateReferenceResources:
    fixtures: Mapping[str, StateReference] = field(default_factory=dict)
    _full_name_patterns: Mapping[str, Pattern[str]] = field(init=False, repr=False, compare=False)
    _abbreviation_patterns: Mapping[str, Pattern[str]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        fixtures = {name: fixture for name, fixture in self.fixtures.items()}
        object.__setattr__(self, "fixtures", MappingProxyType(fixtures))
        object.__setattr__(
            self,
            "_full_name_patterns",
            MappingProxyType(
                {
                    name: re.compile(rf"\b{re.escape(_normalize_state_text(fixture.full_name))}\b")
                    for name, fixture in fixtures.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "_abbreviation_patterns",
            MappingProxyType(
                {
                    name: re.compile(rf"\b{re.escape(fixture.abbreviation or '')}\b")
                    for name, fixture in fixtures.items()
                    if fixture.abbreviation
                }
            ),
        )

    @classmethod
    def empty(cls) -> "StateReferenceResources":
        return cls(fixtures={})

    @classmethod
    def from_default_json(cls) -> "StateReferenceResources":
        return cls.from_json(default_state_references_path())

    @classmethod
    def from_json(cls, path: str | Path) -> "StateReferenceResources":
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("State reference JSON must be a dictionary keyed by state name.")

        fixtures: dict[str, StateReference] = {}
        for raw_name, raw_value in payload.items():
            if not isinstance(raw_value, dict):
                raise ValueError(f"State reference for {raw_name!r} must be an object.")
            full_name = str(raw_name).strip().upper()
            abbreviation = str(raw_value.get("abbreviation") or "").strip().upper() or None
            allow_abbreviation = bool(raw_value.get("allow_abbreviation"))
            fixtures[full_name] = StateReference(
                full_name=full_name,
                abbreviation=abbreviation,
                allow_abbreviation=allow_abbreviation,
            )
        return cls(fixtures=fixtures)

    def analyze(self, text: str) -> StateReferenceSignal:
        normalized_text = _normalize_state_text(text)
        if not normalized_text:
            return StateReferenceSignal(source_text="")

        matched_full_names = tuple(
            name
            for name, pattern in self._full_name_patterns.items()
            if pattern.search(normalized_text)
        )
        matched_abbreviations = tuple(
            name
            for name, fixture in self.fixtures.items()
            if fixture.allow_abbreviation
            and fixture.abbreviation
            and self._abbreviation_patterns[name].search(normalized_text)
            and _has_government_context(normalized_text)
        )
        matched_states_list: list[str] = []
        for state_name in [*matched_full_names, *matched_abbreviations]:
            if state_name not in matched_states_list:
                matched_states_list.append(state_name)
        matched_states = tuple(matched_states_list)
        exact_state_name_only = any(
            _is_exact_state_name_only(normalized_text, self.fixtures[state_name].full_name)
            for state_name in matched_full_names
        )
        contains_state_government_context = (
            exact_state_name_only
            or (
                bool(matched_states)
                and _has_government_context(normalized_text)
            )
        )
        return StateReferenceSignal(
            source_text=normalized_text,
            matched_states=matched_states,
            contains_state_reference=bool(matched_states),
            contains_state_full_name=bool(matched_full_names),
            contains_state_abbreviation=bool(matched_abbreviations),
            contains_state_government_context=contains_state_government_context,
            exact_state_name_only=exact_state_name_only,
        )


@lru_cache(maxsize=1)
def default_state_reference_resources() -> StateReferenceResources:
    return StateReferenceResources.from_default_json()


def default_state_references_path() -> Path:
    return Path(files("ownership_classifier").joinpath("package_data", "default_state_references.json"))


def _normalize_state_text(text: str) -> str:
    return " ".join(re.sub(r"[^A-Z0-9]+", " ", text.upper()).split())


def _has_government_context(normalized_text: str) -> bool:
    return any(
        re.search(rf"\b{re.escape(term)}\b", normalized_text)
        for term in _STATE_GOVERNMENT_CONTEXT_TERMS
    )


def _is_exact_state_name_only(normalized_text: str, state_name: str) -> bool:
    state_tokens = state_name.split()
    if len(state_tokens) == 1:
        # Single-word states (WASHINGTON, MAINE) are common surnames; "WASHINGTON, J" is a person.
        return normalized_text.split() == state_tokens
    significant_tokens = [token for token in normalized_text.split() if len(token) > 1]
    return significant_tokens == state_tokens
