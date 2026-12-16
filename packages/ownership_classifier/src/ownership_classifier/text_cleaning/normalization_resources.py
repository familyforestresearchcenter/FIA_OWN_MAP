from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import csv


@dataclass(frozen=True, slots=True)
class NormalizationResources:
    replacements: Mapping[str, str] = field(default_factory=dict)
    source_path: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "replacements", MappingProxyType(dict(self.replacements)))

    @classmethod
    def empty(cls) -> "NormalizationResources":
        return cls(replacements={})

    @classmethod
    def from_default_csv(cls) -> "NormalizationResources":
        return cls.from_csv(default_abbreviations_path())

    @classmethod
    def from_csv(cls, path: str | Path) -> "NormalizationResources":
        source_path = Path(path)
        replacements: dict[str, str] = {}
        with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                pattern = (row.get("pattern") or "").strip()
                replacement = (row.get("replacement") or "").strip()
                if pattern:
                    replacements[pattern] = replacement
        return cls(replacements=replacements, source_path=source_path)

    def validate(self) -> tuple[str, ...]:
        return tuple()


def default_abbreviations_path() -> Path:
    return Path(
        files("ownership_classifier").joinpath(
            "package_data",
            "default_common_name_abbreviations.csv",
        )
    )
