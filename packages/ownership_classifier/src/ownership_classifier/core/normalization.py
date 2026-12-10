from __future__ import annotations

from dataclasses import dataclass
import re

from ..schemas.io import ClassificationRow


_UNAVAILABLE_OWNER_VALUES = {
    "",
    "AVAILABLE NOT",
    "N A",
    "NAN",
    "NO OWNER",
    "NONE",
    "NOT AVAILABLE",
    "NOT AVAILABLE FROM THE COUNTY",
    "NULL",
    "OWNER UNKNOWN",
    "UNAVAILABLE",
    "UNKNOWN",
}


@dataclass(frozen=True, slots=True)
class NormalizedOwnershipRow:
    owner1: str
    owner2: str
    combined_text: str


@dataclass(slots=True)
class OwnershipNormalizer:
    def coerce_text(self, text: object) -> str:
        if text is None:
            return ""
        if text != text:
            return ""
        return str(text)

    def canonicalize_owner_text(self, text: object) -> str:
        coerced = self.coerce_text(text)
        return " ".join(re.sub(r"[^A-Z0-9]+", " ", coerced.upper()).split())

    def is_unavailable_owner_text(self, text: object) -> bool:
        return self.canonicalize_owner_text(text) in _UNAVAILABLE_OWNER_VALUES

    def normalize_text(self, text: object, replacements: dict[str, str] | None = None) -> str:
        if self.is_unavailable_owner_text(text):
            return ""
        normalized = " ".join(self.coerce_text(text).upper().split())
        for source, target in (replacements or {}).items():
            normalized = normalized.replace(source.upper(), target.upper())
        return normalized.strip()

    def normalize_row(self, row: ClassificationRow, resources) -> NormalizedOwnershipRow:
        owner1 = self.normalize_text(row.owner1, dict(resources.replacements))
        owner2 = self.normalize_text(row.owner2 or "", dict(resources.replacements))
        combined = " ".join(part for part in (owner1, owner2) if part).strip()
        return NormalizedOwnershipRow(owner1=owner1, owner2=owner2, combined_text=combined)
