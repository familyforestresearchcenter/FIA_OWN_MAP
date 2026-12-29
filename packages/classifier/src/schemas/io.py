from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ClassificationRow:
    owner1: str | None
    owner2: str | None = None
    state: str | None = None
    county: str | None = None
    source_id: str | None = None
