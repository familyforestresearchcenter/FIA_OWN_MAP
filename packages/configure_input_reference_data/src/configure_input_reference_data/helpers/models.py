from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ResolvedAsset:
    dataset_key: str
    category: str
    description: str
    requested_year: int | None
    source_version: str
    filename: str
    url: str
    source_url: str
    relative_path: str
    file_format: str
    notes: tuple[str, ...] = ()
    manual_download: bool = False


@dataclass(frozen=True, slots=True)
class ReferenceBundle:
    year: int
    assets: tuple[ResolvedAsset, ...]
