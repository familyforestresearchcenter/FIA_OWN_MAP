from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from .models import NameMatchInputRow


def _freeze_mapping(
    value: Mapping[str, tuple[int, ...]] | Mapping[str, tuple[str, ...]] | Mapping[str, str],
):
    return MappingProxyType(dict(value))


@dataclass(frozen=True, slots=True)
class MetaphoneCodeSet:
    cleaned_owner: str
    primary_codes: tuple[str, ...]
    secondary_codes: tuple[str, ...]
    all_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NameSeedLookup:
    name_to_seed_key: Mapping[str, str]
    seed_key_to_names: Mapping[str, tuple[str, ...]]
    metaphone_lookup_index: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name_to_seed_key", _freeze_mapping(self.name_to_seed_key))
        object.__setattr__(self, "seed_key_to_names", _freeze_mapping(self.seed_key_to_names))
        object.__setattr__(self, "metaphone_lookup_index", _freeze_mapping(self.metaphone_lookup_index))


@dataclass(frozen=True, slots=True)
class NameReductionPlan:
    raw_name_index: Mapping[str, tuple[int, ...]]
    cleaned_name_index: Mapping[str, tuple[int, ...]]
    canonical_name_index: Mapping[str, tuple[str, ...]]
    candidate_metaphone_index: Mapping[str, tuple[str, ...]]
    candidate_metaphone_representatives: Mapping[str, str]
    seed_lookup: NameSeedLookup
    skipped_raw_indices: tuple[int, ...] = ()
    unresolved_names: tuple[str, ...] = ()
    should_run_metaphone: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_name_index", _freeze_mapping(self.raw_name_index))
        object.__setattr__(self, "cleaned_name_index", _freeze_mapping(self.cleaned_name_index))
        object.__setattr__(self, "canonical_name_index", _freeze_mapping(self.canonical_name_index))
        object.__setattr__(self, "candidate_metaphone_index", _freeze_mapping(self.candidate_metaphone_index))
        object.__setattr__(
            self,
            "candidate_metaphone_representatives",
            _freeze_mapping(self.candidate_metaphone_representatives),
        )

        cleaned_names = set(self.cleaned_name_index)
        seeded_names = set(self.seed_lookup.name_to_seed_key)
        if cleaned_names != seeded_names:
            missing = sorted(cleaned_names - seeded_names)
            extra = sorted(seeded_names - cleaned_names)
            raise ValueError(
                f"Seed lookup coverage mismatch. Missing={missing!r} Extra={extra!r}"
            )


@dataclass(frozen=True, slots=True)
class FamilyAddressBatchPlan:
    household_seed_key: str
    contact_address: str
    source_ids: tuple[str, ...]
    # Name reduction runs in the workers, so the plan carries only the grouped rows.
    rows: tuple[NameMatchInputRow, ...]
