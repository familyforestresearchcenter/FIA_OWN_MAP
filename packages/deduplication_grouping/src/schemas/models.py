from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType


def _freeze_mapping(value: Mapping):
    return MappingProxyType(dict(value))


@dataclass(frozen=True, slots=True)
class MetaphoneCodeSet:
    cleaned_owner: str
    primary_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NameSeedLookup:
    name_to_seed_key: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name_to_seed_key", _freeze_mapping(self.name_to_seed_key))


@dataclass(frozen=True, slots=True)
class NameReductionPlan:
    cleaned_name_index: Mapping[str, tuple[int, ...]]
    seed_lookup: NameSeedLookup

    def __post_init__(self) -> None:
        object.__setattr__(self, "cleaned_name_index", _freeze_mapping(self.cleaned_name_index))

        cleaned_names = set(self.cleaned_name_index)
        seeded_names = set(self.seed_lookup.name_to_seed_key)
        if cleaned_names != seeded_names:
            missing = sorted(cleaned_names - seeded_names)
            extra = sorted(seeded_names - cleaned_names)
            raise ValueError(
                f"Seed lookup coverage mismatch. Missing={missing!r} Extra={extra!r}"
            )


@dataclass(frozen=True, slots=True)
class GroupingInputRow:
    source_id: str
    owncd: int | None
    owner1: str | None = None
    owner2: str | None = None
    cleaned_owner: str = ""
    combined_address: str = ""
    is_junior: bool = False
    is_unavailable: bool = False


@dataclass(frozen=True, slots=True)
class GroupingColumns:
    """Column-oriented GroupingInputRow: entry i of every sequence describes the same parcel.

    Lets the caller hand over a whole state without building one Python object per parcel;
    row objects are only built for the small slices a worker is processing.
    """

    source_id: Sequence[str]
    owncd: Sequence[int | None]
    owner1: Sequence[str | None]
    owner2: Sequence[str | None]
    cleaned_owner: Sequence[str]
    combined_address: Sequence[str]
    is_junior: Sequence[bool]
    is_unavailable: Sequence[bool]

    def __len__(self) -> int:
        return len(self.source_id)

    def take(self, indices: Iterable[int]) -> "GroupingColumns":
        positions = tuple(indices)
        return GroupingColumns(
            source_id=[self.source_id[i] for i in positions],
            owncd=[self.owncd[i] for i in positions],
            owner1=[self.owner1[i] for i in positions],
            owner2=[self.owner2[i] for i in positions],
            cleaned_owner=[self.cleaned_owner[i] for i in positions],
            combined_address=[self.combined_address[i] for i in positions],
            is_junior=[self.is_junior[i] for i in positions],
            is_unavailable=[self.is_unavailable[i] for i in positions],
        )

    def to_rows(self) -> tuple[GroupingInputRow, ...]:
        return tuple(
            GroupingInputRow(*values)
            for values in zip(
                self.source_id,
                self.owncd,
                self.owner1,
                self.owner2,
                self.cleaned_owner,
                self.combined_address,
                self.is_junior,
                self.is_unavailable,
            )
        )


@dataclass(frozen=True, slots=True)
class OwnershipClassMatcherPlan:
    owncd: int
    block_name: str
    assign_singletons_directly: bool = False
    disambiguate_by_address: bool = False
    preserve_junior_flag: bool = False


@dataclass(frozen=True, slots=True)
class FamilyAddressBatchPlan:
    household_seed_key: str
    contact_address: str
    source_ids: tuple[str, ...]
    # Name reduction runs in the workers, so the plan carries only the grouped rows.
    rows: tuple[GroupingInputRow, ...]


@dataclass(frozen=True, slots=True)
class GroupingColumnsResult:
    """Per-parcel match output, aligned with the GroupingColumns it was computed from."""

    ownership_id: list[str]
    ownership_seed_key: list[str]
    household_id: list[str | None]
    household_seed_key: list[str | None]
    used_parallelism: bool
    worker_count: int
