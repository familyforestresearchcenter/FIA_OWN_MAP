from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .reduction_models import FamilyAddressBatchPlan


@dataclass(frozen=True, slots=True)
class NameMatchInputRow:
    source_id: str
    owncd: int | None
    owner1: str | None = None
    owner2: str | None = None
    cleaned_owner: str = ""
    combined_address: str = ""
    is_junior: bool = False
    is_unavailable: bool = False


@dataclass(frozen=True, slots=True)
class NameMatchColumns:
    """Column-oriented NameMatchInputRow: entry i of every sequence describes the same parcel.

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

    def take(self, indices: Iterable[int]) -> "NameMatchColumns":
        positions = tuple(indices)
        return NameMatchColumns(
            source_id=[self.source_id[i] for i in positions],
            owncd=[self.owncd[i] for i in positions],
            owner1=[self.owner1[i] for i in positions],
            owner2=[self.owner2[i] for i in positions],
            cleaned_owner=[self.cleaned_owner[i] for i in positions],
            combined_address=[self.combined_address[i] for i in positions],
            is_junior=[self.is_junior[i] for i in positions],
            is_unavailable=[self.is_unavailable[i] for i in positions],
        )

    def to_rows(self) -> tuple[NameMatchInputRow, ...]:
        return tuple(
            NameMatchInputRow(*values)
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
class FederalOwnershipMatcherPlan(OwnershipClassMatcherPlan):
    owncd: int = 25
    block_name: str = "federal"


@dataclass(frozen=True, slots=True)
class StateOwnershipMatcherPlan(OwnershipClassMatcherPlan):
    owncd: int = 31
    block_name: str = "state"


@dataclass(frozen=True, slots=True)
class LocalOwnershipMatcherPlan(OwnershipClassMatcherPlan):
    owncd: int = 32
    block_name: str = "local"


@dataclass(frozen=True, slots=True)
class CorporateOwnershipMatcherPlan(OwnershipClassMatcherPlan):
    owncd: int = 41
    block_name: str = "corporate"


@dataclass(frozen=True, slots=True)
class ConservationOwnershipMatcherPlan(OwnershipClassMatcherPlan):
    owncd: int = 42
    block_name: str = "conservation"


@dataclass(frozen=True, slots=True)
class NonprofitOwnershipMatcherPlan(OwnershipClassMatcherPlan):
    owncd: int = 43
    block_name: str = "nonprofit"


@dataclass(frozen=True, slots=True)
class FamilyOwnershipMatcherPlan(OwnershipClassMatcherPlan):
    owncd: int = 45
    block_name: str = "family"
    disambiguate_by_address: bool = True
    preserve_junior_flag: bool = True


@dataclass(frozen=True, slots=True)
class UnavailableOwnershipMatcherPlan(OwnershipClassMatcherPlan):
    owncd: int = -99
    block_name: str = "unavailable"
    assign_singletons_directly: bool = True


@dataclass(frozen=True, slots=True)
class OwnershipMatchBlock:
    plan: OwnershipClassMatcherPlan
    rows: tuple[NameMatchInputRow, ...]


@dataclass(frozen=True, slots=True)
class NameMatchingPlan:
    blocks: tuple[OwnershipMatchBlock, ...]
    family_address_batches: tuple[FamilyAddressBatchPlan, ...] = ()
    unlabeled_rows: tuple[NameMatchInputRow, ...] = ()
    has_class_labels: bool = True


@dataclass(frozen=True, slots=True)
class NameMatchAssignment:
    source_id: str
    ownership_id: str
    ownership_seed_key: str
    owncd: int | None = None
    block_name: str | None = None
    household_id: str | None = None
    household_seed_key: str | None = None


@dataclass(frozen=True, slots=True)
class NameMatchColumnsResult:
    """Per-parcel match output, aligned with the NameMatchColumns it was computed from."""

    ownership_id: list[str]
    ownership_seed_key: list[str]
    household_id: list[str | None]
    household_seed_key: list[str | None]
    used_parallelism: bool
    worker_count: int


@dataclass(frozen=True, slots=True)
class NameMatchingRunResult:
    assignments: tuple[NameMatchAssignment, ...]
    plan: NameMatchingPlan
    used_parallelism: bool
    worker_count: int
