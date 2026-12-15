from __future__ import annotations

from dataclasses import fields
from dataclasses import dataclass, field
import re


_INCORPORATED_SIGNAL_PATTERN = re.compile(
    r"\b(?:LLC|L\.?\s*L\.?\s*C\.?|INC|INCORPORATED|LTD|LIMITED|LP|L\.?\s*P\.?|CORP|CORPORATION)\b",
    flags=re.IGNORECASE,
)
_ESTATE_SIGNAL_PATTERN = re.compile(
    r"\b(?:ESTATE OF|EST OF|EST|LIFE ESTATE|LIFE ESTATES)\b",
    flags=re.IGNORECASE,
)
_PLAIN_ESTATE_SIGNAL_PATTERN = re.compile(
    r"\bESTATE\b",
    flags=re.IGNORECASE,
)
_NON_PLAIN_ESTATE_PATTERN = re.compile(
    r"\b(?:ESTATE OF|EST OF|LIFE ESTATE|LIFE ESTATES|REAL EST(?:ATE)?)\b",
    flags=re.IGNORECASE,
)
_REAL_ESTATE_PATTERN = re.compile(
    r"\bREAL EST(?:ATE)?\b",
    flags=re.IGNORECASE,
)
_STREET_SUFFIX_PATTERN = re.compile(
    r"\b(?:STREET|ST|ROAD|RD|DRIVE|DR|AVENUE|AVE|LANE|LN|HIGHWAY|HWY|BOULEVARD|BLVD|COURT|CT|PLACE|PL|WAY|PARKWAY|PKWY)\b",
    flags=re.IGNORECASE,
)
_TRUSTEE_SIGNAL_PATTERN = re.compile(
    r"\b(?:TRUSTEE|TRUSTEES|TRSTE|TRTEE|TTEE|CO[- ]TRS)\b",
    flags=re.IGNORECASE,
)
_REVOCABLE_TRUST_SIGNAL_PATTERN = re.compile(
    r"\b(?:REV TR|REVOC TRUST|REVOC TRUS|REVOCABLE TRUST|REVOCABLE TRUS|REV LIV TR|LIV TR|LVG TR|LIVING TRUST|INTER VIVOS|IRR TR)\b",
    flags=re.IGNORECASE,
)
_TRAILING_TRUST_ABBREVIATION_PATTERN = re.compile(
    r"\b(?:TR|TRST|TRUS|TRSTE|TRTEE)\b[\).,]*$",
    flags=re.IGNORECASE,
)
_PERSON_INITIAL_PATTERN = re.compile(
    r"\b[A-Z](?:\.)?\b",
    flags=re.IGNORECASE,
)
_PERSON_LONG_TOKEN_PATTERN = re.compile(
    r"\b[A-Z][A-Z'\-]{2,}\b",
    flags=re.IGNORECASE,
)
_PERSON_ENTITY_CLUE_PATTERN = re.compile(
    r"\b(?:COUNTY|CITY|STATE|DISTRICT|COMPANY|CO\b|BANK|CHURCH|FOUNDATION|CLUB|UNIVERSITY|HOSPITAL|"
    r"ASSOCIATION|ASSOCIATES|PROPERTIES|PARTNERS|DEPT|DEPARTMENT|AGENCY|BOARD|SCHOOL|TRUST|ESTATE|"
    r"FARM|RANCH|LAND|CATTLE|LUMBER|POWER|ELECTRIC|SERVICE|SERVICES|COMMUNITY|HOMEOWNERS|CONSERVATION|"
    r"RESOURCES|WATER|SEWER|TELEPHONE|TELEGRAPH|REALTY|ROAD|STREET|AVENUE)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class OwnershipStructureSignals:
    owner1: str | None = None
    owner2: str | None = None

    both_empty: bool = field(init=False)
    own1_only: bool = field(init=False)
    own2_only: bool = field(init=False)
    own1_has_comma: bool = field(init=False)
    own2_has_comma: bool = field(init=False)
    own1_word_count: int = field(init=False)
    own2_word_count: int = field(init=False)
    total_word_count: int = field(init=False)
    both_present: bool = field(init=False)
    has_raw_digits: bool = field(init=False)
    has_incorporated_signal: bool = field(init=False)
    has_address_like_pattern: bool = field(init=False)
    incorporated_signal_and_digits: bool = field(init=False)
    incorporated_signal_and_address_like: bool = field(init=False)
    has_estate_signal: bool = field(init=False)
    has_plain_estate_signal: bool = field(init=False)
    has_trustee_signal: bool = field(init=False)
    has_revocable_trust_signal: bool = field(init=False)
    has_trailing_trust_abbreviation: bool = field(init=False)
    has_person_name_like_owner: bool = field(init=False)

    def __post_init__(self) -> None:
        owner1 = self._coerce_text(self.owner1)
        owner2 = self._coerce_text(self.owner2)

        object.__setattr__(self, "owner1", owner1)
        object.__setattr__(self, "owner2", owner2)
        self.populate_structure_attributes()

    def populate_structure_attributes(self) -> None:
        own1_has_text = self.has_text(self.owner1)
        own2_has_text = self.has_text(self.owner2)
        own1_word_count = self.word_count(self.owner1)
        own2_word_count = self.word_count(self.owner2)
        combined_text = self.combine_owners(self.owner1, self.owner2)
        has_raw_digits = self.has_digits(combined_text)
        has_incorporated_signal = self.has_incorporated_form(combined_text)
        has_address_like_pattern = has_raw_digits and self.has_street_suffix(combined_text)
        has_estate_signal = self.has_estate_context(combined_text)
        has_plain_estate_signal = self.has_plain_estate_context(self.owner1, self.owner2, combined_text)
        has_trustee_signal = self.has_trustee_context(combined_text)
        has_revocable_trust_signal = self.has_revocable_trust_context(combined_text)
        has_trailing_trust_abbreviation = self.has_trailing_trust_context(self.owner1, self.owner2)
        has_person_name_like_owner = self.has_person_name_like_context(self.owner1, self.owner2, combined_text)

        object.__setattr__(self, "both_empty", not own1_has_text and not own2_has_text)
        object.__setattr__(self, "own1_only", own1_has_text and not own2_has_text)
        object.__setattr__(self, "own2_only", not own1_has_text and own2_has_text)
        object.__setattr__(self, "own1_has_comma", self.has_comma(self.owner1))
        object.__setattr__(self, "own2_has_comma", self.has_comma(self.owner2))
        object.__setattr__(self, "own1_word_count", own1_word_count)
        object.__setattr__(self, "own2_word_count", own2_word_count)
        object.__setattr__(self, "total_word_count", own1_word_count + own2_word_count)
        object.__setattr__(self, "both_present", own1_has_text and own2_has_text)
        object.__setattr__(self, "has_raw_digits", has_raw_digits)
        object.__setattr__(self, "has_incorporated_signal", has_incorporated_signal)
        object.__setattr__(self, "has_address_like_pattern", has_address_like_pattern)
        object.__setattr__(
            self,
            "incorporated_signal_and_digits",
            has_incorporated_signal and has_raw_digits,
        )
        object.__setattr__(
            self,
            "incorporated_signal_and_address_like",
            has_incorporated_signal and has_address_like_pattern,
        )
        object.__setattr__(self, "has_estate_signal", has_estate_signal)
        object.__setattr__(self, "has_plain_estate_signal", has_plain_estate_signal)
        object.__setattr__(self, "has_trustee_signal", has_trustee_signal)
        object.__setattr__(self, "has_revocable_trust_signal", has_revocable_trust_signal)
        object.__setattr__(self, "has_trailing_trust_abbreviation", has_trailing_trust_abbreviation)
        object.__setattr__(self, "has_person_name_like_owner", has_person_name_like_owner)

    @classmethod
    def build_batch_frame(
        cls,
        owner1,
        owner2,
    ):
        import pandas as pd

        owner1 = owner1.fillna("")
        owner2 = owner2.fillna("")

        own1_has_text = cls._has_text_series(owner1)
        own2_has_text = cls._has_text_series(owner2)
        own1_word_count = cls._word_count_series(owner1)
        own2_word_count = cls._word_count_series(owner2)
        combined_text = owner1.str.cat(owner2, sep=" ").str.strip()
        has_raw_digits = combined_text.str.contains(r"\d", regex=True)
        has_incorporated_signal = combined_text.str.contains(_INCORPORATED_SIGNAL_PATTERN, regex=True)
        has_street_suffix = combined_text.str.contains(_STREET_SUFFIX_PATTERN, regex=True)
        has_address_like_pattern = has_raw_digits & has_street_suffix
        has_estate_signal = (
            combined_text.str.contains(_ESTATE_SIGNAL_PATTERN, regex=True)
            & ~combined_text.str.contains(_REAL_ESTATE_PATTERN, regex=True)
        )
        has_plain_estate_signal = (
            own2_has_text.eq(False)
            & ~has_incorporated_signal
            & owner1.str.contains(_PLAIN_ESTATE_SIGNAL_PATTERN, regex=True)
            & ~owner1.str.contains(_NON_PLAIN_ESTATE_PATTERN, regex=True)
        )
        has_trustee_signal = combined_text.str.contains(_TRUSTEE_SIGNAL_PATTERN, regex=True)
        has_revocable_trust_signal = combined_text.str.contains(_REVOCABLE_TRUST_SIGNAL_PATTERN, regex=True)
        has_trailing_trust_abbreviation = (
            owner1.str.strip().str.contains(_TRAILING_TRUST_ABBREVIATION_PATTERN, regex=True)
            | owner2.str.strip().str.contains(_TRAILING_TRUST_ABBREVIATION_PATTERN, regex=True)
        )
        owner1_token_count = owner1.str.count(r"\S+")
        has_person_name_like_owner = (
            own1_has_text
            & ~own2_has_text
            & ~has_incorporated_signal
            & ~has_address_like_pattern
            & ~has_raw_digits
            & owner1_token_count.between(2, 5)
            & owner1.str.contains(_PERSON_INITIAL_PATTERN, regex=True)
            & owner1.str.contains(_PERSON_LONG_TOKEN_PATTERN, regex=True)
            & ~owner1.str.contains(_PERSON_ENTITY_CLUE_PATTERN, regex=True)
        )

        return pd.DataFrame(
            {
                "both_empty": ~own1_has_text & ~own2_has_text,
                "own1_only": own1_has_text & ~own2_has_text,
                "own2_only": ~own1_has_text & own2_has_text,
                "own1_has_comma": owner1.str.contains(",", regex=False),
                "own2_has_comma": owner2.str.contains(",", regex=False),
                "own1_word_count": own1_word_count,
                "own2_word_count": own2_word_count,
                "total_word_count": (own1_word_count + own2_word_count).astype("uint8"),
                "both_present": own1_has_text & own2_has_text,
                "has_raw_digits": has_raw_digits,
                "has_incorporated_signal": has_incorporated_signal,
                "has_address_like_pattern": has_address_like_pattern,
                "incorporated_signal_and_digits": has_incorporated_signal & has_raw_digits,
                "incorporated_signal_and_address_like": has_incorporated_signal & has_address_like_pattern,
                "has_estate_signal": has_estate_signal,
                "has_plain_estate_signal": has_plain_estate_signal,
                "has_trustee_signal": has_trustee_signal,
                "has_revocable_trust_signal": has_revocable_trust_signal,
                "has_trailing_trust_abbreviation": has_trailing_trust_abbreviation,
                "has_person_name_like_owner": has_person_name_like_owner,
            },
            index=owner1.index,
        )

    @staticmethod
    def _coerce_text(value: str | None) -> str:
        if value is None:
            return ""
        if value != value:
            return ""
        return str(value)

    @staticmethod
    def has_text(value: str) -> bool:
        return bool(value.strip())

    @staticmethod
    def _has_text_series(series):
        return series.str.contains(r"\S", regex=True)

    @staticmethod
    def has_comma(value: str) -> bool:
        return "," in value

    @staticmethod
    def combine_owners(owner1: str, owner2: str) -> str:
        return " ".join(part for part in (owner1, owner2) if part).strip()

    @staticmethod
    def has_digits(value: str) -> bool:
        return bool(re.search(r"\d", value))

    @staticmethod
    def has_incorporated_form(value: str) -> bool:
        return bool(_INCORPORATED_SIGNAL_PATTERN.search(value))

    @staticmethod
    def has_street_suffix(value: str) -> bool:
        return bool(_STREET_SUFFIX_PATTERN.search(value))

    @staticmethod
    def has_estate_context(value: str) -> bool:
        return bool(_ESTATE_SIGNAL_PATTERN.search(value)) and not _REAL_ESTATE_PATTERN.search(value)

    @staticmethod
    def has_plain_estate_context(owner1: str, owner2: str, combined_text: str) -> bool:
        return (
            bool(owner1.strip())
            and not owner2.strip()
            and not _INCORPORATED_SIGNAL_PATTERN.search(combined_text)
            and bool(_PLAIN_ESTATE_SIGNAL_PATTERN.search(owner1))
            and not _NON_PLAIN_ESTATE_PATTERN.search(owner1)
        )

    @staticmethod
    def has_trustee_context(value: str) -> bool:
        return bool(_TRUSTEE_SIGNAL_PATTERN.search(value))

    @staticmethod
    def has_revocable_trust_context(value: str) -> bool:
        return bool(_REVOCABLE_TRUST_SIGNAL_PATTERN.search(value))

    @classmethod
    def has_trailing_trust_context(cls, owner1: str, owner2: str) -> bool:
        return cls._owner_has_trailing_trust_abbreviation(owner1) or cls._owner_has_trailing_trust_abbreviation(owner2)

    @staticmethod
    def _owner_has_trailing_trust_abbreviation(value: str) -> bool:
        return bool(_TRAILING_TRUST_ABBREVIATION_PATTERN.search(value.strip()))

    @staticmethod
    def has_person_name_like_context(owner1: str, owner2: str, combined_text: str) -> bool:
        # Known train/serve skew: this scalar (runtime) path rejects any street-suffix word
        # (e.g. LANE, WAY), but build_batch_frame (training) only rejects digits plus a suffix.
        # Differs on ~0.03% of rows. Changing either side shifts classifications; re-pin the snapshot.
        normalized_owner1 = owner1.strip()
        if not normalized_owner1 or owner2.strip():
            return False
        if re.search(r"\d", combined_text):
            return False
        if _INCORPORATED_SIGNAL_PATTERN.search(combined_text):
            return False
        if _STREET_SUFFIX_PATTERN.search(combined_text):
            return False

        token_count = len(normalized_owner1.split())
        return (
            2 <= token_count <= 5
            and bool(_PERSON_INITIAL_PATTERN.search(normalized_owner1))
            and bool(_PERSON_LONG_TOKEN_PATTERN.search(normalized_owner1))
            and not _PERSON_ENTITY_CLUE_PATTERN.search(normalized_owner1)
        )

    @staticmethod
    def word_count(value: str) -> int:
        return len(value.split()) if value else 0

    @staticmethod
    def _word_count_series(series):
        return series.str.count(r"\S+").astype("uint8")

    def to_feature_dict(self) -> dict[str, object]:
        return {
            field_definition.name: getattr(self, field_definition.name)
            for field_definition in fields(self)
            if field_definition.name not in {"owner1", "owner2"}
        }
