from __future__ import annotations

from .structure_patterns import (
    ESTATE_SIGNAL_PATTERN,
    INCORPORATED_SIGNAL_PATTERN,
    NON_PLAIN_ESTATE_PATTERN,
    PERSON_ENTITY_CLUE_PATTERN,
    PERSON_INITIAL_PATTERN,
    PERSON_LONG_TOKEN_PATTERN,
    PLAIN_ESTATE_SIGNAL_PATTERN,
    REAL_ESTATE_PATTERN,
    REVOCABLE_TRUST_SIGNAL_PATTERN,
    STREET_SUFFIX_PATTERN,
    TRAILING_TRUST_ABBREVIATION_PATTERN,
    TRUSTEE_SIGNAL_PATTERN,
)


def build_structure_frame(owner1, owner2):
    """Vectorized structure signals for training; mirrors OwnershipStructureSignals (see its person-name skew note)."""
    import pandas as pd

    owner1 = owner1.fillna("")
    owner2 = owner2.fillna("")

    own1_has_text = _has_text_series(owner1)
    own2_has_text = _has_text_series(owner2)
    own1_word_count = _word_count_series(owner1)
    own2_word_count = _word_count_series(owner2)
    combined_text = owner1.str.cat(owner2, sep=" ").str.strip()
    has_raw_digits = combined_text.str.contains(r"\d", regex=True)
    has_incorporated_signal = combined_text.str.contains(INCORPORATED_SIGNAL_PATTERN, regex=True)
    has_street_suffix = combined_text.str.contains(STREET_SUFFIX_PATTERN, regex=True)
    has_address_like_pattern = has_raw_digits & has_street_suffix
    has_estate_signal = (
        combined_text.str.contains(ESTATE_SIGNAL_PATTERN, regex=True)
        & ~combined_text.str.contains(REAL_ESTATE_PATTERN, regex=True)
    )
    has_plain_estate_signal = (
        own2_has_text.eq(False)
        & ~has_incorporated_signal
        & owner1.str.contains(PLAIN_ESTATE_SIGNAL_PATTERN, regex=True)
        & ~owner1.str.contains(NON_PLAIN_ESTATE_PATTERN, regex=True)
    )
    has_trustee_signal = combined_text.str.contains(TRUSTEE_SIGNAL_PATTERN, regex=True)
    has_revocable_trust_signal = combined_text.str.contains(REVOCABLE_TRUST_SIGNAL_PATTERN, regex=True)
    has_trailing_trust_abbreviation = (
        owner1.str.strip().str.contains(TRAILING_TRUST_ABBREVIATION_PATTERN, regex=True)
        | owner2.str.strip().str.contains(TRAILING_TRUST_ABBREVIATION_PATTERN, regex=True)
    )
    owner1_token_count = owner1.str.count(r"\S+")
    has_person_name_like_owner = (
        own1_has_text
        & ~own2_has_text
        & ~has_incorporated_signal
        & ~has_address_like_pattern
        & ~has_raw_digits
        & owner1_token_count.between(2, 5)
        & owner1.str.contains(PERSON_INITIAL_PATTERN, regex=True)
        & owner1.str.contains(PERSON_LONG_TOKEN_PATTERN, regex=True)
        & ~owner1.str.contains(PERSON_ENTITY_CLUE_PATTERN, regex=True)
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


def _has_text_series(series):
    return series.str.contains(r"\S", regex=True)


def _word_count_series(series):
    return series.str.count(r"\S+").astype("uint8")
