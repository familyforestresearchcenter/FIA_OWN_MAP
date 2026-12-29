from classifier.src.helpers.features import OwnershipStructureSignals
from classifier.src.helpers.features.structure_batch import build_structure_frame


def test_ownership_structure_signals_detects_empty_record() -> None:
    signals = OwnershipStructureSignals(owner1="", owner2=None)

    assert signals.owner1 == ""
    assert signals.owner2 == ""
    assert signals.both_empty
    assert not signals.own1_only
    assert not signals.own2_only
    assert not signals.both_present
    assert signals.own1_word_count == 0
    assert signals.own2_word_count == 0
    assert signals.total_word_count == 0


def test_ownership_structure_signals_detects_own1_only() -> None:
    signals = OwnershipStructureSignals(owner1="Acme Timber", owner2="")

    assert not signals.both_empty
    assert signals.own1_only
    assert not signals.own2_only
    assert not signals.both_present
    assert not signals.own1_has_comma
    assert not signals.own2_has_comma
    assert signals.own1_word_count == 2
    assert signals.own2_word_count == 0
    assert signals.total_word_count == 2
    assert not signals.has_incorporated_signal
    assert not signals.has_raw_digits
    assert not signals.has_address_like_pattern
    assert not signals.has_estate_signal
    assert not signals.has_plain_estate_signal
    assert not signals.has_trustee_signal
    assert not signals.has_revocable_trust_signal
    assert not signals.has_trailing_trust_abbreviation
    assert not signals.has_person_name_like_owner


def test_ownership_structure_signals_preserves_raw_strings() -> None:
    signals = OwnershipStructureSignals(owner1="  Smith, John  ", owner2="  ")

    assert signals.owner1 == "  Smith, John  "
    assert signals.owner2 == "  "
    assert signals.own1_has_comma
    assert not signals.own2_has_comma
    assert signals.own1_only
    assert not signals.both_present
    assert signals.own1_word_count == 2
    assert signals.own2_word_count == 0


def test_ownership_structure_signals_detects_own2_only() -> None:
    signals = OwnershipStructureSignals(owner1=None, owner2="John Smith")

    assert not signals.both_empty
    assert not signals.own1_only
    assert signals.own2_only
    assert not signals.both_present
    assert signals.own1_word_count == 0
    assert signals.own2_word_count == 2
    assert signals.total_word_count == 2


def test_ownership_structure_signals_detects_both_present_and_commas() -> None:
    signals = OwnershipStructureSignals(owner1="Smith, John", owner2="Trustee, Jane")

    assert not signals.both_empty
    assert not signals.own1_only
    assert not signals.own2_only
    assert signals.both_present
    assert signals.own1_has_comma
    assert signals.own2_has_comma
    assert signals.own1_word_count == 2
    assert signals.own2_word_count == 2
    assert signals.total_word_count == 4


def test_ownership_structure_signals_detects_incorporated_and_address_like_patterns() -> None:
    signals = OwnershipStructureSignals(owner1="120 Clove Road, LLC", owner2="")

    assert signals.has_raw_digits
    assert signals.has_incorporated_signal
    assert signals.has_address_like_pattern
    assert signals.incorporated_signal_and_digits
    assert signals.incorporated_signal_and_address_like


def test_ownership_structure_signals_detects_trust_family_patterns() -> None:
    estate_signals = OwnershipStructureSignals(owner1="ESTATE OF FREDERICK H PORTER", owner2="DANIEL PORTER")
    plain_estate_signals = OwnershipStructureSignals(owner1="DAMERON LILLIE ESTATE", owner2="")
    trustee_signals = OwnershipStructureSignals(owner1="AARON E MILLER (TRUSTEE)", owner2="")
    revocable_signals = OwnershipStructureSignals(owner1="MITCHELL ROSA MURL REV LIV TR", owner2="")
    trailing_signals = OwnershipStructureSignals(owner1="BERRY ELIZABETH R TR", owner2="")
    real_estate_signals = OwnershipStructureSignals(owner1="ACME REAL ESTATE LLC", owner2="")
    person_name_signals = OwnershipStructureSignals(owner1="BARBARA J WIECZOREK", owner2="")

    assert estate_signals.has_estate_signal
    assert plain_estate_signals.has_plain_estate_signal
    assert not estate_signals.has_trailing_trust_abbreviation
    assert trustee_signals.has_trustee_signal
    assert revocable_signals.has_revocable_trust_signal
    assert revocable_signals.has_trailing_trust_abbreviation
    assert trailing_signals.has_trailing_trust_abbreviation
    assert not real_estate_signals.has_estate_signal
    assert not real_estate_signals.has_plain_estate_signal
    assert person_name_signals.has_person_name_like_owner

def test_ownership_structure_signals_excludes_entity_like_names_from_person_flag() -> None:
    signals = OwnershipStructureSignals(owner1="A JOHNSON COMPANY", owner2="")

    assert not signals.has_person_name_like_owner


def test_ownership_structure_signals_build_batch_frame_matches_single_record_logic() -> None:
    import pandas as pd

    df = pd.DataFrame(
        [
            {"owner1": "", "owner2": None},
            {"owner1": "Acme Timber", "owner2": ""},
            {"owner1": None, "owner2": "John Smith"},
            {"owner1": "Smith, John", "owner2": "Trustee, Jane"},
            {"owner1": "  ", "owner2": ""},
            {"owner1": "210 Broad Street LLC", "owner2": ""},
        ]
    )

    batch = build_structure_frame(df["owner1"], df["owner2"])
    singles = [
        OwnershipStructureSignals(owner1=row["owner1"], owner2=row["owner2"])
        for _, row in df.iterrows()
    ]

    for index, single in enumerate(singles):
        assert batch.at[index, "both_empty"] == single.both_empty
        assert batch.at[index, "own1_only"] == single.own1_only
        assert batch.at[index, "own2_only"] == single.own2_only
        assert batch.at[index, "own1_has_comma"] == single.own1_has_comma
        assert batch.at[index, "own2_has_comma"] == single.own2_has_comma
        assert batch.at[index, "own1_word_count"] == single.own1_word_count
        assert batch.at[index, "own2_word_count"] == single.own2_word_count
        assert batch.at[index, "total_word_count"] == single.total_word_count
        assert batch.at[index, "both_present"] == single.both_present
        assert batch.at[index, "has_raw_digits"] == single.has_raw_digits
        assert batch.at[index, "has_incorporated_signal"] == single.has_incorporated_signal
        assert batch.at[index, "has_address_like_pattern"] == single.has_address_like_pattern
        assert batch.at[index, "incorporated_signal_and_digits"] == single.incorporated_signal_and_digits
        assert (
            batch.at[index, "incorporated_signal_and_address_like"]
            == single.incorporated_signal_and_address_like
        )
        assert batch.at[index, "has_estate_signal"] == single.has_estate_signal
        assert batch.at[index, "has_plain_estate_signal"] == single.has_plain_estate_signal
        assert batch.at[index, "has_trustee_signal"] == single.has_trustee_signal
        assert batch.at[index, "has_revocable_trust_signal"] == single.has_revocable_trust_signal
        assert (
            batch.at[index, "has_trailing_trust_abbreviation"]
            == single.has_trailing_trust_abbreviation
        )
        assert batch.at[index, "has_person_name_like_owner"] == single.has_person_name_like_owner


def test_ownership_structure_signals_build_batch_frame_uses_owner_columns_only() -> None:
    import pandas as pd

    df = pd.DataFrame(
        [
            {"owner1": "Acme Timber", "owner2": ""},
            {"owner1": "  ", "owner2": "Smith, John"},
        ]
    )

    batch = build_structure_frame(df["owner1"], df["owner2"])

    assert batch["own1_word_count"].dtype.name == "uint8"
    assert batch["own2_word_count"].dtype.name == "uint8"
    assert batch["total_word_count"].dtype.name == "uint8"
    assert batch.at[0, "own1_only"]
    assert batch.at[1, "own2_only"]
    assert batch.at[1, "own2_has_comma"]
    assert not batch.at[0, "has_incorporated_signal"]
    assert not batch.at[1, "has_address_like_pattern"]
    assert not batch.at[0, "has_estate_signal"]
    assert not batch.at[0, "has_plain_estate_signal"]
    assert not batch.at[1, "has_trustee_signal"]
    assert not batch.at[0, "has_person_name_like_owner"]
