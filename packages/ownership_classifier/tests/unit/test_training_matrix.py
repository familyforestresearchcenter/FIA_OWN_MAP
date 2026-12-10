from pathlib import Path

import pandas as pd

from ownership_classifier.training import (
    ModelBenchmarkConfig,
    TrainingMatrixConfig,
    benchmark_models,
    build_training_matrix_artifacts,
)


def test_build_training_matrix_artifacts_writes_expected_outputs(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.csv"
    output_dir = tmp_path / "outputs"
    corpus_path.write_text(
        "OWN1,OWN2,target_label\n"
        "FOREST SERVICE,,25\n"
        "SMITH FAMILY FARM LLC,,45\n"
        "CITY OF ADAIR,,32\n"
        "FIRST BAPTIST CHURCH,,43\n"
        "PIKE CREEK RECREATIONAL SERVICES LLC,,41\n"
        "AUDUBON SOCIETY,,42\n"
        "STATE OF DELAWARE,,31\n"
        "NATIONAL PARK SERVICE,,25\n"
        "BROWN TRUST,,45\n"
        "COUNTY OF ADAIR,,32\n",
        encoding="utf-8",
    )

    artifacts = build_training_matrix_artifacts(
        TrainingMatrixConfig(
            corpus_path=corpus_path,
            output_dir=output_dir,
        )
    )

    assert len(artifacts.feature_columns) > 0
    assert len(artifacts.train_features) == 8
    assert len(artifacts.test_features) == 2
    assert output_dir.joinpath("train_rows.csv").exists()
    assert output_dir.joinpath("test_rows.csv").exists()
    assert output_dir.joinpath("train_matrix.csv").exists()
    assert output_dir.joinpath("test_matrix.csv").exists()
    assert "cleaned_owner" in artifacts.train_metadata.columns
    assert "keyword_search_text" in artifacts.train_metadata.columns
    assert "contains_government" in artifacts.train_features.columns
    assert "contains_state_fixture" in artifacts.train_features.columns
    assert "contains_state_government_context" in artifacts.train_features.columns
    assert "both_present" in artifacts.train_features.columns
    assert "has_incorporated_signal" in artifacts.train_features.columns
    assert "has_address_like_pattern" in artifacts.train_features.columns
    assert "incorporated_signal_and_address_like" in artifacts.train_features.columns
    assert "contains_housing_association" in artifacts.train_features.columns
    assert "contains_condominium" in artifacts.train_features.columns
    assert "contains_owners_association" in artifacts.train_features.columns
    assert "has_estate_signal" in artifacts.train_features.columns
    assert "has_plain_estate_signal" in artifacts.train_features.columns
    assert "has_trustee_signal" in artifacts.train_features.columns
    assert "has_revocable_trust_signal" in artifacts.train_features.columns
    assert "has_trailing_trust_abbreviation" in artifacts.train_features.columns
    assert "has_person_name_like_owner" in artifacts.train_features.columns


def test_build_training_matrix_artifacts_excludes_requested_labels(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.csv"
    corpus_path.write_text(
        "OWN1,OWN2,target_label\n"
        "FOREST SERVICE,,25\n"
        "UNKNOWN OWNER,,0\n"
        "TRIBAL HOLDINGS,,44\n"
        "SMITH FAMILY FARM LLC,,45\n"
        "CITY OF ADAIR,,32\n"
        "FIRST BAPTIST CHURCH,,43\n"
        "PIKE CREEK RECREATIONAL SERVICES LLC,,41\n"
        "AUDUBON SOCIETY,,42\n"
        "STATE OF DELAWARE,,31\n"
        "NATIONAL PARK SERVICE,,25\n",
        encoding="utf-8",
    )

    artifacts = build_training_matrix_artifacts(
        TrainingMatrixConfig(
            corpus_path=corpus_path,
            excluded_labels=("44", "0"),
        )
    )

    assert set(artifacts.train_labels) | set(artifacts.test_labels) == {"25", "31", "32", "41", "42", "43", "45"}
    assert "0" not in set(artifacts.train_labels) | set(artifacts.test_labels)
    assert "44" not in set(artifacts.train_labels) | set(artifacts.test_labels)


def test_build_training_matrix_artifacts_falls_back_to_original_owner_keywords_when_cleaned_name_has_no_match(
    tmp_path: Path,
) -> None:
    corpus_path = tmp_path / "corpus.csv"
    corpus_path.write_text(
        "OWN1,OWN2,target_label\n"
        "\"RAW MATCH OWNER\",,25\n"
        "FOREST SERVICE,,25\n"
        "STATE OF DELAWARE,,31\n"
        "CITY OF ADAIR,,32\n"
        "ALPHA TIMBER LLC,,41\n"
        "AUDUBON SOCIETY,,42\n"
        "FIRST BAPTIST CHURCH,,43\n"
        "SMITH FAMILY FARM LLC,,45\n"
        "COUNTY OF ADAIR,,32\n",
        encoding="utf-8",
    )

    class StubCleaner:
        def clean_ownership_name(self, owner1: str, owner2: str | None = None) -> str:
            if owner1 == "RAW MATCH OWNER":
                return "NO SIGNALS HERE"
            return f"{owner1} {owner2 or ''}".strip()

        def normalize_original_owner_text(self, owner1: str, owner2: str | None = None) -> str:
            if owner1 == "RAW MATCH OWNER":
                return "DEPARTMENT OF TRANSPORTATION"
            return f"{owner1} {owner2 or ''}".strip()

    artifacts = build_training_matrix_artifacts(
        TrainingMatrixConfig(corpus_path=corpus_path),
        cleaner=StubCleaner(),
    )

    feature_frame = pd.concat([artifacts.train_features, artifacts.test_features], ignore_index=True)
    metadata_frame = pd.concat([artifacts.train_metadata, artifacts.test_metadata], ignore_index=True)
    merged = pd.concat([metadata_frame, feature_frame], axis=1)
    row = merged.loc[merged["OWN1"] == "RAW MATCH OWNER"].iloc[0]

    assert row["cleaned_owner"] == "NO SIGNALS HERE"
    assert row["contains_government"] == 1
    assert row["no_keyword_match"] == 0


def test_build_training_matrix_artifacts_uses_state_fixture_support_without_co_bleed(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.csv"
    corpus_path.write_text(
        "OWN1,OWN2,target_label\n"
        "\"SD GAME, FISH\",\"SD GAME, PARKS\",31\n"
        "\"JEFFERSON CO GAME AUTHORITY\",,32\n"
        "\"NEW, JERSEY L\",,31\n"
        "ALPHA TIMBER LLC,,41\n"
        "AUDUBON SOCIETY,,42\n"
        "FIRST BAPTIST CHURCH,,43\n"
        "SMITH FAMILY FARM LLC,,45\n"
        "COUNTY OF ADAIR,,32\n"
        "FOREST SERVICE,,25\n",
        encoding="utf-8",
    )

    artifacts = build_training_matrix_artifacts(TrainingMatrixConfig(corpus_path=corpus_path))

    feature_frame = pd.concat([artifacts.train_features, artifacts.test_features], ignore_index=True)
    metadata_frame = pd.concat([artifacts.train_metadata, artifacts.test_metadata], ignore_index=True)
    merged = pd.concat([metadata_frame, feature_frame], axis=1)

    south_dakota_row = merged.loc[merged["OWN1"] == "SD GAME, FISH"].iloc[0]
    colorado_county_row = merged.loc[merged["OWN1"] == "JEFFERSON CO GAME AUTHORITY"].iloc[0]
    new_jersey_row = merged.loc[merged["OWN1"] == "NEW, JERSEY L"].iloc[0]

    assert south_dakota_row["contains_state_fixture"] == 1
    assert south_dakota_row["contains_state_abbreviation"] == 1
    assert south_dakota_row["contains_state_government_context"] == 1
    assert south_dakota_row["contains_state_government"] == 1
    assert "STATE OF" in south_dakota_row["keyword_search_text"]

    assert colorado_county_row["contains_state_abbreviation"] == 0
    assert "STATE OF" not in colorado_county_row["keyword_search_text"]

    assert new_jersey_row["contains_state_full_name"] == 1
    assert new_jersey_row["has_exact_state_name_only"] == 1
    assert new_jersey_row["contains_state_government"] == 1


def test_build_training_matrix_artifacts_applies_government_hint_fallbacks(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.csv"
    corpus_path.write_text(
        "OWN1,OWN2,target_label\n"
        "\"HTGN, WV AUTHORITY\",,31\n"
        "\"PORT OF, HOUSTON AUTHORITY\",,31\n"
        "\"FISH, US\",\"FISH, WILDLIFE\",25\n"
        "\"SOUTH, KINGSTOWN T\",,32\n"
        "\"ISLAND, CONANICUT T\",,32\n"
        "ALPHA TIMBER LLC,,41\n"
        "AUDUBON SOCIETY,,42\n"
        "FIRST BAPTIST CHURCH,,43\n"
        "SMITH FAMILY FARM LLC,,45\n"
        "COUNTY OF ADAIR,,32\n",
        encoding="utf-8",
    )

    artifacts = build_training_matrix_artifacts(TrainingMatrixConfig(corpus_path=corpus_path))

    feature_frame = pd.concat([artifacts.train_features, artifacts.test_features], ignore_index=True)
    metadata_frame = pd.concat([artifacts.train_metadata, artifacts.test_metadata], ignore_index=True)
    merged = pd.concat([metadata_frame, feature_frame], axis=1)

    htg_row = merged.loc[merged["OWN1"] == "HTGN, WV AUTHORITY"].iloc[0]
    port_row = merged.loc[merged["OWN1"] == "PORT OF, HOUSTON AUTHORITY"].iloc[0]
    fish_row = merged.loc[merged["OWN1"] == "FISH, US"].iloc[0]
    south_row = merged.loc[merged["OWN1"] == "SOUTH, KINGSTOWN T"].iloc[0]
    island_row = merged.loc[merged["OWN1"] == "ISLAND, CONANICUT T"].iloc[0]

    assert htg_row["contains_state_government"] == 1
    assert "STATE OF" in htg_row["keyword_search_text"]

    assert port_row["contains_state_government"] == 1
    assert "STATE OF" in port_row["keyword_search_text"]

    assert fish_row["contains_government"] == 1
    assert fish_row["no_keyword_match"] == 0
    assert fish_row["keyword_search_text"] == "FISH US FISH WILDLIFE"

    assert south_row["contains_local_government"] == 1
    assert "TOWN OF" in south_row["keyword_search_text"]

    assert island_row["contains_local_government"] == 1
    assert "TOWN OF" in island_row["keyword_search_text"]


def test_build_training_matrix_artifacts_handles_army_corps_life_estate_and_audubon_edges(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.csv"
    corpus_path.write_text(
        "OWN1,OWN2,target_label\n"
        "US ARMY CORP OF ENGINEERS,,25\n"
        "\"SPRING CANYON LLC, RMDR A WILLIAM & DIANA G DOHRMAN LIFE ESTATES\",,45\n"
        "\"AUDUBON PARK APARTMENT HOMES, LLC\",,41\n"
        "AUDUBON STATE PARK,,31\n"
        "FOREST SERVICE,,25\n"
        "COUNTY OF ADAIR,,32\n"
        "ALPHA TIMBER LLC,,41\n"
        "AUDUBON SOCIETY OF PORTLAND,,42\n"
        "FIRST BAPTIST CHURCH,,43\n"
        "SMITH FAMILY FARM LLC,,45\n",
        encoding="utf-8",
    )

    artifacts = build_training_matrix_artifacts(TrainingMatrixConfig(corpus_path=corpus_path))

    feature_frame = pd.concat([artifacts.train_features, artifacts.test_features], ignore_index=True)
    metadata_frame = pd.concat([artifacts.train_metadata, artifacts.test_metadata], ignore_index=True)
    merged = pd.concat([metadata_frame, feature_frame], axis=1)

    army_row = merged.loc[merged["OWN1"] == "US ARMY CORP OF ENGINEERS"].iloc[0]
    estate_row = merged.loc[
        merged["OWN1"] == "SPRING CANYON LLC, RMDR A WILLIAM & DIANA G DOHRMAN LIFE ESTATES"
    ].iloc[0]
    audubon_apartment_row = merged.loc[merged["OWN1"] == "AUDUBON PARK APARTMENT HOMES, LLC"].iloc[0]
    audubon_state_park_row = merged.loc[merged["OWN1"] == "AUDUBON STATE PARK"].iloc[0]

    assert army_row["contains_federal"] == 1
    assert army_row["no_keyword_match"] == 0

    assert estate_row["contains_trust"] == 1
    assert estate_row["has_estate_signal"] == 1

    assert audubon_apartment_row["contains_conservation"] == 0

    assert audubon_state_park_row["contains_conservation"] == 0
    assert audubon_state_park_row["contains_state_government"] == 1

def test_benchmark_models_returns_requested_model_rows(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.csv"
    corpus_path.write_text(
        "OWN1,OWN2,target_label\n"
        "FOREST SERVICE,,25\n"
        "NATIONAL PARK SERVICE,,25\n"
        "BUREAU OF LAND MANAGEMENT,,25\n"
        "STATE OF DELAWARE,,31\n"
        "DEPARTMENT OF TRANSPORTATION,,31\n"
        "CALIFORNIA STATE OF,,31\n"
        "CITY OF ADAIR,,32\n"
        "COUNTY OF ADAIR,,32\n"
        "TOWN OF SALEM,,32\n"
        "ALPHA TIMBER LLC,,41\n"
        "BETA HOLDINGS INC,,41\n"
        "PIKE CREEK RECREATIONAL SERVICES LLC,,41\n"
        "AUDUBON SOCIETY,,42\n"
        "NATURE CONSERVANCY,,42\n"
        "CONSERVATION FUND,,42\n"
        "FIRST BAPTIST CHURCH,,43\n"
        "ST MARKS PARISH,,43\n"
        "CATHOLIC DIOCESE,,43\n"
        "SMITH FAMILY FARM LLC,,45\n"
        "BROWN TRUST,,45\n"
        "JONES FAMILY FARMS INC,,45\n",
        encoding="utf-8",
    )

    artifacts = build_training_matrix_artifacts(
        TrainingMatrixConfig(
            corpus_path=corpus_path,
            test_size=0.34,
        )
    )
    results = benchmark_models(
        artifacts,
        ModelBenchmarkConfig(
            model_names=("logistic_regression", "naive_bayes"),
        ),
    )

    assert results["model_name"].tolist() == ["logistic_regression", "naive_bayes"]
    assert set(results.columns) >= {
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "fit_seconds",
        "predict_seconds",
    }
