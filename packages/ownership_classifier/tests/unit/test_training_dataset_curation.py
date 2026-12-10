from pathlib import Path

from ownership_classifier.training import (
    TrainingDatasetSource,
    build_curated_training_dataset,
)


def test_build_curated_training_dataset_applies_source_precedence(tmp_path: Path) -> None:
    higher = tmp_path / "higher.csv"
    lower = tmp_path / "lower.csv"
    output = tmp_path / "curated.csv"
    audit = tmp_path / "audit.csv"

    higher.write_text(
        "OWN1,OWN2,TrueClass\n"
        "ALPHA LLC,,41\n",
        encoding="utf-8",
    )
    lower.write_text(
        "OWN1,OWN2,OWNCD_NWOS\n"
        "ALPHA LLC,,45\n",
        encoding="utf-8",
    )

    summary = build_curated_training_dataset(
        sources=(
            TrainingDatasetSource(
                name="higher",
                path=higher,
                label_column="TrueClass",
            ),
            TrainingDatasetSource(
                name="lower",
                path=lower,
                label_column="OWNCD_NWOS",
            ),
        ),
        output_path=output,
        audit_path=audit,
    )

    assert summary.rows_written == 1
    assert "ALPHA LLC,,41,higher,ALPHA LLC|,1" in output.read_text(encoding="utf-8")
    assert "cross_source_override,higher,41,lower,45,1" in audit.read_text(encoding="utf-8")


def test_build_curated_training_dataset_drops_internal_source_conflicts(tmp_path: Path) -> None:
    source_path = tmp_path / "source.csv"
    output = tmp_path / "curated.csv"
    audit = tmp_path / "audit.csv"

    source_path.write_text(
        "OWN1,OWN2,OWNCD_NWOS\n"
        "BETA FARM,,41\n"
        "BETA FARM,,45\n",
        encoding="utf-8",
    )

    summary = build_curated_training_dataset(
        sources=(
            TrainingDatasetSource(
                name="source",
                path=source_path,
                label_column="OWNCD_NWOS",
            ),
        ),
        output_path=output,
        audit_path=audit,
    )

    assert summary.rows_written == 0
    assert summary.internal_conflict_keys == 1
    assert "internal_source_conflict" in audit.read_text(encoding="utf-8")
