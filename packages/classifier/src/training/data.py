from __future__ import annotations

"""Training-corpus curation."""

from collections import defaultdict
from dataclasses import dataclass
import csv
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TrainingDatasetSource:
    name: str
    path: Path
    label_column: str
    own1_column: str = "OWN1"
    own2_column: str = "OWN2"


@dataclass(frozen=True, slots=True)
class CuratedDatasetSummary:
    output_path: Path
    audit_path: Path
    rows_written: int
    audit_rows_written: int
    source_count: int
    skipped_blank_owner_rows: int
    skipped_blank_label_rows: int
    internal_conflict_keys: int
    cross_source_override_keys: int


@dataclass(frozen=True, slots=True)
class _SourceRow:
    own1: str
    own2: str
    owner_key: str
    label: str


@dataclass(frozen=True, slots=True)
class _ResolvedSourceRecord:
    source_name: str
    own1: str
    own2: str
    owner_key: str
    target_label: str
    source_row_count: int


def build_curated_training_dataset(
    *,
    sources: tuple[TrainingDatasetSource, ...],
    output_path: Path,
    audit_path: Path,
) -> CuratedDatasetSummary:
    source_maps: list[dict[str, _ResolvedSourceRecord]] = []
    audit_rows: list[dict[str, str | int]] = []
    skipped_blank_owner_rows = 0
    skipped_blank_label_rows = 0
    internal_conflict_keys = 0

    for source in sources:
        rows, blank_owner_count, blank_label_count = _load_source_rows(source)
        skipped_blank_owner_rows += blank_owner_count
        skipped_blank_label_rows += blank_label_count

        grouped: dict[str, list[_SourceRow]] = defaultdict(list)
        for row in rows:
            grouped[row.owner_key].append(row)

        resolved_rows: dict[str, _ResolvedSourceRecord] = {}
        for owner_key, grouped_rows in grouped.items():
            unique_labels = tuple(sorted({row.label for row in grouped_rows}))
            if len(unique_labels) > 1:
                internal_conflict_keys += 1
                audit_rows.append(
                    {
                        "owner_key": owner_key,
                        "own1": grouped_rows[0].own1,
                        "own2": grouped_rows[0].own2,
                        "issue_type": "internal_source_conflict",
                        "winning_source": "",
                        "winning_label": "",
                        "source_name": source.name,
                        "source_label": "|".join(unique_labels),
                        "source_row_count": len(grouped_rows),
                    }
                )
                continue

            resolved_rows[owner_key] = _ResolvedSourceRecord(
                source_name=source.name,
                own1=grouped_rows[0].own1,
                own2=grouped_rows[0].own2,
                owner_key=owner_key,
                target_label=unique_labels[0],
                source_row_count=len(grouped_rows),
            )

        source_maps.append(resolved_rows)

    curated_rows: list[dict[str, str | int]] = []
    cross_source_override_keys = 0
    all_owner_keys = {
        owner_key
        for resolved_rows in source_maps
        for owner_key in resolved_rows
    }

    for owner_key in sorted(all_owner_keys):
        candidates = [
            resolved_rows[owner_key]
            for resolved_rows in source_maps
            if owner_key in resolved_rows
        ]
        winning = candidates[0]
        curated_rows.append(
            {
                "OWN1": winning.own1,
                "OWN2": winning.own2,
                "target_label": winning.target_label,
                "source_dataset": winning.source_name,
                "owner_key": winning.owner_key,
                "source_row_count": winning.source_row_count,
            }
        )

        conflicting_candidates = [
            candidate
            for candidate in candidates[1:]
            if candidate.target_label != winning.target_label
        ]
        if conflicting_candidates:
            cross_source_override_keys += 1
            for candidate in conflicting_candidates:
                audit_rows.append(
                    {
                        "owner_key": owner_key,
                        "own1": winning.own1,
                        "own2": winning.own2,
                        "issue_type": "cross_source_override",
                        "winning_source": winning.source_name,
                        "winning_label": winning.target_label,
                        "source_name": candidate.source_name,
                        "source_label": candidate.target_label,
                        "source_row_count": candidate.source_row_count,
                    }
                )

    _write_csv(
        output_path,
        curated_rows,
        fieldnames=(
            "OWN1",
            "OWN2",
            "target_label",
            "source_dataset",
            "owner_key",
            "source_row_count",
        ),
    )
    _write_csv(
        audit_path,
        audit_rows,
        fieldnames=(
            "owner_key",
            "own1",
            "own2",
            "issue_type",
            "winning_source",
            "winning_label",
            "source_name",
            "source_label",
            "source_row_count",
        ),
    )

    return CuratedDatasetSummary(
        output_path=output_path,
        audit_path=audit_path,
        rows_written=len(curated_rows),
        audit_rows_written=len(audit_rows),
        source_count=len(sources),
        skipped_blank_owner_rows=skipped_blank_owner_rows,
        skipped_blank_label_rows=skipped_blank_label_rows,
        internal_conflict_keys=internal_conflict_keys,
        cross_source_override_keys=cross_source_override_keys,
    )


def _load_source_rows(
    source: TrainingDatasetSource,
) -> tuple[list[_SourceRow], int, int]:
    with source.path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    loaded_rows: list[_SourceRow] = []
    skipped_blank_owner_rows = 0
    skipped_blank_label_rows = 0

    for row in rows:
        own1 = _coerce_csv_value(row.get(source.own1_column))
        own2 = _coerce_csv_value(row.get(source.own2_column))
        owner_key = _build_owner_key(own1, own2)
        if not owner_key.strip("|"):
            skipped_blank_owner_rows += 1
            continue

        label = _normalize_label(row.get(source.label_column))
        if not label:
            skipped_blank_label_rows += 1
            continue

        loaded_rows.append(
            _SourceRow(
                own1=own1,
                own2=own2,
                owner_key=owner_key,
                label=label,
            )
        )

    return loaded_rows, skipped_blank_owner_rows, skipped_blank_label_rows


def _build_owner_key(own1: str, own2: str) -> str:
    return f"{_normalize_owner_text(own1)}|{_normalize_owner_text(own2)}"


def _normalize_owner_text(value: str) -> str:
    return " ".join(value.upper().split())


def _coerce_csv_value(value: object) -> str:
    return str(value or "").strip()


def _normalize_label(value: object) -> str:
    raw_value = "" if value is None else str(value).strip()
    if not raw_value:
        return ""
    try:
        return str(int(float(raw_value)))
    except ValueError:
        return raw_value


def _write_csv(
    path: Path,
    rows: list[dict[str, str | int]],
    *,
    fieldnames: tuple[str, ...],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
