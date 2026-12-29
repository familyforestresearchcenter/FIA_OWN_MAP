from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

from ..helpers.keywords.keyword_resources import ClassificationKeywordResources
from ..helpers.logging import default_structured_logger
from ..helpers.model.model_assets import ClassificationModelAssets
from ..helpers.text_cleaning.normalization_resources import NormalizationResources
from ..schemas.io import ClassificationRow
from .classifier import ClassificationPipelineAdapter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ownership classifier CLI.")
    parser.add_argument("--owner1", help="Primary owner name.")
    parser.add_argument("--owner2", help="Secondary owner name.", default=None)
    parser.add_argument("--state", help="State code.", default=None)
    parser.add_argument("--county", help="County name.", default=None)
    parser.add_argument("--csv-in", dest="csv_in", help="Optional input CSV with OWN1/OWN2/STATE/COUNTY columns.")
    parser.add_argument("--csv-out", dest="csv_out", help="Optional output CSV path.")
    parser.add_argument("--max-workers", dest="max_workers", type=int, default=None)
    parser.add_argument("--chunk-size", dest="chunk_size", type=int, default=1000)
    return parser


def default_adapter() -> ClassificationPipelineAdapter:
    return ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
    )


def load_rows_from_csv(path: Path) -> list[ClassificationRow]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            ClassificationRow(
                owner1=row.get("OWN1", "") or row.get("owner1", ""),
                owner2=row.get("OWN2") or row.get("owner2"),
                state=row.get("STATE") or row.get("state"),
                county=row.get("COUNTY") or row.get("county"),
                source_id=row.get("ID") or row.get("id"),
            )
            for row in reader
        ]


def single_row_from_args(args: argparse.Namespace) -> list[ClassificationRow]:
    if not args.owner1:
        raise SystemExit("Provide --owner1 or --csv-in.")
    return [
        ClassificationRow(
            owner1=args.owner1,
            owner2=args.owner2,
            state=args.state,
            county=args.county,
        )
    ]


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    adapter = default_adapter()
    logger = default_structured_logger()

    rows = load_rows_from_csv(Path(args.csv_in)) if args.csv_in else single_row_from_args(args)
    result = adapter.classify_rows(
        rows,
        max_workers=args.max_workers,
        chunk_size=args.chunk_size,
        logger=logger,
    )

    payload = [item.to_dict() for item in result.results]
    if args.csv_out:
        write_csv(Path(args.csv_out), payload)
        return

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
