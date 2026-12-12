from __future__ import annotations

import argparse
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter
import zipfile

REPO_ROOT = Path(__file__).resolve().parent
INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", REPO_ROOT / "INPUTS"))
DATA_ROOT = REPO_ROOT / "data"
PACKAGES_ROOT = REPO_ROOT / "packages"
for package_name in (
    "ownership_pipeline",
    "ownership_classifier",
    "name_matching",
    "ownership_shared",
):
    sys.path.insert(0, str(PACKAGES_ROOT / package_name / "src"))
sys.path.insert(0, str(PACKAGES_ROOT))  # flat packages (input_parcels) import from the packages root

from input_parcels import (  # noqa: E402
    build_parcel_table,
    find_gdb_skip_ranges,
    load_prepared_gdb_manifest,
    prepare_state_gdb,
    read_state_boundaries,
)
from ownership_pipeline import (  # noqa: E402
    LoggingSettings,
    StructuredLogger,
    assert_encoded_ownership_landcover_raster_contract,
    assert_final_output_table_contract,
    assert_join_index_raster_contract,
    build_encoded_ownership_landcover_raster,
    crop_landcover_to_join_index,
    finalize_dataset,
    default_ownership_pipeline_orchestrator,
    rasterize_parcel_join_index,
)


def _first_existing_path(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _layer_skip_ranges(skip_ranges: dict[str, list[tuple[int, int]]], *layer_candidates: str) -> list[tuple[int, int]] | None:
    for layer_name in layer_candidates:
        if layer_name in skip_ranges:
            return skip_ranges[layer_name]
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one production ownership state job from the repo root.")
    parser.add_argument(
        "--year", type=int, default=2025,
        help="Select prepared landcover, PAD, and tribal reference paths (default: 2025).",
    )
    parser.add_argument(
        "--gdb-path", type=Path, required=True,
        help="Canonical STATE.gdb or a STATE directory containing county shapefiles.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument(
        "--console-progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print local stage progress and the structured log path to the terminal.",
    )
    parser.add_argument(
        "--county-path",
        type=Path,
        default=_first_existing_path(
            REPO_ROOT / "AWS_INPUTS" / "tl_2020_us_county" / "tl_2020_us_county.shp",
            INPUTS_ROOT / "tl_2020_us_county" / "tl_2020_us_county.shp",
            INPUTS_ROOT / "County" / "tl_2020_us_county.shp",
            DATA_ROOT / "tl_2020_us_county.shp",
        ),
    )
    parser.add_argument(
        "--state-reference-path",
        type=Path,
        default=_first_existing_path(
            REPO_ROOT / "AWS_INPUTS" / "tl_2022_us_state.shp",
            INPUTS_ROOT / "PADUS4_0Geodatabase" / "tl_2022_us_state.shp",
            DATA_ROOT / "tl_2022_us_state.shp",
        ),
        help="State reference used to map county STATEFP identifiers to the job's state abbreviation.",
    )
    parser.add_argument(
        "--pad-path",
        type=Path,
        default=None,
        help="Override the prepared PAD overlay selected by --year.",
    )
    parser.add_argument(
        "--tribal-path",
        type=Path,
        default=None,
        help="Override the tribal reference selected by --year.",
    )
    parser.add_argument(
        "--landcover-path",
        type=Path,
        default=None,
        help="Override the prepared landcover raster selected by --year.",
    )
    parser.add_argument(
        "--no-state-boundary",
        action="store_true",
        help="Size the raster grid from parcel bounds instead of state counties (non-state inputs such as HUC extracts).",
    )
    parser.add_argument("--parcel-chunk-size", type=int, default=None)
    parser.add_argument("--max-classification-workers", type=int, default=None)
    parser.add_argument(
        "--save-classified", type=Path, default=None,
        help="Pickle the classified dataset here after classification (local diagnostics only).",
    )
    parser.add_argument(
        "--load-classified", type=Path, default=None,
        help="Skip prep through classification, load a --save-classified pickle, run name matching only, then stop. "
        "Only load files you created: pickle is not safe for untrusted input.",
    )
    parser.add_argument(
        "--prepared-input-manifest", type=Path, default=None,
        help="Verify locally prepared GDB checksums and reuse its recorded skip ranges instead of compiling/scanning.",
    )
    args = parser.parse_args()
    aws_inputs = REPO_ROOT / "AWS_INPUTS"
    yearly_references = Path("reference_layers") / str(args.year)
    landcover_name = f"landcover_nlcd{args.year}_tcc{args.year}_forest10.tif"
    reference_candidates = {
        "pad_path": (
            aws_inputs / yearly_references / "prepared" / "pad_public_fs_overlay.shp",
            DATA_ROOT / yearly_references / "prepared" / "pad_public_fs_overlay.shp",
        ),
        "tribal_path": (
            aws_inputs / yearly_references / "tribal" / "bia_aian_national_lar.geojson",
            DATA_ROOT / yearly_references / "tribal" / "bia_aian_national_lar.geojson",
        ),
        "landcover_path": (aws_inputs / landcover_name, DATA_ROOT / landcover_name),
    }
    if args.year == 2025:
        reference_candidates["pad_path"] = (
            aws_inputs / "pad_public_fs_overlay.shp",
            DATA_ROOT / "pad_public_fs_overlay.shp",
            *reference_candidates["pad_path"],
        )
        reference_candidates["tribal_path"] = (
            aws_inputs / "bia_aian_national_lar.geojson",
            *reference_candidates["tribal_path"],
            INPUTS_ROOT / "Indigenous_Lands_BIA_AIAN_National_LAR.shp",
        )

    missing_references = []
    for name, candidates in reference_candidates.items():
        path = getattr(args, name)
        if path is None:
            path = _first_existing_path(*candidates)
            setattr(args, name, path)
        if not path.exists():
            missing_references.append(f"--{name.replace('_', '-')} {path}")
    if missing_references:
        parser.error(
            f"Missing reference inputs for --year {args.year}: {'; '.join(missing_references)}. "
            "Stage the selected year's prepared inputs or provide explicit reference path overrides."
        )
    return args


def _print_progress(enabled: bool, stage_name: str, status: str, **details: object) -> None:
    if not enabled:
        return
    parts = [f"[{status}] {stage_name}"]
    for key, value in details.items():
        if value is None:
            continue
        parts.append(f"{key}={value}")
    print(" | ".join(parts), flush=True)


def _run_stage(console_progress: bool, stage_name: str, action, **details: object):
    started = perf_counter()
    _print_progress(console_progress, stage_name, "started", **details)
    result = action()
    _print_progress(
        console_progress,
        stage_name,
        "completed",
        elapsed_seconds=f"{perf_counter() - started:.2f}",
    )
    return result


def resolve_production_gdb(args: argparse.Namespace, work_dir: Path, logger: StructuredLogger) -> tuple[Path, dict]:
    if args.prepared_input_manifest is not None:
        manifest = _run_stage(
            args.console_progress, "state_input",
            lambda: load_prepared_gdb_manifest(args.gdb_path, args.prepared_input_manifest, year=args.year),
        )
        skip_ranges = _run_stage(
            args.console_progress, "gdb_prep",
            lambda: {layer: [tuple(pair) for pair in ranges] for layer, ranges in manifest["skip_ranges"].items()},
            source="verified_local_preparation",
        )
        return args.gdb_path, skip_ranges
    prepared = _run_stage(
        args.console_progress, "state_input",
        lambda: prepare_state_gdb(args.gdb_path, work_dir / "prepared" / f"{args.gdb_path.stem.upper()}.gdb", logger=logger),
    )
    skip_ranges = _run_stage(
        args.console_progress, "gdb_prep", lambda: find_gdb_skip_ranges(prepared, logger=logger),
    )
    return prepared, skip_ranges


def _save_classified(classified, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(classified, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _resume_at_name_matching(args: argparse.Namespace, logger: StructuredLogger) -> int:
    # Later stages need the parcel geometry table, which is not checkpointed, so a resume ends after name matching.
    def _load():
        with args.load_classified.open("rb") as handle:
            return pickle.load(handle)

    classified = _run_stage(args.console_progress, "classified_checkpoint_load", _load)
    orchestrator = default_ownership_pipeline_orchestrator()
    orchestrator.logger = logger
    matched = _run_stage(
        args.console_progress,
        "name_matching",
        lambda: orchestrator.match_dataset(classified, owner1_col="OWN1", owner2_col="OWN2"),
    )
    logger.flush()
    _print_progress(args.console_progress, "local_run", "stopped_after_name_matching", rows=len(matched.table))
    return 0


def main() -> int:
    args = parse_args()
    state_code = args.gdb_path.stem.upper()
    output_dir = args.output_dir.resolve()
    work_dir = args.work_dir.resolve() if args.work_dir is not None else output_dir / state_code
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    log_path = work_dir / f"{state_code}_pipeline_log.json"
    final_table_path = work_dir / f"{state_code}_Full_Data_Table.csv"
    join_index_path = work_dir / f"{state_code}_join_index.tif"
    cropped_landcover_path = work_dir / f"{state_code}_landcover_crop.tif"
    owncd_raster_path = work_dir / f"{state_code}_owncd.tif"
    encoded_raster_path = work_dir / f"{state_code}_Final_Encoded.tif"
    zip_path = output_dir / f"{state_code}.zip"

    _print_progress(
        args.console_progress,
        "local_run",
        "started",
        state=state_code,
        log_path=log_path,
        monitor_command=f"python monitor_pipeline_log.py {log_path} --watch 10",
    )

    logger = StructuredLogger(
        state_or_region=state_code,
        settings=LoggingSettings(
            json_path=log_path,
            debug_enabled=True,
            console_output=False,
            issue_registry_path=REPO_ROOT / "config" / "fixed_issues.csv",
            fail_on_unknown_issue_code=True,
        ),
    )
    state_boundary = None
    if args.load_classified is not None:
        return _resume_at_name_matching(args, logger)
    if not args.no_state_boundary:
        state_boundary = _run_stage(
            args.console_progress,
            "state_boundary",
            lambda: read_state_boundaries(args.county_path, args.state_reference_path, state_code=state_code),
        )
    gdb_path, gdb_skip_ranges = resolve_production_gdb(args, work_dir, logger)

    def _build_parcel_table():
        return build_parcel_table(
            gdb_path,
            args.county_path,
            args.tribal_path,
            args.pad_path,
            parcel_columns=("FIPS", "PARCELAPN"),
            parcel_chunk_size=args.parcel_chunk_size,
            parcel_skip_ranges=_layer_skip_ranges(gdb_skip_ranges, "parcels", "Parcels"),
            point_skip_ranges=_layer_skip_ranges(gdb_skip_ranges, "Propertypoints", "PropertyPoints", "propertypoints"),
            logger=logger,
        )

    parcel_table = _run_stage(
        args.console_progress,
        "preprocessing_table",
        _build_parcel_table,
    )

    preprocessing_started = perf_counter()
    dataset = _run_stage(
        args.console_progress,
        "preprocessing_finalize",
        lambda: finalize_dataset(parcel_table, started=preprocessing_started, logger=logger),
    )

    orchestrator = default_ownership_pipeline_orchestrator()
    orchestrator.logger = logger
    classified = _run_stage(
        args.console_progress,
        "classification",
        lambda: orchestrator.classify_dataset(
            dataset,
            owner1_col="OWN1",
            owner2_col="OWN2",
            max_workers=args.max_classification_workers,
        ),
    )
    if args.save_classified is not None:
        _run_stage(
            args.console_progress,
            "classified_checkpoint_save",
            lambda: _save_classified(classified, args.save_classified),
        )
    matched = _run_stage(
        args.console_progress,
        "name_matching",
        lambda: orchestrator.match_dataset(classified, owner1_col="OWN1", owner2_col="OWN2"),
    )
    resolved = _run_stage(
        args.console_progress,
        "ownership_overrides",
        lambda: orchestrator.resolve_ownership_overrides(matched),
    )

    _run_stage(
        args.console_progress,
        "join_index_raster",
        lambda: rasterize_parcel_join_index(
            parcel_table, args.landcover_path, join_index_path, state_boundary=state_boundary
        ),
    )
    assert_join_index_raster_contract(join_index_path)
    _run_stage(
        args.console_progress,
        "landcover_crop",
        lambda: crop_landcover_to_join_index(args.landcover_path, join_index_path, cropped_landcover_path),
    )

    distributed = _run_stage(
        args.console_progress,
        "landcover_distribution",
        lambda: orchestrator.apply_landcover_distributions(
            resolved,
            parcel_raster_path=join_index_path,
            landcover_raster_path=cropped_landcover_path,
        ),
    )
    final_output = _run_stage(
        args.console_progress,
        "final_output_table",
        lambda: orchestrator.build_final_output_table(distributed),
    )
    assert_final_output_table_contract(final_output)
    _run_stage(
        args.console_progress,
        "final_output_write",
        lambda: final_output.table.to_csv(final_table_path, index=False),
    )

    _run_stage(
        args.console_progress,
        "encoded_raster",
        lambda: build_encoded_ownership_landcover_raster(
            resolved,
            join_index_raster_path=join_index_path,
            landcover_raster_path=cropped_landcover_path,
            pad_path=args.pad_path,
            tribal_path=args.tribal_path,
            owncd_raster_path=owncd_raster_path,
            encoded_raster_path=encoded_raster_path,
        ),
    )
    assert_encoded_ownership_landcover_raster_contract(encoded_raster_path)
    logger.flush()

    _run_stage(
        args.console_progress,
        "state_packaging",
        lambda: write_state_output_package(
            zip_path,
            final_table_path=final_table_path,
            join_index_path=join_index_path,
            encoded_raster_path=encoded_raster_path,
            log_path=log_path,
        ),
    )

    _print_progress(args.console_progress, "local_run", "completed", zip_path=zip_path)
    print(zip_path)
    return 0


def write_state_output_package(
    zip_path: Path,
    *,
    final_table_path: Path,
    join_index_path: Path,
    encoded_raster_path: Path,
    log_path: Path,
) -> Path:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (final_table_path, join_index_path, encoded_raster_path, log_path):
            archive.write(path, arcname=path.name)
    return zip_path


if __name__ == "__main__":
    raise SystemExit(main())
