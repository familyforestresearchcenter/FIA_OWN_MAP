from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from importlib.resources import files
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import rasterio
from rasterio.windows import Window

from ownership_pipeline.encoding_resources import final_encoded_codes

from .logging import (
    PACKAGE_NAME,
    EnhancementMetricNames,
    LogDefinition,
    LogDefinitions,
    StructuredLogger,
    operation_timer,
    stage_timer,
)


STAGE_NAME = "collapse_forest_raster"
NODATA_VALUE = 0
LUT_SIZE = 256
UNKNOWN_FOREST_GROUP = "Unknown Forest"
MISSING_ATTRIBUTES_OWNERSHIP_CODE = -99
NO_PARCEL_COVERAGE_OWNERSHIP_CODE = -98
NON_FOREST_NAME = "Non Forest"
WATER_NAME = "Water"
UNKNOWN_MISSING_ATTRIBUTES_NAME = "Unknown Forest (Missing Attributes)"
UNKNOWN_NO_PARCEL_COVERAGE_NAME = "Unknown Forest (No Parcel Coverage)"
OWNER_FOREST_NAMES = (
    "Family Forest",
    "Corporate Forest",
    "Federal Forest",
    "State Forest",
    "Local Forest",
    "Tribal Forest",
)
DICTIONARY_HEADER = ("Class_Value", "Map_Class", "Color", "Source_Raster_Values")
WINDOW_TARGET_PIXELS = 8_000_000
OUTPUT_BLOCK_SIZE = 512


class CollapseError(Exception):
    """Base error carrying the log definition and bounded details used by the stage boundary."""

    definition: LogDefinition = LogDefinitions.COLLAPSE_STAGE_FAILED

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


class CollapseClassMapError(CollapseError):
    definition = LogDefinitions.COLLAPSE_CLASS_MAP_INVALID


class CollapseInputError(CollapseError):
    definition = LogDefinitions.COLLAPSE_INPUT_INVALID


class CollapseOutputExistsError(CollapseError):
    definition = LogDefinitions.COLLAPSE_OUTPUT_EXISTS


class CollapseUnmappedValueError(CollapseError):
    definition = LogDefinitions.COLLAPSE_UNMAPPED_VALUES


class CollapseCountMismatchError(CollapseError):
    definition = LogDefinitions.COLLAPSE_COUNT_MISMATCH


class CollapseNodataMismatchError(CollapseError):
    definition = LogDefinitions.COLLAPSE_NODATA_MISMATCH


@dataclass(frozen=True, slots=True)
class ClassDefinition:
    value: int
    name: str
    color: str


@dataclass(frozen=True, slots=True)
class CollapseLut:
    lut: np.ndarray
    classes: tuple[ClassDefinition, ...]
    source_values: dict[int, tuple[int, ...]]

    def dictionary_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "Class_Value": definition.value,
                "Map_Class": definition.name,
                "Color": definition.color,
                "Source_Raster_Values": ";".join(str(value) for value in self.source_values[definition.value]),
            }
            for definition in self.classes
        ]


def load_class_definitions() -> tuple[ClassDefinition, ...]:
    path = Path(str(files("ownership_interpolated_enhancement").joinpath("package_data", "collapsed_forest_classes.json")))
    payload = json.loads(path.read_text(encoding="utf-8"))
    return tuple(
        ClassDefinition(value=int(item["value"]), name=str(item["name"]), color=str(item["color"]))
        for item in payload["classes"]
    )


def build_collapse_lut(
    final_codes: Any = None,
    class_definitions: tuple[ClassDefinition, ...] | None = None,
) -> CollapseLut:
    """Build the 256-entry uint8 lookup table from the public final encoded payload.

    Unmapped raster values and nodata (0) stay 0. Any payload row that cannot be mapped raises.
    """
    codes = tuple(final_encoded_codes() if final_codes is None else final_codes)
    classes = tuple(load_class_definitions() if class_definitions is None else class_definitions)
    value_by_name: dict[str, int] = {}
    for definition in classes:
        if not 1 <= definition.value < LUT_SIZE:
            raise CollapseClassMapError(f"Class value out of uint8 range: {definition.value}")
        if definition.name in value_by_name:
            raise CollapseClassMapError(f"Duplicate class name: {definition.name}")
        value_by_name[definition.name] = definition.value
    if len({definition.value for definition in classes}) != len(classes):
        raise CollapseClassMapError("Duplicate class value in class definitions.")
    required_names = (
        *OWNER_FOREST_NAMES,
        UNKNOWN_MISSING_ATTRIBUTES_NAME,
        UNKNOWN_NO_PARCEL_COVERAGE_NAME,
        NON_FOREST_NAME,
        WATER_NAME,
    )
    missing_names = [name for name in required_names if name not in value_by_name]
    if missing_names:
        raise CollapseClassMapError(f"Class definitions are missing required classes: {missing_names}")

    lut = np.zeros(LUT_SIZE, dtype=np.uint8)
    seen_codes: set[int] = set()
    for row in codes:
        raster_code = int(row["raster_code"])
        if not 1 <= raster_code < LUT_SIZE:
            raise CollapseClassMapError(f"Raster code out of uint8 range: {raster_code}")
        if raster_code in seen_codes:
            raise CollapseClassMapError(f"Duplicate raster code in payload: {raster_code}")
        seen_codes.add(raster_code)
        group = str(row["curated_symbology_group"])
        if not bool(row["is_forested"]):
            if group not in (NON_FOREST_NAME, WATER_NAME):
                raise CollapseClassMapError(
                    f"Non-forest raster code {raster_code} has unsupported group {group!r}."
                )
            class_name = group
        elif group == UNKNOWN_FOREST_GROUP:
            ownership_code = int(row["ownership_code"])
            if ownership_code == MISSING_ATTRIBUTES_OWNERSHIP_CODE:
                class_name = UNKNOWN_MISSING_ATTRIBUTES_NAME
            elif ownership_code == NO_PARCEL_COVERAGE_OWNERSHIP_CODE:
                class_name = UNKNOWN_NO_PARCEL_COVERAGE_NAME
            else:
                raise CollapseClassMapError(
                    f"Unknown Forest raster code {raster_code} has unsupported ownership code {ownership_code}."
                )
        elif group in OWNER_FOREST_NAMES:
            class_name = group
        else:
            raise CollapseClassMapError(f"Forest raster code {raster_code} has unsupported group {group!r}.")
        lut[raster_code] = value_by_name[class_name]

    source_values = {
        definition.value: tuple(int(code) for code in np.flatnonzero(lut == definition.value))
        for definition in classes
    }
    lut.setflags(write=False)
    return CollapseLut(lut=lut, classes=classes, source_values=source_values)


def write_collapse_dictionary(path: Path, collapse_lut: CollapseLut) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DICTIONARY_HEADER)
        writer.writeheader()
        writer.writerows(collapse_lut.dictionary_rows())
    return path


def collapse_encoded_raster(
    input_path: Path,
    output_path: Path,
    logger: StructuredLogger,
    *,
    overwrite: bool = False,
    dictionary_path: Path | None = None,
    final_codes: Any = None,
    class_definitions: tuple[ClassDefinition, ...] | None = None,
    progress_every_n_windows: int = 500,
) -> dict[int, int]:
    """Collapse the encoded raster to forest classes and return pixel counts keyed by class value.

    The output is written to a partial file, verified against the input, and only then moved into place.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    dictionary_path = Path(dictionary_path) if dictionary_path is not None else output_path.with_name(
        f"{output_path.stem}_dictionary.csv"
    )
    partial_path = output_path.with_name(f"{output_path.name}.partial")
    with stage_timer(
        logger,
        STAGE_NAME,
        details={"input_path": input_path, "output_path": output_path, "overwrite": overwrite},
    ):
        _check_paths(input_path, output_path, dictionary_path, overwrite=overwrite)
        with operation_timer(logger, STAGE_NAME, "build_lut"):
            collapse_lut = build_collapse_lut(final_codes, class_definitions)
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            partial_path.unlink(missing_ok=True)
            with operation_timer(logger, STAGE_NAME, "collapse_pass"):
                input_counts, window_count = _write_collapsed(
                    input_path, partial_path, collapse_lut, logger, progress_every_n_windows
                )
            with operation_timer(logger, STAGE_NAME, "verify_output"):
                class_counts = _verify_output(input_path, partial_path, collapse_lut, input_counts)
        except Exception:
            if partial_path.exists():
                partial_path.unlink()
                logger.emit(
                    LogDefinitions.COLLAPSE_PARTIAL_OUTPUT_REMOVED,
                    stage_name=STAGE_NAME,
                    source_package=PACKAGE_NAME,
                    details={"partial_path": partial_path},
                )
            raise
        os.replace(partial_path, output_path)
        with operation_timer(logger, STAGE_NAME, "write_dictionary"):
            write_collapse_dictionary(dictionary_path, collapse_lut)
        nodata_count = int(input_counts[NODATA_VALUE])
        logger.metric(
            STAGE_NAME,
            EnhancementMetricNames.PIXEL_COUNT,
            int(sum(class_counts.values())),
            unit="pixels",
            source_package=PACKAGE_NAME,
        )
        logger.metric(
            STAGE_NAME,
            EnhancementMetricNames.NODATA_PIXEL_COUNT,
            nodata_count,
            unit="pixels",
            source_package=PACKAGE_NAME,
        )
        logger.metric(
            STAGE_NAME,
            EnhancementMetricNames.WINDOW_COUNT,
            window_count,
            unit="windows",
            source_package=PACKAGE_NAME,
        )
        logger.metric(
            STAGE_NAME,
            EnhancementMetricNames.CLASS_DISTRIBUTION,
            {definition.name: class_counts[definition.value] for definition in collapse_lut.classes},
            unit="pixels",
            source_package=PACKAGE_NAME,
            details={"dictionary_path": dictionary_path},
        )
    return class_counts


def _check_paths(input_path: Path, output_path: Path, dictionary_path: Path, *, overwrite: bool) -> None:
    if not input_path.is_file():
        raise CollapseInputError(f"Input raster does not exist: {input_path}", {"input_path": input_path})
    if input_path.resolve() == output_path.resolve():
        raise CollapseInputError("Output path must differ from input path.", {"output_path": output_path})
    if not overwrite:
        existing = [path for path in (output_path, dictionary_path) if path.exists()]
        if existing:
            raise CollapseOutputExistsError(
                f"Output already exists; pass overwrite to replace: {existing[0]}",
                {"existing_paths": existing},
            )


def _iter_windows(source: Any) -> Iterator[Window]:
    block_rows, block_cols = source.block_shapes[0]
    if block_cols < source.width:
        for _, window in source.block_windows(1):
            yield window
        return
    rows_per_window = max(1, WINDOW_TARGET_PIXELS // source.width)
    rows_per_window = max(block_rows, rows_per_window // block_rows * block_rows)
    for row_off in range(0, source.height, rows_per_window):
        yield Window(0, row_off, source.width, min(rows_per_window, source.height - row_off))


def _output_profile(
    source: Any,
    width: int | None = None,
    height: int | None = None,
    transform: Any = None,
) -> dict[str, Any]:
    """Output profile; width/height/transform default to the source grid (set them to describe a cropped window)."""
    width = source.width if width is None else int(width)
    height = source.height if height is None else int(height)
    profile = source.profile.copy()
    profile.update(
        driver="GTiff", count=1, dtype="uint8", nodata=NODATA_VALUE, compress="zstd", tiled=True,
        width=width, height=height,
    )
    if transform is not None:
        profile["transform"] = transform
    if width < 16 or height < 16:
        profile["tiled"] = False
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
    else:
        if not source.profile.get("tiled"):
            profile["blockxsize"] = OUTPUT_BLOCK_SIZE
            profile["blockysize"] = OUTPUT_BLOCK_SIZE
        profile["BIGTIFF"] = "IF_SAFER"
    return profile


def _validate_source(source: Any, input_path: Path) -> None:
    problems = []
    if source.count != 1:
        problems.append(f"expected 1 band, found {source.count}")
    if source.dtypes[0] != "uint8":
        problems.append(f"expected uint8, found {source.dtypes[0]}")
    if source.nodata != NODATA_VALUE:
        problems.append(f"expected nodata {NODATA_VALUE}, found {source.nodata}")
    if problems:
        raise CollapseInputError(
            f"Input raster violates the encoded raster contract: {'; '.join(problems)}",
            {"input_path": input_path, "problems": problems},
        )


def _write_collapsed(
    input_path: Path,
    partial_path: Path,
    collapse_lut: CollapseLut,
    logger: StructuredLogger,
    progress_every_n_windows: int,
) -> tuple[np.ndarray, int]:
    lut = collapse_lut.lut
    is_unmapped_value = lut == 0
    is_unmapped_value[NODATA_VALUE] = False
    input_counts = np.zeros(LUT_SIZE, dtype=np.int64)
    window_count = 0
    with rasterio.open(input_path) as source:
        _validate_source(source, input_path)
        with rasterio.open(partial_path, "w", **_output_profile(source)) as destination:
            for window in _iter_windows(source):
                block = source.read(1, window=window)
                counts = np.bincount(block.ravel(), minlength=LUT_SIZE)
                unmapped_values = np.flatnonzero(is_unmapped_value & (counts > 0))
                if unmapped_values.size:
                    raise CollapseUnmappedValueError(
                        f"Input raster contains values with no collapsed class: {unmapped_values.tolist()}",
                        {
                            "unmapped_values": unmapped_values.tolist(),
                            "window_pixel_counts": {int(value): int(counts[value]) for value in unmapped_values},
                            "window": {
                                "col_off": int(window.col_off),
                                "row_off": int(window.row_off),
                                "width": int(window.width),
                                "height": int(window.height),
                            },
                        },
                    )
                input_counts += counts
                destination.write(lut[block], 1, window=window)
                window_count += 1
                if progress_every_n_windows > 0 and window_count % progress_every_n_windows == 0:
                    logger.emit(
                        LogDefinitions.COLLAPSE_PROGRESS,
                        stage_name=STAGE_NAME,
                        source_package=PACKAGE_NAME,
                        details={"window_count": window_count, "pixels_processed": int(input_counts.sum())},
                    )
    return input_counts, window_count


def _verify_output(
    input_path: Path,
    output_path: Path,
    collapse_lut: CollapseLut,
    input_counts: np.ndarray,
) -> dict[int, int]:
    lut = collapse_lut.lut
    output_counts = np.zeros(LUT_SIZE, dtype=np.int64)
    with rasterio.open(input_path) as source, rasterio.open(output_path) as output:
        if output.nodata != source.nodata or output.dtypes[0] != "uint8":
            raise CollapseNodataMismatchError(
                f"Output nodata/dtype differs: expected nodata {source.nodata} uint8, "
                f"got nodata {output.nodata} {output.dtypes[0]}.",
                {"expected_nodata": source.nodata, "got_nodata": output.nodata},
            )
        if (
            (output.width, output.height) != (source.width, source.height)
            or output.transform != source.transform
            or output.crs != source.crs
        ):
            raise CollapseInputError(
                "Output grid differs from input grid.",
                {"expected_size": [source.width, source.height], "got_size": [output.width, output.height]},
            )
        for window in _iter_windows(source):
            source_block = source.read(1, window=window)
            output_block = output.read(1, window=window)
            if not np.array_equal(lut[source_block], output_block):
                raise CollapseCountMismatchError(
                    "Output pixels differ from the lookup of input pixels.",
                    {"row_off": int(window.row_off), "col_off": int(window.col_off)},
                )
            if not np.array_equal(source_block == NODATA_VALUE, output_block == NODATA_VALUE):
                raise CollapseNodataMismatchError(
                    "Nodata pixel locations differ between input and output.",
                    {"row_off": int(window.row_off), "col_off": int(window.col_off)},
                )
            output_counts += np.bincount(output_block.ravel(), minlength=LUT_SIZE)

    expected = np.zeros(LUT_SIZE, dtype=np.int64)
    expected[NODATA_VALUE] = input_counts[NODATA_VALUE]
    for class_value, source_codes in collapse_lut.source_values.items():
        expected[class_value] = int(input_counts[list(source_codes)].sum()) if source_codes else 0
    mismatched = np.flatnonzero(expected != output_counts)
    if mismatched.size:
        raise CollapseCountMismatchError(
            f"Output counts differ from input counts for values {mismatched.tolist()}.",
            {
                "expected_counts": {int(v): int(expected[v]) for v in mismatched},
                "got_counts": {int(v): int(output_counts[v]) for v in mismatched},
            },
        )
    return {definition.value: int(output_counts[definition.value]) for definition in collapse_lut.classes}
