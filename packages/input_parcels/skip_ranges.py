from __future__ import annotations

from multiprocessing import get_context
from pathlib import Path

import geopandas as gpd
import pyogrio

from .log_events import LogDefinitions, PACKAGE_NAME, StructuredLogger


def layer_skip_ranges(skip_ranges: dict[str, list[tuple[int, int]]], *layer_candidates: str) -> list[tuple[int, int]] | None:
    """Return the skip ranges for the first candidate layer name present in the scan result."""
    for layer_name in layer_candidates:
        if layer_name in skip_ranges:
            return skip_ranges[layer_name]
    return None


def find_gdb_skip_ranges(
    gdb_path: Path,
    *,
    logger: StructuredLogger,
    chunk_size: int = 25_000,
    window_size: int = 1_024,
    probe_timeout_seconds: float | None = 2.0,
) -> dict[str, list[tuple[int, int]]]:
    layer_names = [str(layer[0]) for layer in pyogrio.list_layers(str(gdb_path))]
    logger.emit(
        LogDefinitions.GDB_PREP_STARTED, stage_name="preprocessing", source_package=PACKAGE_NAME,
        details={
            "source_path": str(gdb_path), "layer_names": layer_names, "chunk_size": chunk_size,
            "window_size": window_size, "small_probe_timeout_seconds": probe_timeout_seconds,
        },
    )
    logger.flush()
    skip_ranges: dict[str, list[tuple[int, int]]] = {}
    skipped_row_count = 0
    for layer_name in layer_names:
        feature_count = int(pyogrio.read_info(str(gdb_path), layer=layer_name)["features"])
        bad_ranges = _scan_layer_bad_ranges(gdb_path, layer_name, feature_count, chunk_size, window_size, probe_timeout_seconds, logger)
        if not bad_ranges:
            continue
        skip_ranges[layer_name] = bad_ranges
        for start, stop in bad_ranges:
            skipped_row_count += stop - start
            logger.emit(
                LogDefinitions.GDB_PREP_RANGE_SKIPPED, stage_name="preprocessing", source_package=PACKAGE_NAME,
                details={
                    "source_path": str(gdb_path), "layer_name": layer_name, "row_start": start, "row_stop": stop,
                    "row_count": stop - start, "small_probe_timeout_seconds": probe_timeout_seconds,
                },
            )
    logger.emit(
        LogDefinitions.GDB_PREP_COMPLETED, stage_name="preprocessing", source_package=PACKAGE_NAME,
        details={
            "source_path": str(gdb_path), "prepared_path": str(gdb_path),
            "used_repaired_copy": False, "skipped_row_count": skipped_row_count,
        },
    )
    logger.flush()
    return skip_ranges


def _scan_layer_bad_ranges(
    gdb_path: Path,
    layer_name: str,
    feature_count: int,
    chunk_size: int,
    window_size: int,
    probe_timeout_seconds: float | None,
    logger: StructuredLogger,
    *,
    scan_start: int = 0,
    scan_stop: int | None = None,
) -> list[tuple[int, int]]:
    bad_ranges: list[tuple[int, int]] = []
    scan_stop = feature_count if scan_stop is None else min(feature_count, scan_stop)
    scoped_feature_count = max(0, scan_stop - scan_start)
    total_chunks = max(1, (scoped_feature_count + max(1, chunk_size) - 1) // max(1, chunk_size))
    chunks_scanned = 0
    for chunk_start in range(scan_start, scan_stop, chunk_size):
        chunk_stop = min(scan_stop, chunk_start + chunk_size)
        chunk_readable = _can_read(gdb_path, layer_name, chunk_start, chunk_stop, None)
        if not chunk_readable:
            logger.emit(
                LogDefinitions.GDB_PREP_SCAN_FAILED, stage_name="preprocessing", source_package=PACKAGE_NAME,
                details={
                    "source_path": str(gdb_path), "layer_name": layer_name, "chunk_start": chunk_start,
                    "chunk_stop": chunk_stop, "small_probe_timeout_seconds": probe_timeout_seconds,
                },
            )
            bad_ranges.extend(_scan_failed_chunk_windows(gdb_path, layer_name, chunk_start, chunk_stop, window_size, probe_timeout_seconds, logger))
        chunks_scanned += 1
        rows_assessed = max(0, chunk_stop - scan_start)
        logger.emit(
            LogDefinitions.GDB_PREP_SCAN_PROGRESS,
            stage_name="preprocessing",
            source_package=PACKAGE_NAME,
            details={
                "source_path": str(gdb_path),
                "layer_name": layer_name,
                "chunk_start": chunk_start,
                "chunk_stop": chunk_stop,
                "chunks_scanned": chunks_scanned,
                "total_chunks": total_chunks,
                "rows_assessed": rows_assessed,
                "feature_count": feature_count,
                "scope_row_count": scoped_feature_count,
                "file_percent_complete": round((chunk_stop / feature_count) * 100, 4) if feature_count else 100.0,
                "scope_percent_complete": round((rows_assessed / scoped_feature_count) * 100, 4) if scoped_feature_count else 100.0,
                "chunk_readable": chunk_readable,
            },
        )
        logger.flush()
    logger.flush()
    return bad_ranges


def _scan_failed_chunk_windows(
    gdb_path: Path,
    layer_name: str,
    chunk_start: int,
    chunk_stop: int,
    window_size: int,
    probe_timeout_seconds: float | None,
    logger: StructuredLogger,
) -> list[tuple[int, int]]:
    bad_ranges: list[tuple[int, int]] = []
    total_windows = max(1, ((chunk_stop - chunk_start) + max(1, window_size) - 1) // max(1, window_size))
    windows_scanned = 0
    for window_start in range(chunk_start, chunk_stop, window_size):
        window_stop = min(chunk_stop, window_start + window_size)
        window_readable, window_timed_out = _run_probe(
            gdb_path,
            layer_name,
            window_start,
            window_stop,
            timeout_seconds=probe_timeout_seconds,
        )
        windows_scanned += 1
        logger.emit(
            LogDefinitions.GDB_PREP_WINDOW_PROGRESS,
            stage_name="preprocessing",
            source_package=PACKAGE_NAME,
            details={
                "source_path": str(gdb_path),
                "layer_name": layer_name,
                "chunk_start": chunk_start,
                "chunk_stop": chunk_stop,
                "window_start": window_start,
                "window_stop": window_stop,
                "windows_scanned": windows_scanned,
                "total_windows": total_windows,
                "chunk_percent_complete": round((windows_scanned / total_windows) * 100, 4),
                "window_readable": window_readable,
                "window_timed_out": window_timed_out,
            },
        )
        if not window_readable:
            _append_range(bad_ranges, window_start, window_stop)
    return bad_ranges or [(chunk_start, chunk_stop)]


def _can_read(gdb_path: Path, layer_name: str, start: int, stop: int, timeout_seconds: float | None) -> bool:
    return _run_probe(gdb_path, layer_name, start, stop, timeout_seconds=timeout_seconds)[0]


def _append_range(ranges: list[tuple[int, int]], start: int, stop: int) -> None:
    if ranges and ranges[-1][1] >= start:
        ranges[-1] = (ranges[-1][0], max(ranges[-1][1], stop))
        return
    ranges.append((start, stop))


def _run_probe(
    gdb_path: Path,
    layer_name: str,
    start: int,
    stop: int,
    *,
    timeout_seconds: float | None,
) -> tuple[bool, bool]:
    if timeout_seconds is None:
        return _run_probe_inline(gdb_path, layer_name, start, stop)
    context = get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_run_probe_worker, args=(str(gdb_path), layer_name, start, stop, child))
    process.start()
    child.close()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join()
        parent.close()
        return False, True
    result = parent.recv() if parent.poll() else (False, False)
    parent.close()
    return result


def _run_probe_inline(
    gdb_path: Path,
    layer_name: str,
    start: int,
    stop: int,
) -> tuple[bool, bool]:
    try:
        gpd.read_file(str(gdb_path), layer=layer_name, engine="pyogrio", rows=slice(start, stop))
        return True, False
    except Exception:
        return False, False


def _run_probe_worker(
    gdb_path: str,
    layer_name: str,
    start: int,
    stop: int,
    connection,
) -> None:
    try:
        connection.send(_run_probe_inline(Path(gdb_path), layer_name, start, stop))
    except Exception:
        connection.send((False, False))
    finally:
        connection.close()
