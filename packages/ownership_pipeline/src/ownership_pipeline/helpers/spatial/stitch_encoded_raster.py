from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import array_bounds
from rasterio.windows import Window, subdivide
from shapely.geometry import box

from ...logging import LogDefinitions, PACKAGE_NAME, StructuredLogger, log_step_timing


def discover_state_encoded_rasters(state_output_root: str | Path) -> list[Path]:
    root = Path(state_output_root)
    rasters = []
    for state_dir in sorted(path for path in root.iterdir() if path.is_dir() and len(path.name) == 2 and path.name.isupper()):
        raster_path = state_dir / f"{state_dir.name}_Final_Encoded.tif"
        if raster_path.exists():
            rasters.append(raster_path)
    if not rasters:
        raise FileNotFoundError(f"No unpacked state encoded rasters found under {root}")
    return rasters


def stitch_encoded_state_rasters(
    encoded_raster_paths: list[str | Path],
    *,
    output_path: str | Path,
    logger: StructuredLogger | None = None,
    nodata: int = 0,
    max_fill_passes: int = 4,
    state_boundaries: gpd.GeoDataFrame | None = None,
    console_progress: bool = False,
) -> Path:
    raster_paths = [Path(path) for path in encoded_raster_paths]
    if not raster_paths:
        raise ValueError("At least one encoded raster path is required.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if logger is not None:
        logger.emit(
            LogDefinitions.STAGE_STARTED,
            stage_name="state_stitch",
            source_package=PACKAGE_NAME,
            details={"raster_count": len(raster_paths), "output_path": str(output_path)},
        )
        logger.flush()

    merge_elapsed = 0.0
    fill_elapsed = 0.0
    fill_stats: dict[str, int] = {"filled_pixel_count": 0, "passes_run": 0}

    with ExitStack() as stack:
        merge_paths = raster_paths
        if state_boundaries is not None:
            if state_boundaries.crs is None:
                raise ValueError("State boundaries must have a CRS.")
            if "STUSPS" not in state_boundaries:
                raise ValueError("State boundaries must include STUSPS state abbreviations.")
            states = [path.stem.removesuffix("_Final_Encoded") for path in raster_paths]
            missing = sorted(set(states) - set(state_boundaries["STUSPS"]))
            if missing:
                raise ValueError(f"Missing state boundaries for: {missing}")
            state_boundaries = state_boundaries.loc[state_boundaries["STUSPS"].isin(states)].copy()
            if state_boundaries.geometry.isna().any() or state_boundaries.geometry.is_empty.any():
                raise ValueError("State boundaries contain missing or empty geometries.")
            temp_dir = Path(stack.enter_context(TemporaryDirectory(prefix=".masked_states_", dir=output_path.parent)))
            merge_paths = []
            for state, path in zip(states, raster_paths, strict=True):
                started = perf_counter()
                masked_path = temp_dir / path.name
                stats = _mask_state_raster(
                    path,
                    masked_path,
                    state_boundaries.loc[state_boundaries["STUSPS"] == state],
                    nodata=nodata,
                )
                merge_paths.append(masked_path)
                if logger is not None:
                    log_step_timing(
                        logger,
                        stage_name="state_stitch",
                        step_name="state_boundary_mask",
                        elapsed_seconds=perf_counter() - started,
                        details={"state": state, **stats},
                    )
                    logger.flush()
                if console_progress:
                    print(f"[completed] state_boundary_mask | state={state} | {stats}", flush=True)
        sources = [stack.enter_context(rasterio.open(path)) for path in merge_paths]
        if state_boundaries is not None:
            state_boundaries = state_boundaries.to_crs(sources[0].crs)
        profile = sources[0].profile.copy()
        profile.update(driver="GTiff", count=1, dtype=sources[0].dtypes[0], nodata=nodata, compress="zstd", tiled=True)
        if sources[0].width < 16 or sources[0].height < 16:
            profile["tiled"] = False
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)

        started = perf_counter()
        merge(
            sources,
            nodata=nodata,
            dtype=sources[0].dtypes[0],
            method="max",
            dst_path=output_path,
            dst_kwds=profile,
        )
        merge_elapsed = perf_counter() - started

    if logger is not None:
        log_step_timing(
            logger,
            stage_name="state_stitch",
            step_name="mosaic_merge",
            elapsed_seconds=merge_elapsed,
            row_count=len(raster_paths),
        )
        logger.flush()
    if console_progress:
        print(f"[completed] mosaic_merge | elapsed_seconds={merge_elapsed:.2f}", flush=True)
    started = perf_counter()
    fill_stats = fill_seam_nodata_majority(
        output_path,
        nodata=nodata,
        max_passes=max_fill_passes,
        state_boundaries=state_boundaries,
        console_progress=console_progress,
    )
    fill_elapsed = perf_counter() - started

    coverage_stats = {}
    if state_boundaries is not None:
        started = perf_counter()
        coverage_stats = _audit_boundary_coverage(output_path, state_boundaries, nodata=nodata)
        if logger is not None:
            log_step_timing(
                logger,
                stage_name="state_stitch",
                step_name="boundary_coverage_audit",
                elapsed_seconds=perf_counter() - started,
                details=coverage_stats,
            )
            for name, value in coverage_stats.items():
                logger.metric("state_stitch", name, value, unit="pixels", source_package=PACKAGE_NAME)
            logger.flush()
        if console_progress:
            print(f"[coverage] {coverage_stats}", flush=True)
        if coverage_stats["outside_boundary_valid_pixel_count"]:
            raise ValueError(f"Stitched raster contains valid pixels outside state boundaries: {coverage_stats}")

    if logger is not None:
        logger.metric(
            "state_stitch",
            "filled_pixel_count",
            fill_stats["filled_pixel_count"],
            source_package=PACKAGE_NAME,
            details={"passes_run": fill_stats["passes_run"]},
        )
        log_step_timing(
            logger,
            stage_name="state_stitch",
            step_name="mosaic_gap_fill",
            elapsed_seconds=fill_elapsed,
            row_count=fill_stats["filled_pixel_count"],
        )
        logger.emit(
            LogDefinitions.STAGE_COMPLETED,
            stage_name="state_stitch",
            source_package=PACKAGE_NAME,
            details={
                "output_path": str(output_path),
                "filled_pixel_count": fill_stats["filled_pixel_count"],
                "passes_run": fill_stats["passes_run"],
                **coverage_stats,
            },
        )
        logger.flush()
    return output_path


def _boundary_mask(boundaries: gpd.GeoDataFrame, shape: tuple[int, int], transform) -> np.ndarray:
    extent = box(*array_bounds(*shape, transform))
    indexes = boundaries.sindex.query(extent, predicate="intersects")
    if len(indexes) == 0:
        return np.zeros(shape, dtype=bool)
    return rasterize(
        ((geometry, 1) for geometry in boundaries.geometry.iloc[indexes]),
        out_shape=shape,
        transform=transform,
        dtype="uint8",
    ).astype(bool)


def _mask_state_raster(
    source_path: Path,
    output_path: Path,
    boundaries: gpd.GeoDataFrame,
    *,
    nodata: int,
) -> dict[str, int]:
    removed = 0
    retained = 0
    with rasterio.open(source_path) as source:
        boundaries = boundaries.to_crs(source.crs)
        profile = source.profile.copy()
        profile.update(compress="zstd", nodata=nodata)
        with rasterio.open(output_path, "w", **profile) as destination:
            for window in subdivide(Window(0, 0, source.width, source.height), 2048, 2048):
                values = source.read(1, window=window)
                inside = _boundary_mask(boundaries, values.shape, source.window_transform(window))
                removed += int(((values != nodata) & ~inside).sum())
                retained += int(((values != nodata) & inside).sum())
                values[~inside] = nodata
                destination.write(values, 1, window=window)
    return {"removed_outside_state_pixels": removed, "retained_inside_state_pixels": retained}


def _audit_boundary_coverage(
    raster_path: Path, boundaries: gpd.GeoDataFrame, *, nodata: int
) -> dict[str, int]:
    missing = 0
    outside = 0
    with rasterio.open(raster_path) as source:
        for window in subdivide(Window(0, 0, source.width, source.height), 2048, 2048):
            values = source.read(1, window=window)
            inside = _boundary_mask(boundaries, values.shape, source.window_transform(window))
            missing += int(((values == nodata) & inside).sum())
            outside += int(((values != nodata) & ~inside).sum())
    return {
        "inside_boundary_nodata_pixel_count": missing,
        "outside_boundary_valid_pixel_count": outside,
    }


def fill_seam_nodata_majority(
    raster_path: str | Path,
    *,
    nodata: int = 0,
    max_passes: int = 4,
    state_boundaries: gpd.GeoDataFrame | None = None,
    console_progress: bool = False,
) -> dict[str, int]:
    raster_path = Path(raster_path)
    total_filled = 0
    passes_run = 0
    current_path = raster_path

    for pass_index in range(1, max_passes + 1):
        temp_path = raster_path.with_suffix(f".pass{pass_index}.tmp.tif")
        filled_this_pass = 0
        with rasterio.open(current_path) as source:
            profile = source.profile.copy()
            with rasterio.open(temp_path, "w", **profile) as destination:
                for window in subdivide(Window(0, 0, source.width, source.height), 2048, 2048):
                    expanded = source.read(
                        1,
                        window=Window(window.col_off - 1, window.row_off - 1, window.width + 2, window.height + 2),
                        boundless=True,
                        fill_value=nodata,
                    )
                    fill_mask = None
                    if state_boundaries is not None:
                        fill_mask = _boundary_mask(
                            state_boundaries,
                            (int(window.height), int(window.width)),
                            source.window_transform(window),
                        )
                    updated, changed = _fill_window_majority(expanded, nodata=nodata, fill_mask=fill_mask)
                    filled_this_pass += changed
                    destination.write(updated, 1, window=window)
        temp_path.replace(raster_path)
        total_filled += filled_this_pass
        passes_run = pass_index
        if console_progress:
            print(f"[completed] mosaic_gap_fill | pass={pass_index} | filled_pixel_count={filled_this_pass}", flush=True)
        if filled_this_pass == 0:
            break
        current_path = raster_path

    return {"filled_pixel_count": total_filled, "passes_run": passes_run}


def _fill_window_majority(
    expanded: np.ndarray, *, nodata: int, fill_mask: np.ndarray | None = None
) -> tuple[np.ndarray, int]:
    center = expanded[1:-1, 1:-1].copy()
    eligible = center == nodata
    if fill_mask is not None:
        eligible &= fill_mask
    if not eligible.any() or np.all(expanded == nodata):
        return center, 0
    neighbors = np.stack(
        [
            expanded[:-2, :-2],
            expanded[:-2, 1:-1],
            expanded[:-2, 2:],
            expanded[1:-1, :-2],
            expanded[1:-1, 2:],
            expanded[2:, :-2],
            expanded[2:, 1:-1],
            expanded[2:, 2:],
        ],
        axis=0,
    )
    valid = neighbors != nodata
    bridge = (
        (valid[1] & valid[6])
        | (valid[3] & valid[4])
        | (valid[0] & valid[7])
        | (valid[2] & valid[5])
    )
    targets = np.argwhere(eligible & bridge)
    changes = 0
    for row, col in targets:
        values = neighbors[:, row, col]
        values = values[values != nodata]
        if values.size == 0:
            continue
        counts = np.bincount(values.astype(np.int16), minlength=256)
        counts[nodata] = 0
        fill_value = int(counts.argmax())
        if fill_value == nodata or counts[fill_value] == 0:
            continue
        center[row, col] = fill_value
        changes += 1
    return center, changes
