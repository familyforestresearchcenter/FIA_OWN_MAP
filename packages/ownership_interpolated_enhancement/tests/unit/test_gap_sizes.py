from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from ownership_interpolated_enhancement import (
    SizeDistribution,
    ValidationInputError,
    ValidationOutputExistsError,
    build_structured_logger,
    load_size_distribution,
    measure_unknown_gap_sizes,
)
from ownership_interpolated_enhancement.gap_sizes import BIN_EDGES
from synthetic_rasters import write_class_raster


def reference_bins(array: np.ndarray) -> tuple[list[int], list[int]]:
    """Whole-array labelling (no bands) binned with the module's edges."""
    labels, count = ndimage.label(np.isin(array, (7, 8)), structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    index = np.searchsorted(BIN_EDGES, sizes, side="right") - 1
    counts = np.bincount(index, minlength=len(BIN_EDGES) - 1)
    pixels = np.bincount(index, weights=sizes, minlength=len(BIN_EDGES) - 1).astype(np.int64)
    return counts.tolist(), pixels.tolist()


def measured_bins(distribution: dict) -> tuple[list[int], list[int]]:
    return (
        [b["component_count"] for b in distribution["bins"]],
        [b["pixel_count"] for b in distribution["bins"]],
    )


def seam_array() -> np.ndarray:
    array = np.full((8, 8), 9, dtype=np.uint8)
    array[0:6, 2] = 7  # vertical bar of class 7 crossing any seam at row 3
    array[6, 3] = 8  # diagonal 8-neighbour of the bar end, merged because 7 and 8 are one gap
    array[7, 7] = 8  # isolated single pixel
    return array


@pytest.mark.parametrize("band_rows", [1, 2, 3, 5, 8, 100])
def test_seam_crossing_component_is_exact_for_any_band_height(tmp_path: Path, band_rows: int) -> None:
    path = write_class_raster(tmp_path / "c.tif", seam_array())
    logger = build_structured_logger(None)

    got = measure_unknown_gap_sizes(path, logger, band_rows=band_rows)

    assert 2 == got["component_count"]
    assert 8 == got["pixel_count"]
    assert 7 == got["largest_component_px"]
    assert ([1, 1] == [b["component_count"] for b in got["bins"] if b["component_count"]])
    assert [1, 7] == [b["pixel_count"] for b in got["bins"] if b["component_count"]]


@pytest.mark.parametrize("band_rows", [1, 2, 3, 7, 16, 64])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_raster_matches_unbanded_reference(tmp_path: Path, band_rows: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    array = rng.choice(np.array([1, 7, 8, 9], dtype=np.uint8), size=(40, 33), p=[0.4, 0.3, 0.15, 0.15])
    path = write_class_raster(tmp_path / "c.tif", array)

    got = measure_unknown_gap_sizes(path, build_structured_logger(None), band_rows=band_rows)

    expected = reference_bins(array)
    assert expected == measured_bins(got)


def test_window_measures_only_the_window_and_writes_json(tmp_path: Path) -> None:
    array = seam_array()
    path = write_class_raster(tmp_path / "c.tif", array)
    out_path = tmp_path / "dist.json"

    got = measure_unknown_gap_sizes(path, build_structured_logger(None), (2, 0, 6, 4), out_path=out_path, band_rows=2)

    expected = reference_bins(array[0:4, 2:8])
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert expected == measured_bins(got)
    assert [2, 0, 6, 4] == got["window"]
    assert got == written
    assert not Path(got["source"]).is_absolute()
    assert not (tmp_path / "dist.json.partial").exists()


def test_measured_file_round_trips_into_a_size_distribution(tmp_path: Path) -> None:
    path = write_class_raster(tmp_path / "c.tif", seam_array())
    out_path = tmp_path / "dist.json"
    measure_unknown_gap_sizes(path, build_structured_logger(None), out_path=out_path)

    got = load_size_distribution(out_path)

    assert [1, 3] == got.min_px.tolist()
    assert [3, 10] == got.max_px.tolist()
    assert [1 / 8, 7 / 8] == got.pixel_share.tolist()


def test_output_exists_is_refused_unless_overwrite(tmp_path: Path) -> None:
    path = write_class_raster(tmp_path / "c.tif", seam_array())
    out_path = tmp_path / "dist.json"
    out_path.write_text("existing", encoding="utf-8")

    with pytest.raises(ValidationOutputExistsError):
        measure_unknown_gap_sizes(path, build_structured_logger(None), out_path=out_path)
    got_untouched = out_path.read_text(encoding="utf-8")
    measure_unknown_gap_sizes(path, build_structured_logger(None), out_path=out_path, overwrite=True)

    assert "existing" == got_untouched
    assert "gap_size_distribution" == json.loads(out_path.read_text(encoding="utf-8"))["kind"]


@pytest.mark.parametrize(
    "window",
    [(0, 0, 9, 8), (-1, 0, 4, 4), (0, 0, 0, 4)],
    ids=["too_wide", "negative_offset", "empty"],
)
def test_invalid_window_is_rejected(tmp_path: Path, window: tuple[int, int, int, int]) -> None:
    path = write_class_raster(tmp_path / "c.tif", seam_array())

    with pytest.raises(ValidationInputError):
        measure_unknown_gap_sizes(path, build_structured_logger(None), window)


def test_stage_failure_is_logged_once_with_its_own_code(tmp_path: Path) -> None:
    log_path = tmp_path / "log.json"

    with pytest.raises(ValidationInputError):
        measure_unknown_gap_sizes(tmp_path / "missing.tif", build_structured_logger(log_path))

    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert ["VALIDATION_INPUT_INVALID"] == [e["issue_code"] for e in log["events"]["ERROR"]]


def test_pixel_mass_per_bin_follows_pixel_share_when_drawn_by_count() -> None:
    distribution = SizeDistribution(
        source="test",
        min_px=np.array([1, 10, 100]),
        max_px=np.array([10, 100, 1001]),
        pixel_share=np.array([0.2, 0.3, 0.5]),
    )
    rng = np.random.default_rng(0)

    bins, areas = distribution.sample_patch_sizes(rng, 200_000, 1000)

    got = np.bincount(bins, weights=areas, minlength=3) / areas.sum()
    assert [0.2, 0.3, 0.5] == pytest.approx(got.tolist(), abs=0.02)
    assert areas.min() >= 1 and areas.max() <= 1000
    assert distribution.mean_patch_area(1000) == pytest.approx(float(areas.mean()), rel=0.03)


def test_bundled_default_distribution_is_normalized_and_sampling_respects_the_cap() -> None:
    distribution = load_size_distribution(None)
    rng = np.random.default_rng(0)

    areas = [distribution.sample_area(rng, 50) for _ in range(500)]

    assert "bundled_default" == distribution.source
    assert 1.0 == pytest.approx(float(distribution.pixel_share.sum()))
    assert 1 <= min(areas) and max(areas) <= 50
