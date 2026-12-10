from __future__ import annotations

from pathlib import Path
import runpy

import numpy as np
import pytest

from ownership_interpolated_enhancement import build_structured_logger, fill_unknown_forest, score_fill
from ownership_interpolated_enhancement.idw import DONOR_CLASSES, TARGET_CLASSES, idw_fill_block

from synthetic_rasters import read_array, write_class_raster

REPO_ROOT = Path(__file__).resolve().parents[4]


def brute_force_fill(block: np.ndarray, power: float, max_distance_px: int) -> np.ndarray:
    filled = block.copy()
    donor_rows, donor_cols = np.nonzero(np.isin(block, DONOR_CLASSES))
    for row, col in zip(*np.nonzero(np.isin(block, TARGET_CLASSES))):
        distance = np.hypot(donor_rows - row, donor_cols - col)
        near = distance <= max_distance_px
        if not near.any():
            continue
        weights = {
            value: float(np.sum(distance[near & (block[donor_rows, donor_cols] == value)] ** -power))
            for value in DONOR_CLASSES
        }
        filled[row, col] = max(DONOR_CLASSES, key=lambda value: (weights[value], -value))
    return filled


def random_block(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=np.uint8)
    probabilities = np.array([0.02, 0.15, 0.1, 0.1, 0.05, 0.03, 0.02, 0.1, 0.08, 0.15, 0.05, 0.15])
    return rng.choice(values, size=(40, 50), p=probabilities / probabilities.sum())


@pytest.mark.parametrize(
    "seed, power, max_distance_px",
    [(1, 2.0, 8), (2, 1.0, 15), (3, 3.0, 60), (4, 2.0, 1)],
)
def test_fft_fill_matches_brute_force(seed: int, power: float, max_distance_px: int) -> None:
    block = random_block(seed)

    expected = brute_force_fill(block, power, max_distance_px)
    got = idw_fill_block(block, power, max_distance_px)

    assert expected.tolist() == got.tolist()


def test_ties_take_the_lowest_class_and_far_targets_stay_unfilled() -> None:
    block = np.zeros((1, 9), dtype=np.uint8)
    block[0, 0], block[0, 2], block[0, 1] = 2, 1, 7
    block[0, 8] = 11

    got = idw_fill_block(block, 2.0, 3)

    assert [1, 1] == [got[0, 1], got[0, 2]]
    assert 11 == got[0, 8]


def test_federal_and_tribal_never_donate_or_change() -> None:
    block = np.full((1, 9), 9, dtype=np.uint8)
    block[0, 0], block[0, 1], block[0, 3], block[0, 6] = 3, 6, 7, 4

    got = idw_fill_block(block, 2.0, 8)

    expected = [3, 6, 4, 4]
    assert expected == [got[0, 0], got[0, 1], got[0, 3], got[0, 6]]


def test_non_donor_classes_never_donate_or_change() -> None:
    block = np.full((5, 5), 9, dtype=np.uint8)
    block[2, 2] = 7
    block[0, 0], block[4, 4] = 10, 0

    got = idw_fill_block(block, 2.0, 4)

    assert block.tolist() == got.tolist()


def test_tiled_run_equals_single_block_run_and_keeps_known_pixels(tmp_path: Path) -> None:
    block = random_block(7)
    input_path = write_class_raster(tmp_path / "in.tif", block)
    logger = build_structured_logger(tmp_path / "log.json")

    fill_unknown_forest(input_path, tmp_path / "one.tif", logger, max_distance_px=12, tile_size=1000)
    counts = fill_unknown_forest(input_path, tmp_path / "tiled.tif", logger, max_distance_px=12, tile_size=16)

    expected = read_array(tmp_path / "one.tif")
    got = read_array(tmp_path / "tiled.tif")
    known = ~np.isin(block, TARGET_CLASSES)
    assert expected.tolist() == got.tolist()
    assert block[known].tolist() == got[known].tolist()
    assert counts["target_pixels"] == counts["filled_pixels"] + counts["unfilled_pixels"]
    assert not (tmp_path / "tiled.tif.partial").exists()


def test_worker_pool_equals_single_process(tmp_path: Path) -> None:
    input_path = write_class_raster(tmp_path / "in.tif", random_block(9))
    logger = build_structured_logger(tmp_path / "log.json")

    expected_counts = fill_unknown_forest(input_path, tmp_path / "one.tif", logger, max_distance_px=10, tile_size=16)
    got_counts = fill_unknown_forest(input_path, tmp_path / "pool.tif", logger, max_distance_px=10, tile_size=16, workers=2)

    assert expected_counts == got_counts
    assert read_array(tmp_path / "one.tif").tolist() == read_array(tmp_path / "pool.tif").tolist()


def test_window_uses_donors_outside_the_window(tmp_path: Path) -> None:
    block = np.full((10, 20), 9, dtype=np.uint8)
    block[:, :10] = 4
    block[5, 12] = 7
    input_path = write_class_raster(tmp_path / "in.tif", block)
    logger = build_structured_logger(tmp_path / "log.json")

    fill_unknown_forest(input_path, tmp_path / "out.tif", logger, max_distance_px=6, window=(11, 0, 9, 10))

    got = read_array(tmp_path / "out.tif")
    assert (10, 9) == got.shape
    assert 4 == got[5, 1]


def test_existing_output_is_refused_without_overwrite(tmp_path: Path) -> None:
    input_path = write_class_raster(tmp_path / "in.tif", random_block(1))
    logger = build_structured_logger(tmp_path / "log.json")
    fill_unknown_forest(input_path, tmp_path / "out.tif", logger, max_distance_px=4)

    with pytest.raises(Exception, match="exists"):
        fill_unknown_forest(input_path, tmp_path / "out.tif", logger, max_distance_px=4)


def test_score_counts_correct_wrong_and_unfilled(tmp_path: Path) -> None:
    truth = np.zeros((1, 4), dtype=np.uint8)
    truth[0] = [1, 1, 4, 0]
    filled = np.array([[1, 2, 11, 9]], dtype=np.uint8)
    truth_path = write_class_raster(tmp_path / "truth.tif", truth)
    filled_path = write_class_raster(tmp_path / "filled.tif", filled)

    got = score_fill(filled_path, truth_path)

    assert 3 == got["scored_pixels"]
    assert 1 / 3 == got["accuracy"]
    assert 0.5 == got["recall_by_class"][1]
    assert [1, 1, 0, 0, 0] == got["confusion_matrix"][0]
    assert [0, 0, 0, 0, 1] == got["confusion_matrix"][2]


def test_runner_fills_and_scores(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    truth = np.zeros((10, 10), dtype=np.uint8)
    truth[4, 4] = 4
    block = np.full((10, 10), 4, dtype=np.uint8)
    block[4, 4] = 11
    input_path = write_class_raster(tmp_path / "validation.tif", block)
    truth_path = write_class_raster(tmp_path / "truth.tif", truth)
    runner = runpy.run_path(str(REPO_ROOT / "run_interpolate_unknown_forest.py"))

    code = runner["main"](
        ["--input-path", str(input_path), "--output-dir", str(tmp_path / "out"), "--truth", str(truth_path),
         "--max-distance-px", "5"]
    )

    assert 0 == code
    assert '"accuracy": 1.0' in capsys.readouterr().out
