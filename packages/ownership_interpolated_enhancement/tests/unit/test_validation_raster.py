from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy import ndimage

import ownership_interpolated_enhancement.validation_raster as validation_raster
from ownership_interpolated_enhancement import (
    SizeDistribution,
    ValidationInputError,
    ValidationIntegrityError,
    ValidationOutputExistsError,
    ValidationParameterError,
    build_structured_logger,
    make_validation_raster,
    verify_validation_outputs,
)
from synthetic_rasters import TRANSFORM, forest_array, read_array, write_class_raster

SMALL_PATCHES = SizeDistribution(
    source="test",
    min_px=np.array([5, 20]),
    max_px=np.array([20, 61]),
    pixel_share=np.array([0.4, 0.6]),
)
BASE_OPTIONS: dict[str, Any] = {
    "holdout_fraction": 0.05,
    "size_distribution": SMALL_PATCHES,
    "max_patch_area_px": 60,
    "buffer_px": 3,
    "tile_size": 64,
}


def run(tmp_path: Path, name: str = "v", source: Path | None = None, **overrides: Any) -> tuple[dict, dict[str, Path]]:
    if source is None:
        source = tmp_path / "collapsed.tif"
        if not source.exists():
            write_class_raster(source, forest_array())
    paths = {
        "raster": tmp_path / f"{name}.tif",
        "truth": tmp_path / f"{name}_truth.tif",
        "manifest": tmp_path / f"{name}_manifest.json",
        "log": tmp_path / f"{name}_log.json",
        "source": source,
    }
    options = {"seed": 7, **BASE_OPTIONS, **overrides}
    manifest = make_validation_raster(
        source, paths["raster"], paths["truth"], paths["manifest"], build_structured_logger(paths["log"]), **options
    )
    return manifest, paths


def test_only_known_forest_is_replaced_and_truth_matches_source(tmp_path: Path) -> None:
    manifest, paths = run(tmp_path)
    source, output, truth = (read_array(paths[key]) for key in ("source", "raster", "truth"))

    is_held = truth != 0

    assert manifest["patch_count"] > 1
    assert np.array_equal(source != output, is_held)
    assert (output[is_held] == 11).all()
    assert np.isin(source[is_held], (1, 2, 4, 5)).all()
    assert np.array_equal(truth[is_held], source[is_held])
    for protected in (0, 7, 8, 9, 10):
        expected = int((source == protected).sum())
        got = int((output == protected).sum())
        assert expected == got
    assert (output == 11).sum() == is_held.sum()


def test_patches_keep_buffer_from_unknown_and_nodata(tmp_path: Path) -> None:
    buffer_px = 5
    _, paths = run(tmp_path, buffer_px=buffer_px)
    source, truth = read_array(paths["source"]), read_array(paths["truth"])
    padded = np.pad(source, buffer_px + 1)  # the raster edge counts as nodata
    blocked = np.isin(padded, (0, 7, 8))
    distance = ndimage.distance_transform_edt(~blocked)[buffer_px + 1 : -buffer_px - 1, buffer_px + 1 : -buffer_px - 1]

    got = float(distance[truth != 0].min())

    assert got > buffer_px


def test_patches_do_not_overlap_or_touch_and_span_several_tiles(tmp_path: Path) -> None:
    manifest, paths = run(tmp_path, holdout_fraction=0.08)
    patches = manifest["patches"]
    truth = read_array(paths["truth"])
    centers = np.array([[p["center_row"], p["center_col"]] for p in patches], dtype=float)
    radii = np.array([p["radius_px"] for p in patches])

    gaps = [
        float(np.hypot(*(centers[i] - centers[j])) - radii[i] - radii[j])
        for i in range(len(patches))
        for j in range(i + 1, len(patches))
    ]
    rows, cols = np.indices(truth.shape)
    coverage = np.zeros(truth.shape, dtype=int)
    for p in patches:
        coverage += ((rows - p["center_row"]) ** 2 + (cols - p["center_col"]) ** 2) <= p["radius_px"] ** 2

    assert min(gaps) > 2
    assert coverage.max() <= 1
    assert int(((coverage > 0) & (truth != 0)).sum()) == int((truth != 0).sum())
    for p in patches:  # held_out_px is the actual count inside the disc, which discs clip to known forest
        disc = ((rows - p["center_row"]) ** 2 + (cols - p["center_col"]) ** 2) <= p["radius_px"] ** 2
        assert (p["area_px"], p["held_out_px"]) == (int(disc.sum()), int((truth[disc] != 0).sum()))
    assert len({(p["tile_row"], p["tile_col"]) for p in patches}) > 1


def test_same_seed_is_identical_and_different_seed_differs(tmp_path: Path) -> None:
    first_manifest, first = run(tmp_path, "a", seed=3)
    second_manifest, second = run(tmp_path, "b", seed=3)
    other_manifest, other = run(tmp_path, "c", seed=4)

    for key in ("raster", "truth"):
        assert np.array_equal(read_array(first[key]), read_array(second[key]))
    assert first_manifest == second_manifest
    assert not np.array_equal(read_array(first["truth"]), read_array(other["truth"]))
    assert 3 == first_manifest["seed"] and 4 == other_manifest["seed"]


def test_tile_plan_is_independent_of_other_tiles(tmp_path: Path) -> None:
    """A tile's patches depend only on (seed, tile row, tile col), so editing another tile leaves them alone."""
    first_manifest, _ = run(tmp_path, "a")
    changed = forest_array()
    changed[150:200, 150:200] = 1  # only tiles from row/col 2 onward (and their halos) see this
    changed_source = write_class_raster(tmp_path / "changed.tif", changed)
    second_manifest, _ = run(tmp_path, "b", source=changed_source)

    def tile_patches(manifest: dict, tile: tuple[int, int]) -> list[dict]:
        return [
            {k: v for k, v in p.items() if k != "patch_id"}
            for p in manifest["patches"]
            if (p["tile_row"], p["tile_col"]) == tile
        ]

    assert tile_patches(first_manifest, (0, 0)) == tile_patches(second_manifest, (0, 0))
    assert tile_patches(first_manifest, (1, 0)) == tile_patches(second_manifest, (1, 0))


def test_window_crop_has_correct_transform_and_content(tmp_path: Path) -> None:
    window = (30, 20, 100, 120)
    manifest, paths = run(tmp_path, window=window)
    source = read_array(paths["source"])[20:140, 30:130]
    expected_transform = TRANSFORM * Affine.translation(30, 20)
    with rasterio.open(paths["raster"]) as output, rasterio.open(paths["truth"]) as truth_raster:
        got_transform, got_truth_transform = output.transform, truth_raster.transform
        got_shape, got_crs = output.shape, output.crs
    output_array, truth = read_array(paths["raster"]), read_array(paths["truth"])
    first = manifest["patches"][0]
    expected_x, expected_y = expected_transform * (first["center_col"] + 0.5, first["center_row"] + 0.5)

    assert expected_transform == got_transform
    assert expected_transform == got_truth_transform
    assert (120, 100) == got_shape
    assert "EPSG:5070" == got_crs.to_string()
    assert [30, 20, 100, 120] == manifest["window"]
    assert np.array_equal(source != output_array, truth != 0)
    assert (expected_x, expected_y) == (first["center_x"], first["center_y"])


def test_manifest_contents_and_no_absolute_paths(tmp_path: Path) -> None:
    manifest, paths = run(tmp_path)
    written = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    truth = read_array(paths["truth"])
    source = read_array(paths["source"])
    expected_held = {str(v): int((truth == v).sum()) for v in (1, 2, 4, 5)}
    expected_known = {str(v): int((source == v).sum()) for v in (1, 2, 4, 5)}

    assert manifest == written
    assert 7 == written["seed"]
    assert {"holdout_fraction", "max_patch_area_px", "buffer_px", "tile_size", "patch_shape"} <= set(written["parameters"])
    assert "disc" == written["parameters"]["patch_shape"]
    assert [0, 0, 200, 200] == written["window"]
    assert "test" == written["size_distribution"]["source"]
    assert expected_held == written["held_out_pixels_by_class"]
    assert expected_known == written["known_forest_pixels_by_class"]
    assert written["held_out_pixels"] == sum(expected_held.values())
    assert written["achieved_holdout_fraction"] == pytest.approx(sum(expected_held.values()) / sum(expected_known.values()))
    assert [i + 1 for i in range(written["patch_count"])] == [p["patch_id"] for p in written["patches"]]
    for patch in written["patches"]:
        assert {"tile_row", "tile_col", "center_row", "center_col", "center_x", "center_y", "target_area_px", "area_px", "held_out_px"} <= set(patch)
        assert "class_pixel_counts" not in patch  # no per-patch class composition leaks into the manifest
        assert 1 <= patch["held_out_px"] <= patch["area_px"]
    assert written["held_out_pixels"] == sum(p["held_out_px"] for p in written["patches"])
    assert written["evaluator_side_only"] is True
    assert {k: v / expected_known[k] for k, v in expected_held.items()} == written["holdout_rate_by_class"]
    assert not Path(written["source"]).is_absolute()
    for text in (paths["manifest"].read_text(encoding="utf-8"), paths["log"].read_text(encoding="utf-8")):
        assert str(tmp_path) not in text


def test_every_owner_class_is_held_out_at_roughly_its_own_rate(tmp_path: Path) -> None:
    """Six 40 px stripes (classes 1-6): classes 1, 2, 4, 5 each give up about the target share; Federal and Tribal none."""
    stripes = np.repeat(np.arange(1, 7, dtype=np.uint8), 40)
    array = np.tile(stripes, (240, 1))
    source = write_class_raster(tmp_path / "stripes.tif", array)

    manifest, _ = run(tmp_path, source=source, holdout_fraction=0.1)

    rates = manifest["holdout_rate_by_class"]
    assert {"1", "2", "4", "5"} == set(rates)
    assert all(0.05 <= rate <= 0.15 for rate in rates.values()), rates


def test_achieved_pixel_share_per_size_bin_follows_the_request(tmp_path: Path) -> None:
    """On a roomy raster the pixel mass per bin tracks the requested share within an absolute 0.10."""
    stripes = np.repeat(np.arange(1, 7, dtype=np.uint8), 171)
    array = np.tile(stripes[:1024], (1024, 1))
    source = write_class_raster(tmp_path / "roomy.tif", array)
    distribution = SizeDistribution(
        source="test",
        min_px=np.array([1, 10, 100, 1000]),
        max_px=np.array([10, 100, 1000, 2001]),
        pixel_share=np.array([0.2, 0.3, 0.3, 0.2]),
    )

    manifest, _ = run(
        tmp_path, source=source, holdout_fraction=0.15, size_distribution=distribution,
        max_patch_area_px=2000, buffer_px=3, tile_size=256,
    )

    bins = manifest["sampling"]["bins"]
    requested = [b["requested_pixel_share"] for b in bins]
    achieved = [b["achieved_pixel_share"] for b in bins]
    assert [0.2, 0.3, 0.3, 0.2] == pytest.approx(requested)
    assert requested == pytest.approx(achieved, abs=0.10)
    assert manifest["achieved_holdout_fraction"] == pytest.approx(0.15, rel=0.2)


def test_sampling_summary_reconciles_with_patches(tmp_path: Path) -> None:
    manifest, _ = run(tmp_path, holdout_fraction=0.08)

    sampling = manifest["sampling"]
    bins = sampling["bins"]

    assert manifest["patch_count"] == sum(b["accepted"] for b in bins)
    assert all(b["sampled"] == b["accepted"] + b["unplaced"] for b in bins)
    assert {"rejected_edge", "rejected_buffer", "rejected_overlap"} <= set(bins[0])
    assert 1.0 == pytest.approx(sum(b["requested_pixel_share"] for b in bins))
    assert 1.0 == pytest.approx(sum(b["achieved_pixel_share"] for b in bins))
    assert sampling["tile_overshoot"]["max_held_to_target_ratio"] > 0
    assert 60 == sampling["tile_overshoot"]["max_patch_area_px"]


def test_bundled_default_distribution_is_used_when_none_given(tmp_path: Path) -> None:
    manifest, _ = run(tmp_path, size_distribution=None)

    assert "bundled_default" == manifest["size_distribution"]["source"]
    assert manifest["patch_count"] > 0


def test_dictionary_adds_held_out_class(tmp_path: Path) -> None:
    _, paths = run(tmp_path)

    with (tmp_path / "v_dictionary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert ["Class_Value", "Map_Class", "Color"] == list(rows[0].keys())
    assert {"Class_Value": "11", "Map_Class": "Held-out (synthetic gap)", "Color": "#FFFF00"} == rows[-1]
    assert 11 == len(rows)


def test_log_records_metrics_and_logs_no_errors(tmp_path: Path) -> None:
    manifest, paths = run(tmp_path)

    log = json.loads(paths["log"].read_text(encoding="utf-8"))

    metrics = {m["name"]: m["value"] for m in log["metrics"]["make_validation_raster"] if m["name"] != "elapsed_seconds"}
    assert manifest["patch_count"] == metrics["patch_count"]
    assert manifest["held_out_pixels"] == metrics["held_out_pixel_count"]
    assert 16 == metrics["tile_count"]
    assert [] == log["events"]["ERROR"]


def test_underfilled_result_warns_but_outputs_are_kept(tmp_path: Path) -> None:
    manifest, paths = run(tmp_path, holdout_fraction=0.9, placement_tries=1)

    log = json.loads(paths["log"].read_text(encoding="utf-8"))

    assert manifest["is_underfilled"]
    assert ["VALIDATION_UNDERFILLED"] == [e["issue_code"] for e in log["events"]["WARN"]]
    assert [] == log["events"]["ERROR"]
    assert paths["raster"].is_file()


def test_existing_outputs_are_refused_without_overwrite(tmp_path: Path) -> None:
    _, paths = run(tmp_path)
    paths["truth"].write_bytes(b"existing")

    with pytest.raises(ValidationOutputExistsError):
        run(tmp_path)
    got_untouched = paths["truth"].read_bytes()
    run(tmp_path, overwrite=True)

    assert b"existing" == got_untouched
    assert read_array(paths["truth"]).shape == (200, 200)


def test_output_equal_to_input_is_refused(tmp_path: Path) -> None:
    source = write_class_raster(tmp_path / "collapsed.tif", forest_array())
    before = source.read_bytes()

    with pytest.raises(ValidationInputError):
        make_validation_raster(
            source, source, tmp_path / "t.tif", tmp_path / "m.json", build_structured_logger(None),
            seed=1, overwrite=True, **{k: v for k, v in BASE_OPTIONS.items()},
        )

    assert before == source.read_bytes()


@pytest.mark.parametrize(
    "overrides",
    [
        {"seed": -1},
        {"holdout_fraction": 0},
        {"holdout_fraction": 1.5},
        {"max_patch_area_px": 0},
        {"buffer_px": -1},
        {"tile_size": 0},
    ],
    ids=["seed", "fraction_zero", "fraction_over_one", "area", "buffer", "tile"],
)
def test_invalid_parameters_are_rejected_before_writing(tmp_path: Path, overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationParameterError):
        run(tmp_path, **overrides)

    assert not (tmp_path / "v.tif").exists()
    assert not (tmp_path / "v.tif.partial").exists()


def test_source_with_reserved_class_or_no_forest_is_rejected(tmp_path: Path) -> None:
    reserved = forest_array()
    reserved[100, 100] = 11
    reserved_path = write_class_raster(tmp_path / "reserved.tif", reserved)
    no_forest_path = write_class_raster(tmp_path / "none.tif", np.full((50, 50), 9, dtype=np.uint8))

    with pytest.raises(ValidationInputError):
        run(tmp_path, "r", source=reserved_path)
    with pytest.raises(ValidationInputError):
        run(tmp_path, "n", source=no_forest_path)

    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(("r.", "r_truth", "r_manifest", "n.", "n_truth", "n_manifest"))]
    assert [] == leftovers


def test_integrity_failure_removes_outputs_and_logs_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = validation_raster._place_patches

    def corrupt(*args: Any, **kwargs: Any):
        result = original(*args, **kwargs)
        result[0][result[0] == 2] = 1  # an unrecorded change to a pixel that was not held out
        return result

    monkeypatch.setattr(validation_raster, "_place_patches", corrupt)

    with pytest.raises(ValidationIntegrityError):
        run(tmp_path)

    log = json.loads((tmp_path / "v_log.json").read_text(encoding="utf-8"))
    assert ["VALIDATION_INTEGRITY_FAILED"] == [e["issue_code"] for e in log["events"]["ERROR"]]
    assert ["VALIDATION_PARTIAL_OUTPUT_REMOVED"] == [e["issue_code"] for e in log["events"]["WARN"]]
    assert [] == sorted(p.name for p in tmp_path.glob("v*") if not p.name.endswith("_log.json"))


def test_failure_while_moving_outputs_removes_everything_created(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_replace = validation_raster.os.replace

    def flaky_replace(source: Path, destination: Path) -> None:
        if Path(destination).name == "v_truth.tif":
            raise OSError("disk full")
        real_replace(source, destination)

    monkeypatch.setattr(validation_raster.os, "replace", flaky_replace)

    with pytest.raises(OSError):
        run(tmp_path)

    assert [] == sorted(p.name for p in tmp_path.glob("v*") if not p.name.endswith("_log.json"))


def tamper(path: Path, edit) -> None:
    with rasterio.open(path, "r+") as dataset:
        array = dataset.read(1)
        edit(array)
        dataset.write(array, 1)


def full_window(path: Path) -> Window:
    with rasterio.open(path) as source:
        return Window(0, 0, source.width, source.height)


@pytest.mark.parametrize(
    "target,edit",
    [
        ("raster", lambda a: a.__setitem__((5, 5), 11)),
        ("truth", lambda a: a.__setitem__((5, 5), 2)),
        ("raster", lambda a: a.__setitem__(a == 11, 1)),
    ],
    ids=["extra_class_11", "truth_without_change", "held_pixel_reverted"],
)
def test_verification_detects_tampering(tmp_path: Path, target: str, edit: Any) -> None:
    manifest, paths = run(tmp_path)
    area = full_window(paths["source"])
    verify_validation_outputs(paths["source"], paths["raster"], paths["truth"], area, manifest)
    tamper(paths[target], edit)

    with pytest.raises(ValidationIntegrityError):
        verify_validation_outputs(paths["source"], paths["raster"], paths["truth"], area, manifest)


def test_verification_cross_checks_manifest_class_totals_against_truth(tmp_path: Path) -> None:
    manifest, paths = run(tmp_path)
    manifest["held_out_pixels_by_class"]["1"] += 1

    with pytest.raises(ValidationIntegrityError):
        verify_validation_outputs(paths["source"], paths["raster"], paths["truth"], full_window(paths["source"]), manifest)


def test_verification_detects_touching_patches(tmp_path: Path) -> None:
    manifest, paths = run(tmp_path)
    manifest["patches"][1]["center_row"] = manifest["patches"][0]["center_row"]
    manifest["patches"][1]["center_col"] = manifest["patches"][0]["center_col"] + 1

    with pytest.raises(ValidationIntegrityError):
        verify_validation_outputs(paths["source"], paths["raster"], paths["truth"], full_window(paths["source"]), manifest)
