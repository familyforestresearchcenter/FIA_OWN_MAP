import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from ownership_pipeline import (
    LoggingSettings,
    OwnershipDataset,
    OwnershipPipelineOrchestrator,
    RuntimeSettings,
    StructuredLogger,
    default_ownership_pipeline_orchestrator,
)
from ownership_pipeline.logging import MetricNames


class StubClassificationResult:
    def __init__(self, rows):
        class StubReconciliation:
            def __init__(self):
                self.final_class = 45
                self.source = "stub"
                self.reason = "stubbed"

        class StubFeatures:
            def __init__(self):
                self.feature_values = {}

        class StubResult:
            def __init__(self, row):
                self.row = row
                self.features = StubFeatures()
                self.normalized = str(row.owner1 or "")
                self.reconciliation = StubReconciliation()

        self.results = tuple(StubResult(row) for row in rows)


class StubClassificationAdapter:
    def classify_rows(self, rows, *, max_workers=None, chunk_size=None, logger=None):
        return StubClassificationResult(rows)


class CountingClassificationAdapter(StubClassificationAdapter):
    def __init__(self):
        self.row_count = 0

    def classify_rows(self, rows, *, max_workers=None, chunk_size=None, logger=None):
        rows = tuple(rows)
        self.row_count = len(rows)
        return StubClassificationResult(rows)


class StubNameMatcher:
    def run_columns(self, columns, *, max_workers=None, logger=None):
        class StubResult:
            def __init__(self, source_ids):
                self.ownership_id = [f"own-{source_id}" for source_id in source_ids]
                self.ownership_seed_key = [f"seed-{source_id}" for source_id in source_ids]
                self.household_id = [None] * len(source_ids)
                self.household_seed_key = [None] * len(source_ids)

        return StubResult(list(columns.source_id))


def _write_test_raster(path: Path, array: np.ndarray, *, dtype: str, nodata: int) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(0, 2, 1, 1),
        nodata=nodata,
    ) as dataset:
        dataset.write(array, 1)


def _build_orchestrator(tmp_path: Path) -> OwnershipPipelineOrchestrator:
    runtime = RuntimeSettings.from_system(cpu_total=4, classification_chunk_size=250)
    logger = StructuredLogger(settings=LoggingSettings(json_path=tmp_path / "logs" / "pipeline.json", debug_enabled=True))
    return OwnershipPipelineOrchestrator(
        runtime=runtime,
        classifier=StubClassificationAdapter(),
        deduplication_grouper=StubNameMatcher(),
        logger=logger,
    )


def test_default_orchestrator_keeps_parcels_without_owner_attributes_unknown(tmp_path: Path) -> None:
    orchestrator = replace(default_ownership_pipeline_orchestrator(), logger=_build_orchestrator(tmp_path).logger)
    expected_ids = ["SYNTHETIC:04003:1", "SYNTHETIC:04003:2"]
    dataset = OwnershipDataset(
        table=pd.DataFrame({"PRCLDMPID": expected_ids, "OWN1": [None, None], "OWN2": [None, None]}),
        id_col="PRCLDMPID",
    )

    classified = orchestrator.classify_dataset(dataset, owner1_col="OWN1", owner2_col="OWN2", max_workers=1)
    matched = orchestrator.match_dataset(classified, owner1_col="OWN1", owner2_col="OWN2", max_workers=1)
    unchanged = orchestrator.resolve_ownership_overrides(matched.assign(OWNERSHIP_OVERRIDE_FLAG=[0, 0]))
    overlaid = orchestrator.resolve_ownership_overrides(matched.assign(OWNERSHIP_OVERRIDE_FLAG=[2, 1]))

    assert [-99, -99] == classified.table["owncd"].tolist()
    assert expected_ids == unchanged.table["PRCLDMPID"].tolist()
    assert [-99, -99] == unchanged.table["owncd"].tolist()
    assert [26, 44] == overlaid.table["owncd"].tolist()


def test_ownership_pipeline_orchestrator_classify_dataset_adds_classification_columns(tmp_path: Path) -> None:
    orchestrator = _build_orchestrator(tmp_path)
    dataset = OwnershipDataset(table=pd.DataFrame({"source_id": ["1"], "owner1": ["ALPHA LLC"]}))

    result = orchestrator.classify_dataset(dataset)

    assert result.stage == "classification"
    assert result.table.loc[0, "owncd"] == 45
    assert result.table.loc[0, "classification_source"] == "stub"


def test_ownership_pipeline_orchestrator_classifies_unique_contexts_once(tmp_path: Path) -> None:
    adapter = CountingClassificationAdapter()
    orchestrator = OwnershipPipelineOrchestrator(
        runtime=RuntimeSettings.from_system(cpu_total=4, classification_chunk_size=250),
        classifier=adapter,
        deduplication_grouper=StubNameMatcher(),
        logger=StructuredLogger(settings=LoggingSettings(json_path=tmp_path / "logs" / "pipeline.json", debug_enabled=True)),
    )
    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "source_id": ["1", "2", "3"],
                "owner1": ["ALPHA LLC", "ALPHA LLC", "BETA LLC"],
                "owner2": ["", " ", ""],
                "county": ["Kent", "Kent", "Sussex"],
            }
        )
    )

    result = orchestrator.classify_dataset(dataset)

    assert adapter.row_count == 2
    assert list(result.table["owncd"]) == [45, 45, 45]


def test_ownership_pipeline_orchestrator_match_dataset_adds_matching_columns(tmp_path: Path) -> None:
    orchestrator = _build_orchestrator(tmp_path)
    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "source_id": ["1"],
                "owner1": ["ALPHA LLC"],
                "cleaned_owner": ["ALPHA LLC"],
                "owncd": [41],
            }
        )
    )

    result = orchestrator.match_dataset(dataset)

    assert result.stage == "deduplication_grouping"
    assert result.table.loc[0, "ownership_id"] == "own-1"


def test_ownership_pipeline_orchestrator_classification_logs_stage_timing(tmp_path: Path) -> None:
    orchestrator = _build_orchestrator(tmp_path)
    dataset = OwnershipDataset(table=pd.DataFrame({"source_id": ["1"], "owner1": ["ALPHA LLC"]}))

    orchestrator.classify_dataset(dataset)

    payload = json.loads((tmp_path / "logs" / "pipeline.json").read_text(encoding="utf-8"))
    debug_codes = [event["issue_code"] for event in payload["events"]["DEBUG"] if event["stage_name"] == "classification"]
    metric_names = [record["name"] for record in payload["metrics"]["classification"]]

    assert "STAGE_STARTED" in debug_codes
    assert "STEP_TIMING_CAPTURED" in debug_codes
    assert "STAGE_COMPLETED" in debug_codes
    assert MetricNames.ELAPSED_SECONDS in metric_names
    assert MetricNames.ROWS_PER_SECOND in metric_names


def test_ownership_pipeline_orchestrator_deduplication_grouping_logs_stage_timing(tmp_path: Path) -> None:
    orchestrator = _build_orchestrator(tmp_path)
    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "source_id": ["1"],
                "owner1": ["ALPHA LLC"],
                "cleaned_owner": ["ALPHA LLC"],
                "owncd": [41],
            }
        )
    )

    orchestrator.match_dataset(dataset)

    payload = json.loads((tmp_path / "logs" / "pipeline.json").read_text(encoding="utf-8"))
    debug_codes = [event["issue_code"] for event in payload["events"]["DEBUG"] if event["stage_name"] == "deduplication_grouping"]
    metric_names = [record["name"] for record in payload["metrics"]["deduplication_grouping"]]

    assert "STAGE_STARTED" in debug_codes
    assert "STEP_TIMING_CAPTURED" in debug_codes
    assert "STAGE_COMPLETED" in debug_codes
    assert MetricNames.ELAPSED_SECONDS in metric_names
    assert MetricNames.ROWS_PER_SECOND in metric_names


def test_ownership_pipeline_orchestrator_builds_final_output_table(tmp_path: Path, final_output_source_table) -> None:
    orchestrator = _build_orchestrator(tmp_path)
    dataset = OwnershipDataset(
        table=final_output_source_table(PRCLDMPID=["1"], JOIN_INDEX=[7], owncd=[44]),
        id_col="PRCLDMPID",
    )

    got = orchestrator.build_final_output_table(dataset)

    expected = {
        "OWNCD": 44,
        "OWNERSHIP_ID": "own-0",
        "CENTROID_LONG_EPSG4269": -100.0,
        "STATE_FIPS": "10",
        "STATE": "DE",
        "Total_Parcels_Owned": 1,
    }
    assert "final_output" == got.stage
    assert expected == {column: got.table.loc[0, column] for column in expected}


def test_ownership_pipeline_orchestrator_applies_landcover_distributions(tmp_path: Path) -> None:
    orchestrator = _build_orchestrator(tmp_path)
    parcel_raster_path = tmp_path / "parcel_ids.tif"
    landcover_raster_path = tmp_path / "landcover.tif"
    _write_test_raster(parcel_raster_path, np.array([[0, 0], [1, 1]], dtype=np.int16), dtype="int16", nodata=-1)
    _write_test_raster(landcover_raster_path, np.array([[11, 41], [11, 101]], dtype=np.uint8), dtype="uint8", nodata=255)
    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "PRCLDMPID": ["1", "2"],
                "JOIN_INDEX": [0, 1],
            }
        ),
        id_col="PRCLDMPID",
    )

    result = orchestrator.apply_landcover_distributions(
        dataset,
        parcel_raster_path=parcel_raster_path,
        landcover_raster_path=landcover_raster_path,
    )

    assert result.stage == "landcover_distribution"
    assert result.table.loc[0, "LC_11_PROP"] == 0.5
    assert result.table.loc[0, "LC_41_PROP"] == 0.5
    assert result.table.loc[1, "LC_101_PROP"] == 0.5


