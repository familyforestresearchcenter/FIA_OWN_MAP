import json
from pathlib import Path

from ownership_classifier.orchestration.classifier import ClassificationPipelineAdapter
from ownership_classifier.logging import default_structured_logger
from ownership_classifier.features.builder import ClassificationFeatureBuilder
from ownership_classifier.model.inference import LinearClassifierInference
from ownership_classifier.text_cleaning.normalization import NormalizedOwnershipRow, OwnershipNormalizer
from ownership_classifier.keywords import CanonicalKeyword, Keyword, KeywordGroup
from ownership_classifier.keywords.keyword_resources import ClassificationKeywordResources
from ownership_classifier.model.model_assets import ClassificationModelAssets
from ownership_classifier.text_cleaning.normalization_resources import NormalizationResources
from ownership_classifier.schemas.io import ClassificationRow
from ownership_classifier.schemas.results import ClassificationFeatureResult


def test_pipeline_adapter_returns_unresolved_when_model_is_empty() -> None:
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.empty(),
        normalization_resources=NormalizationResources.empty(),
        model_assets=ClassificationModelAssets.empty(),
    )
    result = adapter.classify_rows([ClassificationRow(owner1="Example Owner LLC")])
    assert len(result.results) == 1
    assert result.results[0].reconciliation.source == "unresolved"
    assert result.used_parallelism is False
    assert result.worker_count == 1


def test_classification_feature_builder_uses_original_owner_text_only_as_keyword_fallback() -> None:
    class StubCleaner:
        def normalize_original_owner_text(self, owner1: str, owner2: str | None = None) -> str:
            assert owner1 == "RAW MATCH OWNER"
            return "DEPARTMENT OF TRANSPORTATION"

    builder = ClassificationFeatureBuilder(cleaner=StubCleaner())
    federal = CanonicalKeyword(
        name="Department OF Transportation",
        keyword_group="federal",
        owncd=25,
        unique_owner=False,
        search_terms=(Keyword(value="DEPARTMENT OF TRANSPORTATION"),),
    )
    keyword_resources = ClassificationKeywordResources(
        groups={
            "federal": KeywordGroup(
                name="federal",
                keywords=federal.search_terms,
            )
        },
        keyword_definitions={
            "Department OF Transportation": federal,
        },
    )

    result = builder.build(
        ClassificationRow(owner1="RAW MATCH OWNER"),
        NormalizedOwnershipRow(
            owner1="RAW MATCH OWNER",
            owner2="",
            combined_text="NO SIGNALS HERE",
        ),
        keyword_resources,
    )

    assert result.feature_values["kw_federal"] is True
    assert result.matched_groups["federal"] == ("DEPARTMENT OF TRANSPORTATION",)


def test_classification_feature_builder_uses_state_fixture_support_for_state_only_names() -> None:
    builder = ClassificationFeatureBuilder()
    keyword_resources = ClassificationKeywordResources.from_default_json()

    result = builder.build(
        ClassificationRow(owner1="NEW, JERSEY L"),
        NormalizedOwnershipRow(
            owner1="NEW, JERSEY L",
            owner2="",
            combined_text="NEW, JERSEY L",
        ),
        keyword_resources,
    )

    assert result.feature_values["contains_state_full_name"] is True
    assert result.feature_values["contains_state_government_context"] is True
    assert result.feature_values["kw_state_government"] is True


def test_classification_feature_builder_uses_town_hint_for_comma_fragmented_place_names() -> None:
    builder = ClassificationFeatureBuilder()
    keyword_resources = ClassificationKeywordResources.from_default_json()

    result = builder.build(
        ClassificationRow(owner1="SOUTH, KINGSTOWN T"),
        NormalizedOwnershipRow(
            owner1="SOUTH, KINGSTOWN T",
            owner2="",
            combined_text="SOUTH KINGSTOWN",
        ),
        keyword_resources,
    )

    assert result.feature_values["kw_local_government"] is True


def test_linear_classifier_inference_scores_loaded_logistic_bundle(tmp_path: Path) -> None:
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "package_version": "0.1.0",
                "model_name": "logistic_regression",
                "model_version": "unit-test",
                "feature_schema_version": "unit-test",
                "training_data_version": "synthetic",
                "feature_schema": ["feature_one", "feature_two"],
                "label_map": {"25": "federal", "45": "family"},
                "class_order": [25, 45],
                "class_coefficients": [[2.0, -1.0], [-2.0, 1.0]],
                "class_intercepts": [0.5, -0.5],
            }
        ),
        encoding="utf-8",
    )

    assets = ClassificationModelAssets.from_json(bundle_path)
    inference = LinearClassifierInference()
    result = inference.score(
        ClassificationFeatureResult(feature_values={"feature_one": 1, "feature_two": 0}),
        assets,
    )

    assert assets.can_score()
    assert result.available
    assert result.top_label == 25
    assert result.reason == "logistic_regression"
    assert result.scores[0].label == 25
    assert result.scores[0].score > result.scores[1].score


def test_model_assets_validate_exists_reports_why_a_bundle_cannot_score(tmp_path: Path) -> None:
    expected_valid: tuple[str, ...] = ()
    expected_empty_errors = {
        "feature_schema is required",
        "class_order is required",
        "class_coefficients are required",
        "class_intercepts are required",
        "model_path is required",
    }

    got_valid = ClassificationModelAssets.from_default_bundle().validate_exists()
    got_empty = set(ClassificationModelAssets.empty().validate_exists())

    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "feature_schema": ["feature_one", "feature_two"],
                "label_map": {"25": "federal"},
                "class_order": [25],
                "class_coefficients": [[1.0]],
                "class_intercepts": [0.0, 1.0],
            }
        ),
        encoding="utf-8",
    )
    got_misaligned = ClassificationModelAssets.from_json(bundle_path).validate_exists()

    assert got_valid == expected_valid
    assert got_empty == expected_empty_errors
    assert "class_coefficients must align with feature_schema" in got_misaligned
    assert "class_order and class_intercepts must be the same length" in got_misaligned


def test_pipeline_adapter_uses_default_logistic_bundle() -> None:
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
    )

    result = adapter.classify_rows([ClassificationRow(owner1="CITY OF ADAIR")])

    assert result.results[0].reconciliation.source == "model"
    assert result.results[0].reconciliation.final_class is not None


def test_pipeline_adapter_parallel_chunking_matches_serial_results() -> None:
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
    )
    cases = [
        ClassificationRow(source_id=f"row-{index}", owner1=owner1, owner2=owner2)
        for index, (owner1, owner2) in enumerate(
            [
                ("CITY OF ADAIR", None),
                ("ALPHA TIMBER LLC", None),
                ("ROSS E GELLER", None),
                ("US ARMY CORP OF ENGINEERS", None),
                ("FIRST BAPTIST CHURCH", None),
                ("Not Available", "NaN"),
            ]
            * 250,
            start=1,
        )
    ]

    serial = adapter.classify_rows(cases, max_workers=1, chunk_size=200)
    parallel = adapter.classify_rows(cases, max_workers=4, chunk_size=200)

    serial_map = {result.row.source_id: result.reconciliation.final_class for result in serial.results}
    parallel_map = {result.row.source_id: result.reconciliation.final_class for result in parallel.results}

    assert serial_map == parallel_map
    assert serial.used_parallelism is False
    assert parallel.used_parallelism is True
    assert parallel.worker_count >= 2
    assert parallel.chunk_size == 200


def test_aligned_feature_vector_rejects_missing_schema_features() -> None:
    import pytest

    assets = ClassificationModelAssets(feature_schema=("has_owner2", "has_state"))

    got = assets.aligned_feature_vector({"has_owner2": True, "has_state": False})

    assert got == (1.0, 0.0)
    with pytest.raises(ValueError, match="has_state"):
        assets.aligned_feature_vector({"has_owner2": True})


def test_worker_adapter_is_built_once_per_resource_spec() -> None:
    from ownership_classifier.keywords.keyword_resources import default_keywords_path
    from ownership_classifier.model.model_assets import default_model_bundle_path
    from ownership_classifier.orchestration.classifier import _worker_adapter
    from ownership_classifier.orchestration.parallel import ParallelWorkerSpec
    from ownership_classifier.text_cleaning.normalization_resources import default_abbreviations_path

    spec = ParallelWorkerSpec(
        keyword_path=str(default_keywords_path()),
        normalization_path=str(default_abbreviations_path()),
        model_path=str(default_model_bundle_path()),
    )
    _worker_adapter.cache_clear()

    first = _worker_adapter(spec)
    second = _worker_adapter(spec)

    assert first is second


def test_default_state_reference_resources_are_loaded_once() -> None:
    from ownership_classifier.features.state_reference_resources import default_state_reference_resources

    assert default_state_reference_resources() is default_state_reference_resources()
    assert ClassificationFeatureBuilder().state_reference_resources is default_state_reference_resources()


def test_pipeline_adapter_logs_parallel_progress_checkpoints(tmp_path: Path) -> None:
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
        progress_log_interval_seconds=0.0,
    )
    logger = default_structured_logger(base_dir=tmp_path, debug_enabled=True, console_output=False)
    cases = [
        ClassificationRow(source_id=f"row-{index}", owner1=owner1, owner2=owner2)
        for index, (owner1, owner2) in enumerate(
            [
                ("CITY OF ADAIR", None),
                ("ALPHA TIMBER LLC", None),
                ("ROSS E GELLER", None),
                ("US ARMY CORP OF ENGINEERS", None),
            ]
            * 200,
            start=1,
        )
    ]

    adapter.classify_rows(cases, max_workers=4, chunk_size=100, logger=logger)

    payload = json.loads(logger.settings.json_path.read_text(encoding="utf-8"))
    progress_events = [
        event for event in payload["events"]["DEBUG"] if event["issue_code"] == "CLASSIFICATION_PROGRESS_CAPTURED"
    ]
    assert progress_events
    assert progress_events[-1]["details"]["completed_chunks"] < progress_events[-1]["details"]["total_chunks"]


def test_pipeline_adapter_falls_back_to_serial_when_resources_are_not_file_backed() -> None:
    federal = CanonicalKeyword(
        name="Test Federal",
        keyword_group="federal",
        owncd=25,
        unique_owner=False,
        search_terms=(Keyword(value="FOREST SERVICE"),),
    )
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources(
            groups={"federal": KeywordGroup(name="federal", keywords=federal.search_terms)},
            keyword_definitions={"Test Federal": federal},
        ),
        normalization_resources=NormalizationResources(replacements={"HWY": "HIGHWAY"}),
        model_assets=ClassificationModelAssets.empty(),
    )

    result = adapter.classify_rows(
        [ClassificationRow(source_id="row-0", owner1="FOREST SERVICE")] * 5,
        max_workers=4,
        chunk_size=2,
    )

    assert result.used_parallelism is False
    assert result.worker_count == 1


def test_ownership_normalizer_treats_unavailable_owner_placeholders_as_empty() -> None:
    normalizer = OwnershipNormalizer()
    resources = NormalizationResources.empty()

    normalized = normalizer.normalize_row(
        ClassificationRow(owner1="Not Available", owner2="NaN"),
        resources,
    )

    assert normalized.owner1 == ""
    assert normalized.owner2 == ""
    assert normalized.combined_text == ""


def test_pipeline_adapter_returns_minus_99_for_unavailable_owner_placeholders() -> None:
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
    )

    result = adapter.classify_rows([ClassificationRow(owner1="Not Available", owner2="None")])
    row_result = result.results[0]

    assert row_result.reconciliation.source == "hard_gate"
    assert row_result.reconciliation.final_class == -99
    assert row_result.hard_gate.reason == "explicit_unavailable_owner"
    assert row_result.model.available is False


def test_pipeline_adapter_ignores_placeholder_owner2_when_owner1_is_real() -> None:
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
    )

    result = adapter.classify_rows([ClassificationRow(owner1="CITY OF ADAIR", owner2="NaN")])
    row_result = result.results[0]

    assert row_result.reconciliation.final_class == 32
    assert row_result.reconciliation.source == "model"


def test_pipeline_adapter_handles_python_none_owner_values() -> None:
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
    )

    result = adapter.classify_rows([ClassificationRow(owner1=None, owner2=None)])
    row_result = result.results[0]

    assert row_result.reconciliation.final_class == -99
    assert row_result.reconciliation.source == "hard_gate"


def test_pipeline_adapter_emits_structured_logs(tmp_path: Path) -> None:
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
    )
    logger = default_structured_logger(base_dir=tmp_path, debug_enabled=True, console_output=False)

    result = adapter.classify_rows([ClassificationRow(source_id="row-1", owner1="CITY OF ADAIR")], logger=logger)
    payload = json.loads(logger.settings.json_path.read_text(encoding="utf-8"))

    assert result.results[0].reconciliation.final_class is not None
    assert payload["summary"]["metric_count_by_stage"]["classification"] >= 6
    assert any(event["source_package"] == "ownership_classifier" for event in payload["events"]["DEBUG"])
    assert any(event["issue_code"] == "CLASSIFICATION_TIMING_CAPTURED" for event in payload["events"]["DEBUG"])


import pytest


@pytest.mark.parametrize("max_workers", [1, 2], ids=["serial", "parallel"])
def test_pipeline_adapter_logs_one_error_and_reraises_when_classification_fails(tmp_path: Path, max_workers: int) -> None:
    import pytest

    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "feature_schema": ["feature_not_built_by_the_classifier"],
                "label_map": {"25": "federal", "45": "family"},
                "class_order": [25, 45],
                "class_coefficients": [[1.0], [-1.0]],
                "class_intercepts": [0.0, 0.0],
            }
        ),
        encoding="utf-8",
    )
    adapter = ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_json(bundle_path),
    )
    logger = default_structured_logger(base_dir=tmp_path, console_output=False)

    with pytest.raises(ValueError, match="feature_not_built_by_the_classifier"):
        adapter.classify_rows(
            [ClassificationRow(owner1="ROSS E GELLER")] * 4,
            max_workers=max_workers,
            chunk_size=1,
            logger=logger,
        )

    payload = json.loads(logger.settings.json_path.read_text(encoding="utf-8"))
    got = [event["issue_code"] for event in payload["events"]["ERROR"]]
    assert got == ["CLASSIFICATION_FAILED"]
