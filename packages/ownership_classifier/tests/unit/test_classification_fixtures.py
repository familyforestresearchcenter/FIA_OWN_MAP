from ownership_classifier.keywords.keyword_resources import ClassificationKeywordResources
from ownership_classifier.model.model_assets import ClassificationModelAssets
from ownership_classifier.orchestration.classifier import ClassificationPipelineAdapter
from ownership_classifier.schemas.io import ClassificationRow
from ownership_classifier.text_cleaning.normalization_resources import NormalizationResources


def _build_default_adapter() -> ClassificationPipelineAdapter:
    return ClassificationPipelineAdapter(
        keyword_resources=ClassificationKeywordResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
        model_assets=ClassificationModelAssets.from_default_bundle(),
    )


def _classify_cases(cases: list[ClassificationRow]) -> dict[str, int | None]:
    adapter = _build_default_adapter()
    results = adapter.classify_rows(cases).results
    return {
        result.row.source_id or f"row-{index}": result.reconciliation.final_class
        for index, result in enumerate(results)
    }


def test_classification_fixture_reversed_commonwealth_is_state() -> None:
    cases = [
        ClassificationRow(source_id="reversed-commonwealth", owner1="COMM, MASSACHUSETTS OF"),
        ClassificationRow(source_id="reversed-town", owner1="TOWN, PLYMOUTH OF"),
    ]
    expected = {"reversed-commonwealth": 31, "reversed-town": 32}

    got = _classify_cases(cases)

    assert got == expected


def test_classification_fixture_federal_cases() -> None:
    cases = [
        ClassificationRow(source_id="federal-forest-service", owner1="FOREST SERVICE"),
        ClassificationRow(source_id="federal-army-corps", owner1="US ARMY CORP OF ENGINEERS"),
        ClassificationRow(source_id="federal-blm", owner1="BUREAU OF LAND MANAGEMENT"),
    ]
    expected = {
        "federal-forest-service": 25,
        "federal-army-corps": 25,
        "federal-blm": 25,
    }

    got = _classify_cases(cases)

    assert got == expected


def test_classification_fixture_state_cases() -> None:
    cases = [
        ClassificationRow(source_id="state-delaware", owner1="STATE OF DELAWARE"),
        ClassificationRow(source_id="state-dot", owner1="DEPARTMENT OF TRANSPORTATION"),
        ClassificationRow(source_id="state-new-jersey", owner1="NEW, JERSEY L"),
    ]
    expected = {
        "state-delaware": 31,
        "state-dot": 31,
        "state-new-jersey": 31,
    }

    got = _classify_cases(cases)

    assert got == expected


def test_classification_fixture_local_cases() -> None:
    cases = [
        ClassificationRow(source_id="local-city", owner1="CITY OF ADAIR"),
        ClassificationRow(source_id="local-county", owner1="COUNTY OF ADAIR"),
        ClassificationRow(source_id="local-town-fragment", owner1="SOUTH, KINGSTOWN T"),
    ]
    expected = {
        "local-city": 32,
        "local-county": 32,
        "local-town-fragment": 32,
    }

    got = _classify_cases(cases)

    assert got == expected


def test_classification_fixture_corporate_cases() -> None:
    cases = [
        ClassificationRow(source_id="corporate-alpha", owner1="ALPHA TIMBER LLC"),
        ClassificationRow(source_id="corporate-beta", owner1="BETA HOLDINGS INC"),
        ClassificationRow(source_id="corporate-pike-creek", owner1="PIKE CREEK RECREATIONAL SERVICES LLC"),
    ]
    expected = {
        "corporate-alpha": 41,
        "corporate-beta": 41,
        "corporate-pike-creek": 41,
    }

    got = _classify_cases(cases)

    assert got == expected


def test_classification_fixture_conservation_cases() -> None:
    cases = [
        ClassificationRow(source_id="conservation-audubon", owner1="NATIONAL AUDUBON SOCIETY"),
        ClassificationRow(source_id="conservation-center", owner1="AUDUBON CENTER"),
        ClassificationRow(source_id="conservation-sanctuary", owner1="AUDUBON SANCTUARY"),
    ]
    expected = {
        "conservation-audubon": 42,
        "conservation-center": 42,
        "conservation-sanctuary": 42,
    }

    got = _classify_cases(cases)

    assert got == expected


def test_classification_fixture_nonprofit_cases() -> None:
    cases = [
        ClassificationRow(source_id="nonprofit-baptist", owner1="FIRST BAPTIST CHURCH"),
        ClassificationRow(source_id="nonprofit-ymca", owner1="YMCA"),
        ClassificationRow(source_id="nonprofit-diocese", owner1="CATHOLIC DIOCESE"),
    ]
    expected = {
        "nonprofit-baptist": 43,
        "nonprofit-ymca": 43,
        "nonprofit-diocese": 43,
    }

    got = _classify_cases(cases)

    assert got == expected


def test_classification_fixture_family_cases() -> None:
    cases = [
        ClassificationRow(source_id="family-ross", owner1="ROSS E GELLER"),
        ClassificationRow(source_id="family-rachel-trust", owner1="RACHEL GREEN TR"),
        ClassificationRow(
            source_id="family-monica-estate",
            owner1="ESTATE OF MONICA GELLER",
            owner2="RACHEL GREEN",
        ),
    ]
    expected = {
        "family-ross": 45,
        "family-rachel-trust": 45,
        "family-monica-estate": 45,
    }

    got = _classify_cases(cases)

    assert got == expected


def test_classification_fixture_unavailable_cases() -> None:
    cases = [
        ClassificationRow(source_id="unavailable-none", owner1="None", owner2="NaN"),
        ClassificationRow(source_id="unavailable-county", owner1="Not Available From The County"),
        ClassificationRow(source_id="unavailable-python-none", owner1=None, owner2=None),
    ]
    expected = {
        "unavailable-none": -99,
        "unavailable-county": -99,
        "unavailable-python-none": -99,
    }

    got = _classify_cases(cases)

    assert got == expected


def test_classification_result_trace_is_rebuilt_from_stored_fields() -> None:
    adapter = _build_default_adapter()
    model_row = ClassificationRow(source_id="model", owner1="ROSS E GELLER")
    gated_row = ClassificationRow(source_id="gated", owner1="None", owner2="NaN")
    expected = {
        "model": ["normalization", "hard_gate", "features", "inference", "reconcile"],
        "gated": ["normalization", "hard_gate", "features", "inference", "reconcile"],
    }

    results = {result.row.source_id: result for result in adapter.classify_rows([model_row, gated_row]).results}
    got = {key: [event.stage for event in result.trace] for key, result in results.items()}

    assert got == expected
    assert results["model"].trace[2].details["feature_count"] == results["model"].features.feature_count > 0
    assert results["gated"].trace[1].details["reason"] == "explicit_unavailable_owner"
    assert all(value for value in results["model"].features.feature_values.values())
