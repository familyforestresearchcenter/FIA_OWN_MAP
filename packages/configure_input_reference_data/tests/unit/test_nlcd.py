from __future__ import annotations

from configure_input_reference_data.src.helpers.logging import default_structured_logger
from configure_input_reference_data.src.helpers.nlcd import resolve_nlcd


def test_resolve_nlcd_emits_structured_events_on_success(tmp_path) -> None:
    def fake_json_fetcher(url: str) -> list[dict]:
        if url == "https://www.mrlc.gov/view/facetjs":
            return [
                {
                    "title": "Land Cover (CONUS)",
                    "field_year": "2024",
                    "field_region": "CONUS",
                    "project": "Annual NLCD",
                    "product": "Land Cover",
                    "product_url": "/data/type/land-cover",
                    "field_download": "/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_2024_CU_C1V2.zip",
                },
                {
                    "title": "Land Cover Confidence (CONUS)",
                    "field_year": "2024",
                    "field_region": "CONUS",
                    "project": "Annual NLCD",
                    "product": "Land Cover Confidence",
                    "product_url": "/data/type/land-cover-confidence",
                    "field_download": "/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCnf_2024_CU_C1V2.zip",
                },
            ]
        raise AssertionError(f"Unexpected URL: {url}")

    logger = default_structured_logger(base_dir=tmp_path, debug=True, console_output=False)
    assets = resolve_nlcd(2024, json_fetcher=fake_json_fetcher, logger=logger)

    assert len(assets) == 2
    assert assets[0].url == "https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_2024_CU_C1V2.zip"
    assert assets[1].source_url == "https://www.mrlc.gov/data/type/land-cover-confidence"
    assert [event["issue_code"] for event in logger.events] == [
        "NLCD_RESOLUTION_STARTED",
        "NLCD_RESOLUTION_COMPLETED",
        "NLCD_TIMING_CAPTURED",
    ]


def test_resolve_nlcd_emits_structured_issue_on_failure(tmp_path) -> None:
    def fake_json_fetcher(url: str) -> list[dict]:
        if url == "https://www.mrlc.gov/view/facetjs":
            return []
        raise AssertionError(f"Unexpected URL: {url}")

    logger = default_structured_logger(base_dir=tmp_path, debug=True, console_output=False)

    try:
        resolve_nlcd(2024, json_fetcher=fake_json_fetcher, logger=logger)
    except ValueError as exc:
        assert str(exc) == "Could not resolve NLCD assets for 2024."
    else:
        raise AssertionError("Expected NLCD resolution failure.")

    assert [event["issue_code"] for event in logger.issues["stage"]] == ["NLCD_RESOLUTION_FAILED"]


def test_resolve_nlcd_fails_when_confidence_record_is_missing() -> None:
    records = [
        {
            "field_year": "2024",
            "field_region": "CONUS",
            "project": "Annual NLCD",
            "product": "Land Cover",
            "product_url": "/data/type/land-cover",
            "field_download": "/downloads/Annual_NLCD_LndCov_2024_CU_C1V2.zip",
        },
    ]

    try:
        resolve_nlcd(2024, json_fetcher=lambda url: records)
    except ValueError as exc:
        assert str(exc) == "Could not resolve NLCD assets for 2024."
    else:
        raise AssertionError("Expected NLCD resolution failure.")
