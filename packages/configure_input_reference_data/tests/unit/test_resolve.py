from __future__ import annotations

from configure_input_reference_data.src.helpers.resolve import resolve_reference_bundle
from configure_input_reference_data.src.helpers.logging import default_structured_logger
from configure_input_reference_data.src.helpers.pad import resolve_pad
from configure_input_reference_data.src.helpers.tcc import resolve_tcc


def test_resolve_reference_bundle_uses_yeared_sources() -> None:
    def fake_json_fetcher(url: str) -> dict | list[dict]:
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
        if "BIA_AIAN_National_LAR" in url:
            return {"name": "BIA AIAN National LAR"}
        raise AssertionError(f"Unexpected URL: {url}")

    def fake_text_fetcher(_: str) -> str:
        return """
        <select>
          <option value="https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/v2025-6/science_tcc_conus_2024_v2025-6_wgs84.zip">TCC 2024</option>
          <option value="https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/v2025-6/nlcd_tcc_conus_2024_v2025-6_wgs84.zip">NLCD TCC 2024</option>
        </select>
        """

    bundle = resolve_reference_bundle(2024, json_fetcher=fake_json_fetcher, text_fetcher=fake_text_fetcher)

    assert bundle.year == 2024
    assert [asset.dataset_key for asset in bundle.assets] == [
        "nlcd_land_cover",
        "nlcd_confidence",
        "tcc_primary",
        "tcc_standard_error",
        "pad_us",
        "tribal_lands",
    ]

    land_cover = bundle.assets[0]
    assert land_cover.filename == "Annual_NLCD_LndCov_2024_CU_C1V2.zip"
    assert land_cover.source_version == "C1V2"
    assert land_cover.source_url == "https://www.mrlc.gov/data/type/land-cover"
    assert land_cover.relative_path == "nlcd\\land_cover\\Annual_NLCD_LndCov_2024_CU_C1V2.zip"

    tcc_primary = bundle.assets[2]
    assert tcc_primary.url.endswith("nlcd_tcc_conus_2024_v2025-6_wgs84.zip")
    assert tcc_primary.source_version == "v2025-6"

    tcc_science = bundle.assets[3]
    assert tcc_science.url.endswith("science_tcc_conus_2024_v2025-6_wgs84.zip")
    assert "standard error" in tcc_science.description.lower()

    tribal = bundle.assets[-1]
    assert tribal.filename == "bia_aian_national_lar.geojson"
    assert tribal.file_format == "geojson"

    pad = bundle.assets[4]
    assert pad.filename == "PADUS4_0Geodatabase.zip"
    assert pad.source_version == "PAD-US 4.0"
    assert pad.requested_year == 2024
    assert pad.source_url.endswith("652ef930d34edd15305a9b03")
    assert pad.url == "https://www.sciencebase.gov/catalog/item/652ef930d34edd15305a9b03"
    assert pad.manual_download is True


def test_resolve_reference_bundle_rejects_unsupported_year() -> None:
    try:
        resolve_reference_bundle(1979, json_fetcher=lambda _: {}, text_fetcher=lambda _: "")
    except ValueError as exc:
        assert "supported range" in str(exc)
    else:
        raise AssertionError("Expected unsupported year to raise ValueError.")


def test_pad_uses_expected_release_by_year() -> None:
    expected = {
        2016: ("PAD-US 1.4", "PADUS1_4Arc10gdb.zip"),
        2018: ("PAD-US 2.0", "PADUS2_0_GDB_Arc10x.zip"),
        2020: ("PAD-US 2.1", "PAD_US2_1_GDB.zip"),
        2022: ("PAD-US 3.0", "PADUS3_0Geodatabase.zip"),
        2024: ("PAD-US 4.0", "PADUS4_0Geodatabase.zip"),
        2025: ("PAD-US 4.1", "PADUS4_1Geodatabase.zip"),
    }

    for year, (version, filename) in expected.items():
        asset = resolve_pad(year)
        assert asset.source_version == version
        assert asset.filename == filename
        assert asset.manual_download is (year >= 2022)
        assert asset.url.endswith(f"?name={filename}") is (year < 2022)


def test_resolve_reference_bundle_rejects_undownloadable_pad_window() -> None:
    def fake_json_fetcher(url: str) -> dict | list[dict]:
        if url == "https://www.mrlc.gov/view/facetjs":
            return [
                {
                    "title": "Land Cover (CONUS)",
                    "field_year": "2013",
                    "field_region": "CONUS",
                    "project": "Annual NLCD",
                    "product": "Land Cover",
                    "product_url": "/data/type/land-cover",
                    "field_download": "/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_2013_CU_C1V2.zip",
                },
                {
                    "title": "Land Cover Confidence (CONUS)",
                    "field_year": "2013",
                    "field_region": "CONUS",
                    "project": "Annual NLCD",
                    "product": "Land Cover Confidence",
                    "product_url": "/data/type/land-cover-confidence",
                    "field_download": "/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCnf_2013_CU_C1V2.zip",
                },
            ]
        if "BIA_AIAN_National_LAR" in url:
            return {"name": "BIA AIAN National LAR"}
        raise AssertionError(f"Unexpected URL: {url}")

    try:
        resolve_reference_bundle(
            2013,
            json_fetcher=fake_json_fetcher,
            text_fetcher=lambda _: """
            <option value="https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/v2025-6/science_tcc_conus_2013_v2025-6_wgs84.zip">TCC 2013</option>
            <option value="https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/v2025-6/nlcd_tcc_conus_2013_v2025-6_wgs84.zip">NLCD TCC 2013</option>
            """,
        )
    except ValueError as exc:
        assert "directly downloadable national release fixture" in str(exc)
        assert "PAD-US 1.3" in str(exc)
    else:
        raise AssertionError("Expected undownloadable PAD window to raise ValueError.")


def test_resolve_reference_bundle_emits_structured_events(tmp_path) -> None:
    def fake_json_fetcher(url: str) -> dict | list[dict]:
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

    bundle = resolve_reference_bundle(
        2024,
        json_fetcher=fake_json_fetcher,
        text_fetcher=lambda _: """
        <option value="https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/v2025-6/science_tcc_conus_2024_v2025-6_wgs84.zip">TCC 2024</option>
        <option value="https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/v2025-6/nlcd_tcc_conus_2024_v2025-6_wgs84.zip">NLCD TCC 2024</option>
        """,
        logger=logger,
    )

    assert bundle.year == 2024
    assert [event["issue_code"] for event in logger.events] == [
        "BUNDLE_RESOLUTION_STARTED",
        "NLCD_RESOLUTION_STARTED",
        "NLCD_RESOLUTION_COMPLETED",
        "NLCD_TIMING_CAPTURED",
        "TCC_RESOLUTION_STARTED",
        "TCC_RESOLUTION_COMPLETED",
        "TCC_TIMING_CAPTURED",
        "PAD_RESOLUTION_STARTED",
        "PAD_RESOLUTION_COMPLETED",
        "PAD_TIMING_CAPTURED",
        "BUNDLE_RESOLUTION_COMPLETED",
        "BUNDLE_TIMING_CAPTURED",
    ]


def test_resolve_reference_bundle_emits_issue_for_unsupported_year(tmp_path) -> None:
    logger = default_structured_logger(base_dir=tmp_path, debug=True, console_output=False)

    try:
        resolve_reference_bundle(1979, json_fetcher=lambda _: {}, text_fetcher=lambda _: "", logger=logger)
    except ValueError as exc:
        assert "supported range" in str(exc)
    else:
        raise AssertionError("Expected unsupported year to raise ValueError.")

    assert [event["issue_code"] for event in logger.issues["stage"]] == ["BUNDLE_RESOLUTION_FAILED"]


def test_resolve_tcc_emits_structured_issue_on_failure(tmp_path) -> None:
    logger = default_structured_logger(base_dir=tmp_path, debug=True, console_output=False)

    try:
        resolve_tcc(2024, text_fetcher=lambda _: "<select></select>", logger=logger)
    except ValueError as exc:
        assert "nlcd_tcc_conus_2024_" in str(exc)
    else:
        raise AssertionError("Expected TCC resolution failure.")

    assert [event["issue_code"] for event in logger.issues["stage"]] == ["TCC_RESOLUTION_FAILED"]


def test_resolve_pad_emits_structured_issue_on_failure(tmp_path) -> None:
    logger = default_structured_logger(base_dir=tmp_path, debug=True, console_output=False)

    try:
        resolve_pad(2013, logger=logger)
    except ValueError as exc:
        assert "PAD-US 1.3" in str(exc)
    else:
        raise AssertionError("Expected PAD resolution failure.")

    assert [event["issue_code"] for event in logger.issues["stage"]] == ["PAD_RESOLUTION_FAILED"]


def test_resolve_pad_rejects_year_without_a_release_window() -> None:
    try:
        resolve_pad(2008)
    except ValueError as exc:
        assert str(exc) == "No PAD release window is configured for 2008."
    else:
        raise AssertionError("Expected PAD resolution failure.")
