from __future__ import annotations

import json
from pathlib import Path

import pytest

from ownership_reference_data.models import ReferenceBundle, ResolvedAsset
from ownership_reference_data.logging import default_structured_logger
from ownership_reference_data.downloader import (
    _download_url,
    _validate_download_preview,
    download_reference_bundle,
)


def test_download_reference_bundle_writes_manifest_and_files(tmp_path: Path) -> None:
    bundle = ReferenceBundle(
        year=2024,
        assets=(
            ResolvedAsset(
                dataset_key="nlcd_land_cover",
                category="nlcd",
                description="Annual NLCD land cover zip bundle",
                requested_year=2024,
                source_version="C1V2",
                filename="Annual_NLCD_LndCov_2024_CU_C1V2.zip",
                url="https://example.com/nlcd.zip",
                source_url="https://example.com/source",
                relative_path="nlcd\\land_cover\\Annual_NLCD_LndCov_2024_CU_C1V2.zip",
                file_format="zip",
            ),
            ResolvedAsset(
                dataset_key="tribal_lands",
                category="tribal",
                description="BIA AIAN National LAR tribal lands GeoJSON export",
                requested_year=None,
                source_version="live_service",
                filename="bia_aian_national_lar.geojson",
                url="https://example.com/tribal.geojson",
                source_url="https://example.com/source",
                relative_path="tribal\\bia_aian_national_lar.geojson",
                file_format="geojson",
            ),
        ),
    )

    def fake_downloader(asset: ResolvedAsset, destination: Path) -> int:
        payload = f"downloaded:{asset.dataset_key}".encode("utf-8")
        destination.write_bytes(payload)
        return len(payload)

    manifest_path = download_reference_bundle(bundle, tmp_path, downloader=fake_downloader)

    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["year"] == 2024
    assert len(manifest["assets"]) == 2
    assert manifest["assets"][0]["status"] == "downloaded"
    assert Path(manifest["assets"][0]["local_path"]).exists()
    assert Path(manifest["assets"][1]["local_path"]).exists()


def test_download_reference_bundle_marks_existing_files(tmp_path: Path) -> None:
    bundle = ReferenceBundle(
        year=2024,
        assets=(
            ResolvedAsset(
                dataset_key="pad_us",
                category="pad",
                description="PAD-US national geodatabase zip bundle",
                requested_year=None,
                source_version="PAD-US 4.1",
                filename="PADUS4_1Geodatabase.zip",
                url="https://example.com/pad.zip",
                source_url="https://example.com/source",
                relative_path="pad\\PADUS4_1Geodatabase.zip",
                file_format="zip",
            ),
        ),
    )

    target_path = tmp_path / "2024" / "pad" / "PADUS4_1Geodatabase.zip"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(b"PK\x03\x04existing")

    manifest_path = download_reference_bundle(bundle, tmp_path, downloader=lambda *_: 0)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["assets"][0]["status"] == "existing"
    assert manifest["assets"][0]["bytes_written"] == len(b"PK\x03\x04existing")


def test_validate_download_preview_rejects_html_for_zip_assets() -> None:
    asset = ResolvedAsset(
        dataset_key="pad_us",
        category="pad",
        description="PAD-US national geodatabase zip bundle",
        requested_year=2025,
        source_version="PAD-US 4.1",
        filename="PADUS4_1Geodatabase.zip",
        url="https://example.com/pad.zip",
        source_url="https://example.com/source",
        relative_path="pad\\PADUS4_1Geodatabase.zip",
        file_format="zip",
    )

    with pytest.raises(ValueError, match="HTML instead of a zip archive"):
        _validate_download_preview(
            asset,
            b"<!doctype html><html><body>captcha</body></html>",
            content_type="text/html",
        )


def test_validate_download_preview_accepts_geojson_payload() -> None:
    asset = ResolvedAsset(
        dataset_key="tribal_lands",
        category="tribal",
        description="BIA AIAN National LAR tribal lands GeoJSON export",
        requested_year=None,
        source_version="live_service",
        filename="bia_aian_national_lar.geojson",
        url="https://example.com/tribal.geojson",
        source_url="https://example.com/source",
        relative_path="tribal\\bia_aian_national_lar.geojson",
        file_format="geojson",
    )

    _validate_download_preview(asset, b'{\"type\":\"FeatureCollection\",\"features\":[]}', content_type="application/json")


def test_download_reference_bundle_rejects_existing_invalid_zip(tmp_path: Path) -> None:
    bundle = ReferenceBundle(
        year=2025,
        assets=(
            ResolvedAsset(
                dataset_key="pad_us",
                category="pad",
                description="PAD-US national geodatabase zip bundle",
                requested_year=2025,
                source_version="PAD-US 4.1",
                filename="PADUS4_1Geodatabase.zip",
                url="https://example.com/pad.zip",
                source_url="https://example.com/source",
                relative_path="pad\\PADUS4_1Geodatabase.zip",
                file_format="zip",
            ),
        ),
    )
    target_path = tmp_path / "2025" / "pad" / "PADUS4_1Geodatabase.zip"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text("<!doctype html><html>captcha</html>", encoding="utf-8")

    with pytest.raises(ValueError, match="HTML instead of a zip archive"):
        download_reference_bundle(bundle, tmp_path, downloader=lambda *_: 0)


def test_download_url_returns_asset_url() -> None:
    asset = ResolvedAsset(
        dataset_key="nlcd_land_cover",
        category="nlcd",
        description="Annual NLCD land cover zip bundle",
        requested_year=2025,
        source_version="C1V2",
        filename="Annual_NLCD_LndCov_2025_CU_C1V2.zip",
        url="https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_2025_CU_C1V2.zip",
        source_url="https://www.mrlc.gov/data/type/land-cover",
        relative_path="nlcd\\land_cover\\Annual_NLCD_LndCov_2025_CU_C1V2.zip",
        file_format="zip",
    )
    assert _download_url(asset) == asset.url


def test_download_reference_bundle_emits_structured_events(tmp_path: Path) -> None:
    bundle = ReferenceBundle(
        year=2024,
        assets=(
            ResolvedAsset(
                dataset_key="nlcd_land_cover",
                category="nlcd",
                description="Annual NLCD land cover zip bundle",
                requested_year=2024,
                source_version="C1V2",
                filename="Annual_NLCD_LndCov_2024_CU_C1V2.zip",
                url="https://example.com/nlcd.zip",
                source_url="https://example.com/source",
                relative_path="nlcd\\land_cover\\Annual_NLCD_LndCov_2024_CU_C1V2.zip",
                file_format="zip",
            ),
        ),
    )
    logger = default_structured_logger(base_dir=tmp_path, debug=True, console_output=False)

    manifest_path = download_reference_bundle(
        bundle,
        tmp_path,
        downloader=lambda asset, destination: destination.write_bytes(b"PK\x03\x04payload") or len(b"PK\x03\x04payload"),
        logger=logger,
    )

    assert manifest_path.exists()
    assert [event["issue_code"] for event in logger.events] == [
        "DOWNLOAD_STARTED",
        "DOWNLOAD_COMPLETED",
        "DOWNLOAD_TIMING_CAPTURED",
    ]


def test_download_reference_bundle_emits_structured_issue_on_failure(tmp_path: Path) -> None:
    bundle = ReferenceBundle(
        year=2025,
        assets=(
            ResolvedAsset(
                dataset_key="pad_us",
                category="pad",
                description="PAD-US national geodatabase zip bundle",
                requested_year=2025,
                source_version="PAD-US 4.1",
                filename="PADUS4_1Geodatabase.zip",
                url="https://example.com/pad.zip",
                source_url="https://example.com/source",
                relative_path="pad\\PADUS4_1Geodatabase.zip",
                file_format="zip",
            ),
        ),
    )
    target_path = tmp_path / "2025" / "pad" / "PADUS4_1Geodatabase.zip"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text("<!doctype html><html>captcha</html>", encoding="utf-8")
    logger = default_structured_logger(base_dir=tmp_path, debug=True, console_output=False)

    with pytest.raises(ValueError, match="HTML instead of a zip archive"):
        download_reference_bundle(bundle, tmp_path, downloader=lambda *_: 0, logger=logger)

    assert [event["issue_code"] for event in logger.issues["stage"]] == ["DOWNLOAD_FAILED"]
