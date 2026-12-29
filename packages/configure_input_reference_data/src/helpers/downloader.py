from __future__ import annotations

import json
import shutil
import urllib.request
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Callable

from ..schemas.models import ReferenceBundle, ResolvedAsset
from .fetch import USER_AGENT
from .logging import LogDefinitions, PACKAGE_NAME
from .manual_download import wait_for_browser_download
from shared.src.helpers.logging import timing_details


Downloader = Callable[[ResolvedAsset, Path], int]
ZIP_SIGNATURES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


def download_reference_bundle(
    bundle: ReferenceBundle,
    output_root: Path,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
    downloader: Downloader | None = None,
    logger=None,
) -> Path:
    started_at = perf_counter()
    year_root = output_root / str(bundle.year)
    year_root.mkdir(parents=True, exist_ok=True)
    download_impl = downloader or _download_asset
    if logger is not None:
        logger.emit(
            LogDefinitions.DOWNLOAD_STARTED,
            stage_name="reference_download",
            source_package=PACKAGE_NAME,
            details={"year": bundle.year, "asset_count": len(bundle.assets), "dry_run": dry_run, "overwrite": overwrite},
        )

    try:
        manifest = {
            "year": bundle.year,
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "output_root": str(year_root),
            "assets": [
                _stage_asset(asset, year_root, download_impl=download_impl, overwrite=overwrite, dry_run=dry_run)
                for asset in bundle.assets
            ],
        }
    except ValueError as error:
        if logger is not None:
            logger.emit(
                LogDefinitions.DOWNLOAD_FAILED,
                stage_name="reference_download",
                source_package=PACKAGE_NAME,
                details={"year": bundle.year, "error_type": type(error).__name__, "error": str(error)},
            )
            logger.flush()
        raise

    manifest_path = year_root / "reference_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    if logger is not None:
        logger.emit(
            LogDefinitions.DOWNLOAD_COMPLETED,
            stage_name="reference_download",
            source_package=PACKAGE_NAME,
            details={"year": bundle.year, "asset_count": len(bundle.assets), "manifest_path": str(manifest_path)},
        )
        logger.emit(
            LogDefinitions.DOWNLOAD_TIMING_CAPTURED,
            stage_name="reference_download",
            source_package=PACKAGE_NAME,
            details=timing_details(
                elapsed_seconds=perf_counter() - started_at,
                row_count=len(bundle.assets),
                extra_details={"year": bundle.year, "asset_count": len(bundle.assets)},
            ),
        )
        logger.flush()
    return manifest_path


def _download_asset(asset: ResolvedAsset, destination: Path) -> int:
    if asset.manual_download:
        saved = wait_for_browser_download(asset)
        _validate_staged_asset(asset, saved)
        shutil.move(saved, destination)
        return destination.stat().st_size

    request = urllib.request.Request(asset.url, headers={"User-Agent": USER_AGENT})
    temporary_path = destination.with_name(f"{destination.name}.part")

    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary_path.open("wb") as handle:
            preview = response.read(4096)
            _validate_download_preview(asset, preview, content_type=response.headers.get_content_type())
            handle.write(preview)
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        temporary_path.replace(destination)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    return destination.stat().st_size


def _stage_asset(
    asset: ResolvedAsset,
    year_root: Path,
    *,
    download_impl: Downloader,
    overwrite: bool,
    dry_run: bool,
) -> dict[str, object]:
    destination = year_root / Path(asset.relative_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if dry_run:
        status = "planned"
        bytes_written = None
    elif destination.exists() and not overwrite:
        _validate_staged_asset(asset, destination)
        status = "existing"
        bytes_written = destination.stat().st_size
    else:
        status = "downloaded"
        bytes_written = download_impl(asset, destination)

    record = asdict(asset)
    record["local_path"] = str(destination)
    record["status"] = status
    record["bytes_written"] = bytes_written
    return record


def _validate_download_preview(
    asset: ResolvedAsset,
    preview: bytes,
    *,
    content_type: str | None,
) -> None:
    stripped = preview.lstrip()
    if asset.file_format == "zip":
        if content_type == "text/html" or stripped.startswith((b"<!doctype html", b"<html")):
            raise ValueError(f"{asset.filename} downloaded HTML instead of a zip archive.")
        if not preview.startswith(ZIP_SIGNATURES):
            raise ValueError(f"{asset.filename} did not start with a valid zip signature.")
        return
    if asset.file_format == "geojson" and stripped[:1] not in {b"{", b"["}:
        raise ValueError(f"{asset.filename} did not start with GeoJSON content.")


def _validate_staged_asset(asset: ResolvedAsset, path: Path) -> None:
    with path.open("rb") as handle:
        _validate_download_preview(asset, handle.read(4096), content_type=None)
