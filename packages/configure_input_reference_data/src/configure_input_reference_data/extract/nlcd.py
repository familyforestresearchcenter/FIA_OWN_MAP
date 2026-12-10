from __future__ import annotations

from pathlib import PureWindowsPath
from time import perf_counter
from typing import Any, Callable

from ..helpers.fetch import fetch_json
from ..helpers.logging import LogDefinitions, PACKAGE_NAME
from ..helpers.models import ResolvedAsset
from ownership_shared.logging import timing_details


MRLC_BASE_URL = "https://www.mrlc.gov"
MRLC_FACET_VIEW_URL = f"{MRLC_BASE_URL}/view/facetjs"

JsonFetcher = Callable[[str], Any]


def resolve_nlcd(
    year: int,
    *,
    json_fetcher: JsonFetcher = fetch_json,
    logger=None,
) -> tuple[ResolvedAsset, ResolvedAsset]:
    started_at = perf_counter()
    if logger is not None:
        logger.emit(
            LogDefinitions.NLCD_RESOLUTION_STARTED,
            stage_name="nlcd",
            source_package=PACKAGE_NAME,
            details={"year": year},
        )

    try:
        records = json_fetcher(MRLC_FACET_VIEW_URL)
        land_cover_record = _matching_record(records, year=year, product="Land Cover")
        confidence_record = _matching_record(records, year=year, product="Land Cover Confidence")
    except (AttributeError, KeyError, StopIteration, TypeError, ValueError) as error:
        if logger is not None:
            logger.emit(
                LogDefinitions.NLCD_RESOLUTION_FAILED,
                stage_name="nlcd",
                source_package=PACKAGE_NAME,
                details={"year": year, "error_type": type(error).__name__, "error": str(error)},
            )
            logger.flush()
        raise ValueError(f"Could not resolve NLCD assets for {year}.") from error

    assets = (
        ResolvedAsset(
            dataset_key="nlcd_land_cover",
            category="nlcd",
            description="Annual NLCD land cover zip bundle",
            requested_year=year,
            source_version=_source_version(land_cover_record["field_download"]),
            filename=_filename(land_cover_record["field_download"]),
            url=_absolute_url(land_cover_record["field_download"]),
            source_url=_absolute_url(land_cover_record["product_url"]),
            relative_path=str(PureWindowsPath("nlcd", "land_cover", _filename(land_cover_record["field_download"]))),
            file_format="zip",
        ),
        ResolvedAsset(
            dataset_key="nlcd_confidence",
            category="nlcd",
            description="Annual NLCD land cover confidence zip bundle",
            requested_year=year,
            source_version=_source_version(confidence_record["field_download"]),
            filename=_filename(confidence_record["field_download"]),
            url=_absolute_url(confidence_record["field_download"]),
            source_url=_absolute_url(confidence_record["product_url"]),
            relative_path=str(PureWindowsPath("nlcd", "confidence", _filename(confidence_record["field_download"]))),
            file_format="zip",
        ),
    )
    if logger is not None:
        logger.emit(
            LogDefinitions.NLCD_RESOLUTION_COMPLETED,
            stage_name="nlcd",
            source_package=PACKAGE_NAME,
            details={"year": year, "asset_count": 2, "filenames": [asset.filename for asset in assets]},
        )
        logger.emit(
            LogDefinitions.NLCD_TIMING_CAPTURED,
            stage_name="nlcd",
            source_package=PACKAGE_NAME,
            details=timing_details(
                elapsed_seconds=perf_counter() - started_at,
                row_count=2,
                extra_details={"year": year, "asset_count": 2},
            ),
        )
        logger.flush()
    return assets


def _matching_record(records: Any, *, year: int, product: str) -> dict[str, Any]:
    year_text = str(year)
    return next(
        record
        for record in records
        if isinstance(record, dict)
        and record.get("project") == "Annual NLCD"
        and record.get("field_region") == "CONUS"
        and record.get("field_year") == year_text
        and record.get("product") == product
        and isinstance(record.get("field_download"), str)
        and record["field_download"].endswith(".zip")
    )


def _absolute_url(path_or_url: str) -> str:
    if path_or_url.startswith(("http://", "https://")):
        return path_or_url
    return f"{MRLC_BASE_URL}{path_or_url}"


def _filename(path_or_url: str) -> str:
    return path_or_url.rsplit("/", 1)[-1]


def _source_version(path_or_url: str) -> str:
    return _filename(path_or_url).removesuffix(".zip").rsplit("_", 1)[-1]
