from __future__ import annotations

import re
from pathlib import PureWindowsPath
from time import perf_counter
from typing import Callable

from ..helpers.fetch import fetch_text
from ..helpers.logging import LogDefinitions, PACKAGE_NAME
from ..helpers.models import ResolvedAsset
from ownership_shared.logging import timing_details


SOURCE_URL = "https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/"

TextFetcher = Callable[[str], str]


def resolve_tcc(
    year: int,
    *,
    text_fetcher: TextFetcher = fetch_text,
    logger=None,
) -> tuple[ResolvedAsset, ResolvedAsset]:
    started_at = perf_counter()
    if logger is not None:
        logger.emit(
            LogDefinitions.TCC_RESOLUTION_STARTED,
            stage_name="tcc",
            source_package=PACKAGE_NAME,
            details={"year": year},
        )
    try:
        urls = re.findall(r'<option value="([^"]+)"', text_fetcher(SOURCE_URL), flags=re.IGNORECASE)
        primary_url = next((url for url in urls if f"nlcd_tcc_conus_{year}_".lower() in url.lower()), None)
        standard_error_url = next((url for url in urls if f"science_tcc_conus_{year}_".lower() in url.lower()), None)
        if primary_url is None:
            raise ValueError(f"Could not resolve TCC URL containing 'nlcd_tcc_conus_{year}_'.")
        if standard_error_url is None:
            raise ValueError(f"Could not resolve TCC URL containing 'science_tcc_conus_{year}_'.")
    except ValueError as error:
        if logger is not None:
            logger.emit(
                LogDefinitions.TCC_RESOLUTION_FAILED,
                stage_name="tcc",
                source_package=PACKAGE_NAME,
                details={"year": year, "error_type": type(error).__name__, "error": str(error)},
            )
            logger.flush()
        raise
    primary_name = primary_url.rsplit("/", 1)[-1]
    standard_error_name = standard_error_url.rsplit("/", 1)[-1]

    assets = (
        ResolvedAsset(
            dataset_key="tcc_primary",
            category="tcc",
            description="Forest Service NLCD TCC primary raster zip bundle",
            requested_year=year,
            source_version=primary_name.removesuffix("_wgs84.zip").rsplit("_", 1)[-1],
            filename=primary_name,
            url=primary_url,
            source_url=SOURCE_URL,
            relative_path=str(PureWindowsPath("tcc", "primary", primary_name)),
            file_format="zip",
        ),
        ResolvedAsset(
            dataset_key="tcc_standard_error",
            category="tcc",
            description="Forest Service Science TCC bundle with standard error",
            requested_year=year,
            source_version=standard_error_name.removesuffix("_wgs84.zip").rsplit("_", 1)[-1],
            filename=standard_error_name,
            url=standard_error_url,
            source_url=SOURCE_URL,
            relative_path=str(PureWindowsPath("tcc", "standard_error", standard_error_name)),
            file_format="zip",
        ),
    )
    if logger is not None:
        logger.emit(
            LogDefinitions.TCC_RESOLUTION_COMPLETED,
            stage_name="tcc",
            source_package=PACKAGE_NAME,
            details={"year": year, "asset_count": 2, "filenames": [asset.filename for asset in assets]},
        )
        logger.emit(
            LogDefinitions.TCC_TIMING_CAPTURED,
            stage_name="tcc",
            source_package=PACKAGE_NAME,
            details=timing_details(
                elapsed_seconds=perf_counter() - started_at,
                row_count=2,
                extra_details={"year": year, "asset_count": 2},
            ),
        )
        logger.flush()
    return assets
