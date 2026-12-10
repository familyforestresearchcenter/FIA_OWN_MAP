from __future__ import annotations

from pathlib import PureWindowsPath
from time import perf_counter

from ..helpers.logging import LogDefinitions, PACKAGE_NAME
from ..helpers.models import ResolvedAsset
from ownership_shared.logging import timing_details


SCIENCEBASE_ITEM_PAGE_URL = "https://www.sciencebase.gov/catalog/item/{}"
SCIENCEBASE_FILE_GET_URL = "https://www.sciencebase.gov/catalog/file/get/{}?name={}"


def resolve_pad(year: int, *, logger=None) -> ResolvedAsset:
    started_at = perf_counter()
    if logger is not None:
        logger.emit(
            LogDefinitions.PAD_RESOLUTION_STARTED,
            stage_name="pad",
            source_package=PACKAGE_NAME,
            details={"year": year},
        )
    try:
        if 2009 <= year <= 2011:
            raise ValueError(
                "PAD does not have a directly downloadable national release fixture for "
                f"{year}. Mapped window: PAD-US 1.0-1.2."
            )
        if 2012 <= year <= 2015:
            raise ValueError(
                "PAD does not have a directly downloadable national release fixture for "
                f"{year}. Mapped window: PAD-US 1.3."
            )
        if 2016 <= year <= 2017:
            version, item_id, filename = "PAD-US 1.4", "56bba648e4b08d617f657960", "PADUS1_4Arc10gdb.zip"
        elif 2018 <= year <= 2019:
            version, item_id, filename = "PAD-US 2.0", "5b030c7ae4b0da30c1c1d6de", "PADUS2_0_GDB_Arc10x.zip"
        elif 2020 <= year <= 2021:
            version, item_id, filename = "PAD-US 2.1", "5f186a2082cef313ed843257", "PAD_US2_1_GDB.zip"
        elif 2022 <= year <= 2023:
            version, item_id, filename = "PAD-US 3.0", "61794fc2d34ea58c3c6f9f69", "PADUS3_0Geodatabase.zip"
        elif year == 2024:
            version, item_id, filename = "PAD-US 4.0", "652ef930d34edd15305a9b03", "PADUS4_0Geodatabase.zip"
        elif year == 2025:
            version, item_id, filename = "PAD-US 4.1", "652d4fc5d34e44db0e2ee45e", "PADUS4_1Geodatabase.zip"
        else:
            raise ValueError(f"No PAD release window is configured for {year}.")
    except ValueError as error:
        if logger is not None:
            logger.emit(
                LogDefinitions.PAD_RESOLUTION_FAILED,
                stage_name="pad",
                source_package=PACKAGE_NAME,
                details={"year": year, "error_type": type(error).__name__, "error": str(error)},
            )
            logger.flush()
        raise
    asset = ResolvedAsset(
        dataset_key="pad_us",
        category="pad",
        description="PAD-US national geodatabase zip bundle",
        requested_year=year,
        source_version=version,
        filename=filename,
        url=SCIENCEBASE_FILE_GET_URL.format(item_id, filename),
        source_url=SCIENCEBASE_ITEM_PAGE_URL.format(item_id),
        relative_path=str(PureWindowsPath("pad", filename)),
        file_format="zip",
    )
    if logger is not None:
        logger.emit(
            LogDefinitions.PAD_RESOLUTION_COMPLETED,
            stage_name="pad",
            source_package=PACKAGE_NAME,
            details={"year": year, "filename": asset.filename, "source_version": asset.source_version},
        )
        logger.emit(
            LogDefinitions.PAD_TIMING_CAPTURED,
            stage_name="pad",
            source_package=PACKAGE_NAME,
            details=timing_details(
                elapsed_seconds=perf_counter() - started_at,
                row_count=1,
                extra_details={"year": year},
            ),
        )
        logger.flush()
    return asset
