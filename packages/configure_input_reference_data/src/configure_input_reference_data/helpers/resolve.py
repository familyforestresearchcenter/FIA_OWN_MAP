from __future__ import annotations

from time import perf_counter

from .fetch import fetch_json, fetch_text
from .logging import LogDefinitions, PACKAGE_NAME
from .models import ReferenceBundle
from ..extract.nlcd import resolve_nlcd
from ..extract.pad import resolve_pad
from ..extract.tcc import resolve_tcc
from ..extract.tribal import resolve_tribal
from ownership_shared.logging import timing_details


SUPPORTED_YEARS = range(1985, 2026)


def resolve_reference_bundle(
    year: int,
    *,
    json_fetcher=fetch_json,
    text_fetcher=fetch_text,
    logger=None,
) -> ReferenceBundle:
    started_at = perf_counter()
    if logger is not None:
        logger.emit(
            LogDefinitions.BUNDLE_RESOLUTION_STARTED,
            stage_name="reference_bundle",
            source_package=PACKAGE_NAME,
            details={"year": year},
        )
    if year not in SUPPORTED_YEARS:
        message = f"Year {year} is outside the supported range {SUPPORTED_YEARS.start}-{SUPPORTED_YEARS.stop - 1}."
        if logger is not None:
            logger.emit(
                LogDefinitions.BUNDLE_RESOLUTION_FAILED,
                stage_name="reference_bundle",
                source_package=PACKAGE_NAME,
                details={"year": year, "error_type": "ValueError", "error": message},
            )
            logger.flush()
        raise ValueError(message)

    nlcd_assets = resolve_nlcd(year, json_fetcher=json_fetcher, logger=logger)
    tcc_assets = resolve_tcc(year, text_fetcher=text_fetcher, logger=logger)
    pad_asset = resolve_pad(year, logger=logger)
    bundle = ReferenceBundle(
        year=year,
        assets=(
            nlcd_assets[0],
            nlcd_assets[1],
            tcc_assets[0],
            tcc_assets[1],
            pad_asset,
            resolve_tribal(),
        ),
    )
    if logger is not None:
        logger.emit(
            LogDefinitions.BUNDLE_RESOLUTION_COMPLETED,
            stage_name="reference_bundle",
            source_package=PACKAGE_NAME,
            details={"year": year, "asset_count": len(bundle.assets)},
        )
        logger.emit(
            LogDefinitions.BUNDLE_TIMING_CAPTURED,
            stage_name="reference_bundle",
            source_package=PACKAGE_NAME,
            details=timing_details(
                elapsed_seconds=perf_counter() - started_at,
                row_count=len(bundle.assets),
                extra_details={"year": year, "asset_count": len(bundle.assets)},
            ),
        )
        logger.flush()
    return bundle
