from __future__ import annotations

from pathlib import PureWindowsPath
from typing import Any, Callable

from ..helpers.fetch import fetch_json
from ..helpers.logging import NLCD_EVENTS, logged_stage
from ..helpers.models import ResolvedAsset


MRLC_BASE_URL = "https://www.mrlc.gov"
MRLC_FACET_VIEW_URL = f"{MRLC_BASE_URL}/view/facetjs"

JsonFetcher = Callable[[str], Any]

# (dataset_key, MRLC product name, description, folder under nlcd\)
_PRODUCTS = (
    ("nlcd_land_cover", "Land Cover", "Annual NLCD land cover zip bundle", "land_cover"),
    ("nlcd_confidence", "Land Cover Confidence", "Annual NLCD land cover confidence zip bundle", "confidence"),
)


def resolve_nlcd(
    year: int,
    *,
    json_fetcher: JsonFetcher = fetch_json,
    logger=None,
) -> tuple[ResolvedAsset, ResolvedAsset]:
    with logged_stage(logger, "nlcd", NLCD_EVENTS, {"year": year}) as stage:
        records = json_fetcher(MRLC_FACET_VIEW_URL)
        assets = tuple(
            _asset(_matching_record(records, year, product), year, key, description, folder)
            for key, product, description, folder in _PRODUCTS
        )
        stage.row_count = len(assets)
        stage.details = {"asset_count": len(assets), "filenames": [asset.filename for asset in assets]}
    return assets


def _matching_record(records: Any, year: int, product: str) -> dict[str, Any]:
    for record in records if isinstance(records, list) else ():
        if (
            isinstance(record, dict)
            and record.get("project") == "Annual NLCD"
            and record.get("field_region") == "CONUS"
            and record.get("field_year") == str(year)
            and record.get("product") == product
            and isinstance(record.get("field_download"), str)
            and record["field_download"].endswith(".zip")
        ):
            return record
    raise ValueError(f"Could not resolve NLCD assets for {year}.")


def _asset(record: dict[str, Any], year: int, key: str, description: str, folder: str) -> ResolvedAsset:
    download = record["field_download"]
    filename = download.rsplit("/", 1)[-1]
    return ResolvedAsset(
        dataset_key=key,
        category="nlcd",
        description=description,
        requested_year=year,
        source_version=filename.removesuffix(".zip").rsplit("_", 1)[-1],
        filename=filename,
        url=_absolute_url(download),
        source_url=_absolute_url(record["product_url"]),
        relative_path=str(PureWindowsPath("nlcd", folder, filename)),
        file_format="zip",
    )


def _absolute_url(path_or_url: str) -> str:
    if path_or_url.startswith(("http://", "https://")):
        return path_or_url
    return f"{MRLC_BASE_URL}{path_or_url}"
