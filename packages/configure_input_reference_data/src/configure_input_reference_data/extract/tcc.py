from __future__ import annotations

import re
from pathlib import PureWindowsPath
from typing import Callable

from ..helpers.fetch import fetch_text
from ..helpers.logging import TCC_EVENTS, logged_stage
from ..helpers.models import ResolvedAsset


SOURCE_URL = "https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/"

TextFetcher = Callable[[str], str]

# (dataset_key, filename prefix on the download page, description, folder under tcc\)
_PRODUCTS = (
    ("tcc_primary", "nlcd_tcc_conus", "Forest Service NLCD TCC primary raster zip bundle", "primary"),
    ("tcc_standard_error", "science_tcc_conus", "Forest Service Science TCC bundle with standard error", "standard_error"),
)


def resolve_tcc(
    year: int,
    *,
    text_fetcher: TextFetcher = fetch_text,
    logger=None,
) -> tuple[ResolvedAsset, ResolvedAsset]:
    with logged_stage(logger, "tcc", TCC_EVENTS, {"year": year}) as stage:
        urls = re.findall(r'<option value="([^"]+)"', text_fetcher(SOURCE_URL), flags=re.IGNORECASE)
        assets = tuple(
            _asset(_find_url(urls, f"{prefix}_{year}_"), year, key, description, folder)
            for key, prefix, description, folder in _PRODUCTS
        )
        stage.row_count = len(assets)
        stage.details = {"asset_count": len(assets), "filenames": [asset.filename for asset in assets]}
    return assets


def _find_url(urls: list[str], fragment: str) -> str:
    for url in urls:
        if fragment in url.lower():
            return url
    raise ValueError(f"Could not resolve TCC URL containing '{fragment}'.")


def _asset(url: str, year: int, key: str, description: str, folder: str) -> ResolvedAsset:
    filename = url.rsplit("/", 1)[-1]
    return ResolvedAsset(
        dataset_key=key,
        category="tcc",
        description=description,
        requested_year=year,
        source_version=filename.removesuffix("_wgs84.zip").rsplit("_", 1)[-1],
        filename=filename,
        url=url,
        source_url=SOURCE_URL,
        relative_path=str(PureWindowsPath("tcc", folder, filename)),
        file_format="zip",
    )
