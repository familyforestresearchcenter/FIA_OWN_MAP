from __future__ import annotations

from pathlib import PureWindowsPath

from ..helpers.models import ResolvedAsset


SOURCE_URL = "https://www.bia.gov/gis"
DOWNLOAD_URL = (
    "https://biamaps.geoplatform.gov/server/rest/services/DivLTR/"
    "BIA_AIAN_National_LAR/FeatureServer/0/query?"
    "where=1%3D1&outFields=*&returnGeometry=true&f=geojson"
)


def resolve_tribal() -> ResolvedAsset:
    return ResolvedAsset(
        dataset_key="tribal_lands",
        category="tribal",
        description="BIA AIAN National LAR tribal lands GeoJSON export",
        requested_year=None,
        source_version="live_service",
        filename="bia_aian_national_lar.geojson",
        url=DOWNLOAD_URL,
        source_url=SOURCE_URL,
        relative_path=str(PureWindowsPath("tribal", "bia_aian_national_lar.geojson")),
        file_format="geojson",
    )
