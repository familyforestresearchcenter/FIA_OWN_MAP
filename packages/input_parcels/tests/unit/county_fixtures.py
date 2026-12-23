from pathlib import Path

import geopandas as gpd
import pyogrio
from shapely.geometry import Point, box

from input_parcels.src.helpers.points import DEFAULT_POINT_COLUMNS


def write_county(
    source: Path, fips: str, *, point: bool = False, apns=None, owners=None, geometries=None, ids=None,
) -> Path:
    source.mkdir(parents=True, exist_ok=True)
    apns = ["0007"] if apns is None else apns
    columns = {"FIPS": [fips] * len(apns), "PARCELAPN": apns}
    if ids is not None:
        columns["PRCLDMPID"] = ids
    if point:
        columns.update({column: [""] * len(apns) for column in DEFAULT_POINT_COLUMNS if column != "MCAREOFNAM"})
        columns["OWN1"] = ["SYNTHETIC OWNER"] * len(apns) if owners is None else owners
    geometries = geometries if geometries is not None else [
        Point(index + 0.5, 0.5) if point else box(index, 0, index + 1, 1) for index in range(len(apns))
    ]
    table = gpd.GeoDataFrame(columns, geometry=geometries, crs="EPSG:4269")
    path = source / f"{'ParcelPoints' if point else 'Parcels'}_{fips}.shp"
    pyogrio.write_dataframe(table, path, driver="ESRI Shapefile")
    return path
