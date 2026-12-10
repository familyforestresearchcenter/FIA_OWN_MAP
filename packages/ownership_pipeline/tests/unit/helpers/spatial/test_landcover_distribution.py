from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from ownership_pipeline import OwnershipDataset
from ownership_pipeline.helpers.spatial.landcover_distribution import apply_landcover_distributions


def _write_raster(path: Path, array: np.ndarray, *, dtype: str, nodata: int) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(0, 2, 1, 1),
        nodata=nodata,
    ) as dataset:
        dataset.write(array, 1)


def test_apply_landcover_distributions_populates_curated_code_columns(tmp_path: Path) -> None:
    parcel_raster_path = tmp_path / "parcel_ids.tif"
    landcover_raster_path = tmp_path / "landcover.tif"
    _write_raster(parcel_raster_path, np.array([[0, 0], [1, 1]], dtype=np.int16), dtype="int16", nodata=-1)
    _write_raster(landcover_raster_path, np.array([[11, 41], [11, 101]], dtype=np.uint8), dtype="uint8", nodata=255)

    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "PRCLDMPID": ["a", "b"],
                "JOIN_INDEX": [0, 1],
            }
        ),
        id_col="PRCLDMPID",
    )

    result = apply_landcover_distributions(
        dataset,
        parcel_raster_path=parcel_raster_path,
        landcover_raster_path=landcover_raster_path,
    )

    assert result.stage == "landcover_distribution"
    assert result.table.loc[0, "LC_11_PROP"] == 0.5
    assert result.table.loc[0, "LC_41_PROP"] == 0.5
    assert result.table.loc[1, "LC_11_PROP"] == 0.5
    assert result.table.loc[1, "LC_101_PROP"] == 0.5
    assert result.table.loc[0, "LC_0_PROP"] == 0.0


def test_apply_landcover_distributions_requires_join_key_source(tmp_path: Path) -> None:
    parcel_raster_path = tmp_path / "parcel_ids.tif"
    landcover_raster_path = tmp_path / "landcover.tif"
    _write_raster(parcel_raster_path, np.array([[0]], dtype=np.int16), dtype="int16", nodata=-1)
    _write_raster(landcover_raster_path, np.array([[11]], dtype=np.uint8), dtype="uint8", nodata=255)

    dataset = OwnershipDataset(table=pd.DataFrame({"PRCLDMPID": ["a"]}), id_col="PRCLDMPID")

    try:
        apply_landcover_distributions(
            dataset,
            parcel_raster_path=parcel_raster_path,
            landcover_raster_path=landcover_raster_path,
        )
    except KeyError as exc:
        assert "Missing parcel raster join key source" in str(exc)
    else:
        raise AssertionError("Expected a missing join key error.")
