from __future__ import annotations

import sys

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from reporting.src.scripts import research_map


def test_main_renders_png_and_pdf_from_synthetic_inputs(tmp_path, monkeypatch) -> None:
    raster_path = tmp_path / "encoded.tif"
    codes = np.full((20, 20), 2, dtype=np.uint8)
    codes[:10] = 1
    with rasterio.open(
        raster_path, "w", driver="GTiff", height=20, width=20, count=1, dtype="uint8",
        crs="EPSG:5070", transform=from_origin(-2_500_000, 3_300_000, 250_000, 200_000),
    ) as target:
        target.write(codes, 1)
    states_path = tmp_path / "states.gpkg"
    gpd.GeoDataFrame(
        {"STUSPS": ["AA", "AK"]}, geometry=[box(-100, 35, -90, 40), box(-150, 60, -140, 65)], crs="EPSG:4326"
    ).to_file(states_path, driver="GPKG")
    out_dir = tmp_path / "out"
    monkeypatch.setattr(research_map, "STATE_BOUNDARIES", states_path)
    monkeypatch.setattr(sys, "argv", ["research_map", "--raster", str(raster_path), "--output-dir", str(out_dir), "--dpi", "20"])

    research_map.main()

    expected = ["US_Forest_Ownership_2025_research_map.pdf", "US_Forest_Ownership_2025_research_map.png"]
    got = sorted(path.name for path in out_dir.iterdir())
    assert expected == got
    assert all((out_dir / name).stat().st_size > 0 for name in expected)
