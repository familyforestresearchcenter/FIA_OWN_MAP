"""Render the national encoded ownership layer as the research map (PNG and PDF; no logos).
Layout, projection (Albers / EPSG:5070), map extent, graticule, scale bar and element positions follow the
"Layout2" page (11 x 8.5 in) of the original ArcGIS Pro project (MyProject.aprx).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling

from ..helpers.graticule import draw_graticule
from ..helpers.page import (
    FRAME,
    FRAME_WIDTH_PT,
    MAP_CENTER,
    METERS_PER_PAGE_INCH,
    PAGE_H,
    PAGE_W,
    draw_legend,
    draw_north_arrow,
    draw_scale_bar,
)
from ..helpers.symbology import color_lookup, group_colors

REPO_ROOT = Path(__file__).resolve().parents[4]
INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", REPO_ROOT / "INPUTS"))
STATE_BOUNDARIES = INPUTS_ROOT / "census_cb_2019" / "cb_2019_us_state_500k.shp"
NON_CONUS = {"AK", "HI", "PR", "VI", "GU", "MP", "AS"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raster", type=Path, default=REPO_ROOT / "outputs" / "2025" / "stitched" / "US_Final_Encoded.tif")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "2025" / "stitched" / "research_map")
    parser.add_argument("--dpi", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lut = color_lookup()
    colors = group_colors()

    with rasterio.open(args.raster) as source:
        # Resample to one raster pixel per output pixel at the requested dpi.
        width_pixels = round((source.bounds.right - source.bounds.left) / METERS_PER_PAGE_INCH * args.dpi)
        height_pixels = round(width_pixels * source.height / source.width)
        codes = source.read(1, out_shape=(height_pixels, width_pixels), resampling=Resampling.mode)
        bounds, crs = source.bounds, source.crs
    image = lut[codes]

    half_w = (FRAME[2] - FRAME[0]) / 2 * METERS_PER_PAGE_INCH
    half_h = (FRAME[3] - FRAME[1]) / 2 * METERS_PER_PAGE_INCH
    extent = (MAP_CENTER[0] - half_w, MAP_CENTER[0] + half_w, MAP_CENTER[1] - half_h, MAP_CENTER[1] + half_h)

    states = gpd.read_file(STATE_BOUNDARIES)
    states = states.loc[~states["STUSPS"].isin(NON_CONUS)].to_crs(crs)

    figure = plt.figure(figsize=(PAGE_W, PAGE_H), dpi=args.dpi)
    ax = figure.add_axes([FRAME[0] / PAGE_W, FRAME[1] / PAGE_H, (FRAME[2] - FRAME[0]) / PAGE_W, (FRAME[3] - FRAME[1]) / PAGE_H])
    ax.imshow(image, extent=(bounds.left, bounds.right, bounds.bottom, bounds.top), interpolation="nearest", zorder=2)
    states.boundary.plot(ax=ax, color="black", linewidth=0.4, zorder=3)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(FRAME_WIDTH_PT)
        spine.set_zorder(10)
    draw_graticule(ax, Transformer.from_crs("EPSG:4326", crs, always_xy=True), extent)

    page = figure.add_axes([0, 0, 1, 1], zorder=5)
    page.set_xlim(0, PAGE_W)
    page.set_ylim(0, PAGE_H)
    page.axis("off")
    draw_legend(page, colors)
    draw_scale_bar(page)
    draw_north_arrow(page)
    page.set_xlim(0, PAGE_W)
    page.set_ylim(0, PAGE_H)

    for suffix in ("png", "pdf"):
        path = args.output_dir / f"US_Forest_Ownership_2025_research_map.{suffix}"
        figure.savefig(path, dpi=args.dpi)
        print(path)


if __name__ == "__main__":
    main()
