"""Render the national encoded ownership layer as the research map (PNG and PDF; no logos).
Layout, projection (Albers / EPSG:5070), map extent, graticule, scale bar and element positions follow the
"Layout2" page (11 x 8.5 in) of the original ArcGIS Pro project (MyProject.aprx).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Polygon, Rectangle
from pyproj import Transformer
from rasterio.enums import Resampling

REPO_ROOT = Path(__file__).resolve().parent
INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", REPO_ROOT / "INPUTS"))
PACKAGE_DATA = REPO_ROOT / "packages" / "ownership_pipeline" / "src" / "ownership_pipeline" / "package_data"
STATE_BOUNDARIES = INPUTS_ROOT / "census_cb_2019" / "cb_2019_us_state_500k.shp"
LEGEND_ORDER = (
    "Family Forest", "Corporate Forest", "Federal Forest", "State Forest", "Local Forest",
    "Tribal Forest", "Unknown Forest", "Non Forest", "Water",
)
NON_CONUS = {"AK", "HI", "PR", "VI", "GU", "MP", "AS"}

PAGE_W, PAGE_H = 11.0, 8.5
FRAME = (0.42, 0.27, 10.66, 8.29)  # left, bottom, right, top in page inches
MAP_SCALE = 18_717_127
MAP_CENTER = (-131_941.37, 1_727_940.47)  # EPSG:5070 metres
METERS_PER_PAGE_INCH = 0.0254 * MAP_SCALE
GRATICULE_STEP = 4.0
MINOR_TICK_STEP = GRATICULE_STEP / 6
GRATICULE_GRAY = "#b2b2b2"
FRAME_WIDTH_PT = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raster", type=Path, default=REPO_ROOT / "outputs" / "2025" / "stitched" / "US_Final_Encoded.tif")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "2025" / "stitched" / "research_map")
    parser.add_argument("--dpi", type=int, default=1000)
    return parser.parse_args()


def group_colors() -> dict[str, str]:
    return json.loads((PACKAGE_DATA / "curated_symbology_colors.json").read_text())["curated_symbology_group"]


def color_lookup() -> np.ndarray:
    colors = group_colors()
    entries = json.loads((PACKAGE_DATA / "default_final_encodings.json").read_text())["final_encoded_codes"]
    lut = np.zeros((256, 4), dtype=np.uint8)
    for entry in entries:
        hex_color = colors[entry["curated_symbology_group"]].lstrip("#")
        lut[int(entry["raster_code"])] = [int(hex_color[i : i + 2], 16) for i in (0, 2, 4)] + [255]
    return lut


def edge_crossings(x, y, edge_value, axis):
    """Interpolated points where a polyline crosses x == edge_value (axis 0) or y == edge_value (axis 1)."""
    coord, other = (x, y) if axis == 0 else (y, x)
    delta = coord - edge_value
    index = np.flatnonzero(delta[:-1] * delta[1:] < 0)
    fraction = -delta[index] / (delta[index + 1] - delta[index])
    return other[index] + fraction * (other[index + 1] - other[index])


def draw_graticule(ax, to_map, extent) -> None:
    left, right, bottom, top = extent
    inch = METERS_PER_PAGE_INCH
    label_style = {"fontsize": 7, "color": GRATICULE_GRAY, "family": "Tahoma", "clip_on": False}
    lats = np.arange(-90, 90 + 1e-9, MINOR_TICK_STEP)
    lons = np.arange(-180, 180 + 1e-9, MINOR_TICK_STEP)
    path_lons = np.linspace(-150, -40, 3000)
    path_lats = np.linspace(5, 70, 3000)

    for lat in lats:
        is_major = abs(lat / GRATICULE_STEP - round(lat / GRATICULE_STEP)) < 1e-6
        x, y = to_map.transform(path_lons, np.full_like(path_lons, lat))
        if is_major:
            ax.plot(x, y, color=GRATICULE_GRAY, lw=0.5, zorder=4)
        for edge, sign, ha in ((left, -1, "right"), (right, 1, "left")):
            for y_hit in edge_crossings(x, y, edge, 0):
                if not bottom < y_hit < top:
                    continue
                length = (0.069 if is_major else 0.028) * inch
                ax.plot([edge, edge + sign * length], [y_hit, y_hit], color=GRATICULE_GRAY, lw=0.5 if is_major else 0.3,
                        zorder=4, clip_on=False)
                if is_major:
                    ax.text(edge + sign * (0.069 + 0.04) * inch, y_hit, f"{abs(lat):.0f}°{'N' if lat >= 0 else 'S'}",
                            ha=ha, va="center", **label_style)

    for lon in lons:
        is_major = abs(lon / GRATICULE_STEP - round(lon / GRATICULE_STEP)) < 1e-6
        x, y = to_map.transform(np.full_like(path_lats, lon), path_lats)
        if is_major:
            ax.plot(x, y, color=GRATICULE_GRAY, lw=0.5, zorder=4)
        for edge, sign, va in ((top, 1, "bottom"), (bottom, -1, "top")):
            for x_hit in edge_crossings(x, y, edge, 1):
                if not left < x_hit < right:
                    continue
                length = (0.069 if is_major else 0.028) * inch
                ax.plot([x_hit, x_hit], [edge, edge + sign * length], color=GRATICULE_GRAY, lw=0.5 if is_major else 0.3,
                        zorder=4, clip_on=False)
                if is_major:
                    ax.text(x_hit, edge + sign * (0.069 + 0.03) * inch, f"{abs(lon):.0f}°{'E' if lon >= 0 else 'W'}",
                            ha="center", va=va, **label_style)


def draw_legend(page, colors) -> None:
    x0, top, pitch = 0.77, 1.92, 0.165
    for row, name in enumerate(LEGEND_ORDER):
        y = top - 0.11 - row * pitch
        edge = "#8c8c8c" if name == "Non Forest" else colors[name]
        page.add_patch(Rectangle((x0, y), 0.18, 0.11, facecolor=colors[name], edgecolor=edge, lw=0.4))
        page.text(x0 + 0.26, y + 0.055, name, fontsize=8.5, family="Arial", va="center")


def draw_scale_bar(page) -> None:
    x0, y = 7.2, 0.64
    per_km = 1000 / METERS_PER_PAGE_INCH
    page.plot([x0, x0 + 1000 * per_km], [y, y], color="black", lw=0.8)
    for km, height in ((0, 0.08), (125, 0.04), (250, 0.04), (375, 0.04), (500, 0.08), (1000, 0.08)):
        page.plot([x0 + km * per_km] * 2, [y, y + height], color="black", lw=0.8)
    for km in (0, 250, 500, 1000):
        page.text(x0 + km * per_km, y - 0.04, f"{km:,}", ha="center", va="top", fontsize=8, family="Arial")
    page.text(x0 + 1000 * per_km + 0.22, y - 0.04, "Kilometers", ha="left", va="top", fontsize=8, family="Arial")


def draw_north_arrow(page) -> None:
    cx = 6.44
    page.add_patch(Polygon([(cx, 0.80), (cx - 0.11, 0.50), (cx, 0.58)], closed=True, facecolor="black", edgecolor="black", lw=0.6))
    page.add_patch(Polygon([(cx, 0.80), (cx + 0.11, 0.50), (cx, 0.58)], closed=True, facecolor="white", edgecolor="black", lw=0.6))
    page.text(cx, 0.84, "N", ha="center", va="bottom", fontsize=10, family="Arial", weight="bold")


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
