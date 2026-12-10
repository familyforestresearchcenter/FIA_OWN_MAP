"""Render a symbology preview PNG (with a color legend; no scale bar, north arrow or graticule) for each HUC-8 trial output.
Reads outputs/DFF/<HUC8>_<Name>/<HUC8>_Final_Encoded.tif, crops the view to the raster extent, clips pixels to the HUC-8 polygon, and overlays state
boundaries (thin black) and the HUC-8 outline (thicker red). Code 0 / nodata is transparent.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Rectangle
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds

REPO_ROOT = Path(__file__).resolve().parents[2]
INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", REPO_ROOT / "INPUTS"))
PIPELINE_PACKAGE_DATA = REPO_ROOT / "packages" / "ownership_pipeline" / "src" / "ownership_pipeline" / "package_data"
STATE_BOUNDARIES = INPUTS_ROOT / "census_cb_2019" / "cb_2019_us_state_500k.shp"
LEGEND_ORDER = (
    "Family Forest", "Corporate Forest", "Federal Forest", "State Forest", "Local Forest",
    "Tribal Forest", "Unknown Forest", "Non Forest", "Water",
)
HUC_JSON = INPUTS_ROOT / "State_GDBs" / "DFF_Sampling" / "USGS_HUC8_NRCS_DFF.json"
HUC_FOLDER = re.compile(r"^\d{8}_")
MAX_PIXELS = 4000
HUC_OUTLINE_COLOR = "#d6001c"


def group_colors() -> dict[str, str]:
    return json.loads((PIPELINE_PACKAGE_DATA / "curated_symbology_colors.json").read_text())["curated_symbology_group"]


def color_lookup() -> np.ndarray:
    colors = group_colors()
    entries = json.loads((PIPELINE_PACKAGE_DATA / "default_final_encodings.json").read_text())["final_encoded_codes"]
    lut = np.zeros((256, 4), dtype=np.uint8)
    for entry in entries:
        hex_color = colors[entry["curated_symbology_group"]].lstrip("#")
        lut[int(entry["raster_code"])] = [int(hex_color[i : i + 2], 16) for i in (0, 2, 4)] + [255]
    return lut


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--huc", help="Single HUC-8 code to render (default: every HUC folder under the DFF directory).")
    parser.add_argument("--dff-dir", type=Path, default=REPO_ROOT / "outputs" / "DFF")
    parser.add_argument("--huc-json", type=Path, default=HUC_JSON)
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def read_codes(raster_path: Path, max_pixels: int = MAX_PIXELS):
    """Read band 1 decimated (mode) so the longer side is at most max_pixels; returns codes, bounds, crs."""
    with rasterio.open(raster_path) as source:
        scale = min(1.0, max_pixels / max(source.width, source.height))
        shape = (max(1, round(source.height * scale)), max(1, round(source.width * scale)))
        codes = source.read(1, out_shape=shape, resampling=Resampling.mode)
        return codes, source.bounds, source.crs


def draw_legend(figure) -> None:
    """Opaque legend box (inches from the bottom-left corner) so it stays readable on the transparent background."""
    colors = group_colors()
    pitch, pad = 0.2, 0.1
    box_height = pad * 2 + pitch * len(LEGEND_ORDER)
    inches = figure.dpi_scale_trans
    ax = figure.axes[0]
    ax.add_patch(Rectangle((0.1, 0.1), 1.9, box_height, transform=inches, facecolor="white", edgecolor="#555555", lw=0.8, zorder=10))
    for row, name in enumerate(LEGEND_ORDER):
        y = 0.1 + pad + (len(LEGEND_ORDER) - 1 - row) * pitch
        ax.add_patch(Rectangle((0.2, y + 0.02), 0.28, 0.16, transform=inches, facecolor=colors[name], edgecolor="#555555", lw=0.5, zorder=11))
        ax.text(0.58, y + 0.1, name, transform=inches, fontsize=9, va="center", zorder=11)


def render_huc(folder: Path, states: gpd.GeoDataFrame, hucs: gpd.GeoDataFrame, dpi: int) -> Path:
    huc8 = folder.name[:8]
    codes, bounds, crs = read_codes(folder / f"{huc8}_Final_Encoded.tif")
    outline = hucs.loc[hucs["huc8"] == huc8]
    if outline.empty:
        raise SystemExit(f"HUC {huc8} not found in the HUC JSON")

    outline = outline.to_crs(crs)
    image = color_lookup()[codes]
    # Pixels outside the HUC are not "unknown"; they lie in the raster extent outside the HUC outline.
    outside = geometry_mask(
        outline.geometry, out_shape=codes.shape, transform=from_bounds(*bounds, codes.shape[1], codes.shape[0])
    )
    image[outside] = 0

    figure = plt.figure(figsize=(codes.shape[1] / dpi, codes.shape[0] / dpi), dpi=dpi)
    ax = figure.add_axes([0, 0, 1, 1])
    ax.imshow(image, extent=(bounds.left, bounds.right, bounds.bottom, bounds.top), interpolation="nearest", zorder=2)
    states.to_crs(crs).boundary.plot(ax=ax, color="black", linewidth=0.4, zorder=3)
    outline.boundary.plot(ax=ax, color=HUC_OUTLINE_COLOR, linewidth=1.2, zorder=4)
    ax.set_xlim(bounds.left, bounds.right)
    ax.set_ylim(bounds.bottom, bounds.top)
    ax.set_aspect("auto")
    ax.axis("off")
    draw_legend(figure)
    path = folder / f"{huc8}_symbology_preview.png"
    figure.savefig(path, dpi=dpi, transparent=True)
    plt.close(figure)
    return path


def main() -> None:
    args = parse_args()
    folders = sorted(p for p in args.dff_dir.iterdir() if p.is_dir() and HUC_FOLDER.match(p.name))
    if args.huc:
        folders = [p for p in folders if p.name.startswith(f"{args.huc}_")]
        if not folders:
            raise SystemExit(f"No HUC folder for {args.huc} under {args.dff_dir}")
    states = gpd.read_file(STATE_BOUNDARIES)
    hucs = gpd.read_file(args.huc_json)
    for folder in folders:
        print(render_huc(folder, states, hucs, args.dpi))


if __name__ == "__main__":
    main()
