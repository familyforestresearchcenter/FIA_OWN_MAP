"""Page geometry and page-space map furniture (legend, scale bar, north arrow)."""
from __future__ import annotations

from matplotlib.patches import Polygon, Rectangle

LEGEND_ORDER = (
    "Family Forest", "Corporate Forest", "Federal Forest", "State Forest", "Local Forest",
    "Tribal Forest", "Unknown Forest", "Non Forest", "Water",
)

PAGE_W, PAGE_H = 11.0, 8.5
FRAME = (0.42, 0.27, 10.66, 8.29)  # left, bottom, right, top in page inches
MAP_SCALE = 18_717_127
MAP_CENTER = (-131_941.37, 1_727_940.47)  # EPSG:5070 metres
METERS_PER_PAGE_INCH = 0.0254 * MAP_SCALE
FRAME_WIDTH_PT = 1.0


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
