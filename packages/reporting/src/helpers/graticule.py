"""Latitude/longitude graticule drawn as edge ticks and labels around the map frame."""
from __future__ import annotations

import numpy as np

from .page import METERS_PER_PAGE_INCH

GRATICULE_STEP = 4.0
MINOR_TICK_STEP = GRATICULE_STEP / 6
GRATICULE_GRAY = "#b2b2b2"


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
