#!/usr/bin/env python3
"""Build the current manuscript study-landscapes Figure 1."""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure01_support import (
    LABEL_OFFSETS_KM,
    cairngorms_boundary,
    configure_style,
    densest_detail_bounds,
)
from matplotlib.patches import Rectangle
from PIL import Image, ImageEnhance
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "outputs/manuscript_current"
sys.path.insert(0, str(ROOT / "workflows/figure_generation"))
import make_figures as source  # noqa: E402

RED = "#b54845"
LABEL_RED = "#8e2727"
NATIONAL_BOUNDS = (20000.0, 295000.0, 298000.0, 625000.0)


def red_callout(ax, x, y, letter):
    ax.text(
        x,
        y,
        letter,
        ha="left",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color=LABEL_RED,
        zorder=12,
        bbox={
            "boxstyle": "square,pad=0.16",
            "facecolor": "white",
            "edgecolor": RED,
            "linewidth": 0.65,
        },
    )


def map_units(ax, frame, x_col, y_col, value_col, boundary, letter, scale):
    x = frame[x_col].to_numpy()
    y = frame[y_col].to_numpy()
    span = max(np.ptp(x), np.ptp(y))
    mid_x, mid_y = (np.min(x) + np.max(x)) / 2, (np.min(y) + np.max(y)) / 2
    half = span * 0.56
    ax.set(xlim=(mid_x - half, mid_x + half), ylim=(mid_y - half, mid_y + half))
    boundary.boundary.plot(ax=ax, color="#6b7772", linewidth=0.7, zorder=1)
    image = ax.scatter(
        x,
        y,
        c=frame[value_col],
        cmap="viridis",
        vmin=0.12,
        vmax=0.95,
        s=1.5 if letter == "b" else 3.8,
        marker="s",
        linewidths=0,
        rasterized=True,
        zorder=3,
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.text(
        0.02,
        0.98,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
        zorder=9,
    )
    left = mid_x - half + 0.08 * 2 * half
    bottom = mid_y - half + 0.075 * 2 * half
    ax.plot([left, left + scale], [bottom, bottom], color="#202a27", lw=1.1, zorder=6)
    ax.text(
        left + scale / 2,
        bottom + 0.018 * 2 * half,
        f"{scale / 1000:g} km",
        ha="center",
        va="bottom",
        fontsize=6.2,
        zorder=7,
    )
    return image


def locator(ax, world, cairn, sav):
    europe = world.to_crs("EPSG:3035")
    ax.add_patch(
        Rectangle(
            (2850000, 2600000), 1500000, 1850000, facecolor="#e9eef0", edgecolor="none", zorder=-2
        )
    )
    europe.cx[2850000:4350000, 2600000:4450000].plot(
        ax=ax, facecolor="white", edgecolor="#a6afab", linewidth=0.45, zorder=0
    )
    for country in ("United Kingdom", "Netherlands"):
        europe[europe["ADMIN"] == country].plot(
            ax=ax, facecolor="white", edgecolor="#70817a", linewidth=0.6, zorder=1
        )
    project = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    cx, cy = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True).transform(
        float(cairn.bng_x.median()), float(cairn.bng_y.median())
    )
    sx, sy = Transformer.from_crs("EPSG:28992", "EPSG:4326", always_xy=True).transform(
        float(sav.rd_x.median()), float(sav.rd_y.median())
    )
    for lon, lat, label, size in [(cx, cy, "b", 230000), (sx, sy, "c", 85000)]:
        x, y = project.transform(lon, lat)
        ax.add_patch(
            Rectangle(
                (x - size / 2, y - size / 2),
                size,
                size,
                fill=False,
                edgecolor=RED,
                lw=0.9,
                zorder=4,
            )
        )
        ax.scatter(x, y, s=25, facecolor=RED, edgecolor="white", lw=0.5, zorder=5)
        red_callout(ax, x - size / 2, y + size / 2 + 15000, label)
    nl_corners = [
        project.transform(lon, lat)
        for lon, lat in [(3.0, 50.7), (3.0, 53.7), (7.5, 50.7), (7.5, 53.7)]
    ]
    x0 = min(point[0] for point in nl_corners)
    x1 = max(point[0] for point in nl_corners)
    y0 = min(point[1] for point in nl_corners)
    y1 = max(point[1] for point in nl_corners)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=RED, lw=0.9))
    red_callout(ax, x1 + 15000, y1, "d")
    ax.set(xlim=(2850000, 4350000), ylim=(2600000, 4450000))
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.text(
        0.02,
        0.98,
        "a",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
    )


def dutch_map(ax, units, sites, boundaries, mainland, norm):
    xmin, ymin, xmax, ymax = NATIONAL_BOUNDS
    mainland.boundary.plot(ax=ax, color="#8c9992", linewidth=0.55, zorder=1)
    boundaries.boundary.plot(ax=ax, color="#667a70", linewidth=0.65, zorder=2)
    image = ax.scatter(
        units.rd_x,
        units.rd_y,
        c=units.ahn4_height_cv,
        cmap="viridis",
        norm=norm,
        s=1.9,
        marker="s",
        linewidths=0,
        rasterized=True,
        zorder=3,
    )
    for site in sites.itertuples(index=False):
        code = source.site_codes(sites)[site.site_name]
        dx, dy = LABEL_OFFSETS_KM[code]
        x, y = site.centroid_x + 1000 * dx, site.centroid_y + 1000 * dy
        label = ax.text(x, y, code, ha="center", va="center", fontsize=5.2, zorder=5)
        label.set_path_effects([pe.withStroke(linewidth=1.2, foreground="white")])
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax))
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.text(
        0.02,
        0.98,
        "d",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
    )
    x0, y0 = xmin + 0.08 * (xmax - xmin), ymin + 0.06 * (ymax - ymin)
    ax.plot([x0, x0 + 50000], [y0, y0], color="#202a27", lw=1.1)
    ax.text(x0 + 25000, y0 + 7000, "50 km", ha="center", va="bottom", fontsize=6.2)
    return image


def zoom_box(overview, bounds, label):
    x0, y0, x1, y1 = bounds
    if label == "g":
        overview.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white", lw=3.0, zorder=8)
        )
    overview.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor=RED,
            lw=1.2 if label == "g" else 0.85,
            zorder=9,
        )
    )
    if label == "g":
        mid_x = (x0 + x1) / 2
        overview.plot([mid_x, mid_x], [y1, y1 + 10000], color=RED, lw=0.65, zorder=10)
        red_callout(overview, mid_x, y1 + 10000, label)
    else:
        red_callout(overview, x1, y1, label)


def current_satellite_detail(ax, panel, bounds, letter, frame, x_col, y_col):
    """Draw an EOX Sentinel-2 cloudless close-up with the mapped units."""
    crs, year = {
        "e": ("EPSG:27700", 2023),
        "f": ("EPSG:28992", 2021),
        "g": ("EPSG:28992", 2021),
    }[panel]
    x0, y0, x1, y1 = bounds
    source_bounds = (x0, x1, y0, y1)
    image = Image.fromarray(source.satellite_context(source_bounds, crs, year))
    image = ImageEnhance.Brightness(image).enhance(1.10)
    image = ImageEnhance.Contrast(image).enhance(1.20)
    ax.imshow(image, extent=(x0, x1, y0, y1), origin="upper")
    selected = frame[frame[x_col].between(x0, x1) & frame[y_col].between(y0, y1)]
    ax.scatter(
        selected[x_col],
        selected[y_col],
        marker="s",
        s=4.5,
        facecolors="none",
        edgecolors="black",
        linewidths=0.32,
        rasterized=True,
        zorder=2,
    )
    ax.scatter(
        selected[x_col],
        selected[y_col],
        marker="s",
        s=4.5,
        facecolors="none",
        edgecolors="white",
        linewidths=0.17,
        rasterized=True,
        zorder=3,
    )
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.text(
        0.02,
        0.98,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        fontweight="bold",
        zorder=11,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 0.6},
    )
    scale = 500
    left, bottom = x0 + 0.06 * (x1 - x0), y0 + 0.06 * (y1 - y0)
    ax.plot([left, left + scale], [bottom, bottom], color="white", lw=2.6, zorder=5)
    ax.plot([left, left + scale], [bottom, bottom], color="#202a27", lw=1.2, zorder=6)
    ax.text(
        left + scale / 2,
        bottom + 0.02 * (y1 - y0),
        "500 m",
        ha="center",
        va="bottom",
        fontsize=6.2,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.5},
        zorder=6,
    )


def main():
    configure_style(source)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cairn = pd.read_parquet(source.CAIRN_TARGETS)
    sav = pd.read_parquet(source.SAVELSBOS_TARGETS)
    dutch = pd.read_parquet(source.DUTCH_COHORT)
    sites, boundaries, codes = source.selected_dutch_boundaries()
    world = gpd.read_file(source.NATURAL_EARTH).to_crs("EPSG:4326")
    park = cairngorms_boundary().to_crs("EPSG:27700")
    sav_boundary = gpd.read_file(
        ROOT / "data/processed/savelsbos_site.gpkg", layer="natura_site"
    ).to_crs("EPSG:28992")
    mainland = source.country_outline().explode(index_parts=False)
    mainland = mainland[(mainland.geometry.centroid.x > 0) & (mainland.geometry.centroid.y > 0)]
    norm = mpl.colors.Normalize(vmin=0.2, vmax=0.7, clip=True)

    fig = plt.figure(figsize=(7.08, 5.0), facecolor="white")
    top = [
        fig.add_axes(box)
        for box in [
            (0.01, 0.52, 0.24, 0.41),
            (0.27, 0.52, 0.21, 0.41),
            (0.50, 0.52, 0.21, 0.41),
            (0.735, 0.52, 0.215, 0.41),
        ]
    ]
    bottom = [
        fig.add_axes(box)
        for box in [(0.035, 0.08, 0.27, 0.38), (0.365, 0.08, 0.27, 0.38), (0.695, 0.08, 0.27, 0.38)]
    ]
    locator(top[0], world, cairn, sav)
    map_units(top[1], cairn, "bng_x", "bng_y", "canopy_surface_cv", park, "b", 10000)
    map_units(top[2], sav, "rd_x", "rd_y", "ahn4_height_cv", sav_boundary, "c", 1000)
    dutch_map(top[3], dutch, sites, boundaries, mainland, norm)
    for axis, label in [(top[1], "Cairngorms"), (top[2], "Savelsbos")]:
        axis.text(
            0.03,
            0.88,
            label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=6.2,
            color="#38443f",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 0.8},
            zorder=9,
        )
    top[3].text(
        0.03,
        0.89,
        "C: conifer\nB: broadleaf",
        transform=top[3].transAxes,
        ha="left",
        va="top",
        fontsize=5.8,
        linespacing=1.3,
        color="#38443f",
        zorder=9,
    )

    cairn_zoom = (281110.0, 283110.0, 799520.0, 801520.0)
    sav_zoom = (179842.19, 181842.19, 312983.87, 314983.87)
    c4_name = next(name for name, code in codes.items() if code == "C4")
    c4 = dutch[dutch.site_name == c4_name]
    c4_zoom = densest_detail_bounds(c4)
    cairn_box = (cairn_zoom[0], cairn_zoom[2], cairn_zoom[1], cairn_zoom[3])
    sav_box = (sav_zoom[0], sav_zoom[2], sav_zoom[1], sav_zoom[3])
    for axis, bounds, letter, frame, x_col, y_col in [
        (bottom[0], cairn_box, "e", cairn, "bng_x", "bng_y"),
        (bottom[1], sav_box, "f", sav, "rd_x", "rd_y"),
        (bottom[2], c4_zoom, "g", c4, "rd_x", "rd_y"),
    ]:
        current_satellite_detail(axis, letter, bounds, letter, frame, x_col, y_col)
    for overview, bounds, label in [
        (top[1], cairn_box, "e"),
        (top[2], sav_box, "f"),
        (top[3], c4_zoom, "g"),
    ]:
        zoom_box(overview, bounds, label)
    # Each map has a nearby scale; b and c retain the same shared range.
    for x, scale_norm, ticks in [
        (0.478, mpl.colors.Normalize(0.12, 0.95), [0.2, 0.5, 0.8]),
        (0.695, mpl.colors.Normalize(0.12, 0.95), [0.2, 0.5, 0.8]),
        (0.953, norm, [0.2, 0.4, 0.6]),
    ]:
        bar_axis = fig.add_axes((x, 0.635, 0.007, 0.18))
        bar = fig.colorbar(
            mpl.cm.ScalarMappable(norm=scale_norm, cmap="viridis"), cax=bar_axis, extend="both"
        )
        bar.set_ticks(ticks)
        bar.ax.set_title("CV", fontsize=6.2, pad=2)
        bar.ax.tick_params(labelsize=5.8, length=1.7, pad=1)
    fig.savefig(OUTPUT / "figure01.png", dpi=360, facecolor="white")
    fig.savefig(OUTPUT / "figure01.pdf", dpi=360, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
