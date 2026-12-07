"""Small map helpers specific to the current manuscript Figure 1."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
PARK_CACHE = ROOT / "data/external/cairngorms_national_park.geojson"

LABEL_OFFSETS_KM = {
    "C1": (-36, -18),
    "C2": (12, -8),
    "C3": (-18, 7),
    "C4": (-16, 13),
    "C5": (-12, -11),
    "C6": (20, 4),
    "C7": (16, 6),
    "C8": (-16, -9),
    "C9": (-15, -8),
    "C10": (20, -6),
    "B1": (-19, -10),
    "B2": (14, -10),
    "B3": (16, 9),
    "B4": (-19, -4),
    "B5": (-18, 2),
    "B6": (16, 5),
    "B7": (-15, -3),
    "B8": (34, -8),
    "B9": (20, 6),
    "B10": (20, -9),
}


def configure_style(source) -> None:
    source.configure_style()
    mpl.rcParams.update(
        {
            "font.size": 8.4,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
        }
    )


def cairngorms_boundary() -> gpd.GeoDataFrame:
    if not PARK_CACHE.exists():
        response = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "q": "Cairngorms National Park, Scotland",
                "format": "geojson",
                "polygon_geojson": 1,
                "limit": 1,
            },
            headers={"User-Agent": "TesseraForestStructureFigure/1.0 (research figure)"},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("features"):
            raise RuntimeError("OpenStreetMap returned no Cairngorms boundary")
        PARK_CACHE.parent.mkdir(parents=True, exist_ok=True)
        PARK_CACHE.write_text(json.dumps(payload), encoding="utf-8")
    return gpd.read_file(PARK_CACHE).to_crs("EPSG:3857")


def densest_detail_bounds(
    site_units: pd.DataFrame, span: float = 3000.0
) -> tuple[float, float, float, float]:
    x = site_units["rd_x"].to_numpy(dtype=float)
    y = site_units["rd_y"].to_numpy(dtype=float)
    if len(x) < 1000:
        mid_x, mid_y = float(np.median(x)), float(np.median(y))
    else:
        grid_x = np.floor(x / 1000).astype(int)
        grid_y = np.floor(y / 1000).astype(int)
        grid = pd.Series(list(zip(grid_x, grid_y, strict=True)))
        dense_cell = grid.value_counts().index[0]
        selected = (grid_x == dense_cell[0]) & (grid_y == dense_cell[1])
        mid_x, mid_y = float(np.median(x[selected])), float(np.median(y[selected]))
    return (
        mid_x - span / 2,
        mid_y - span / 2,
        mid_x + span / 2,
        mid_y + span / 2,
    )
