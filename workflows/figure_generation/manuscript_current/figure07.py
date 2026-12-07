"""Build the composition and Dutch transfer-loss Figure 7."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TABLES = ROOT / "results/tables"
OUT = ROOT / "outputs/manuscript_current"
CLASSES = [
    ("larix", "Larix", "#627FB4"),
    ("picea", "Picea", "#37745C"),
    ("pinus", "Pinus", "#9CB945"),
    ("fagus", "Fagus", "#85558C"),
    ("quercus", "Quercus", "#C28A38"),
    ("other_needleleaf", "Other needleleaf", "#5FA5A8"),
    ("other_broadleaf", "Other broadleaf", "#CB6D76"),
]
PAIR_TYPES = [
    ("between", "Across categories", "D"),
    ("conifer", "Conifer pair", "o"),
    ("broadleaf", "Broadleaf pair", "^"),
]


def read_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sites = pd.read_csv(TABLES / "dutch_forest_sites.csv")
    profiles = pd.read_csv(TABLES / "dutch_forest_composition.csv")
    profiles = profiles.loc[profiles["support"].eq("forest_boundary")]
    pairs = pd.read_csv(TABLES / "dutch_composition_transfer_pairs.csv")
    pairs = pairs.loc[pairs["support"].eq("forest_boundary")]
    assert len(sites) == len(profiles) == 20
    assert len(pairs) == 190
    assert set(profiles["site_code"]) == set(sites["site_code"])
    assert np.allclose(profiles[[item[0] for item in CLASSES]].sum(axis=1), 1)
    assert (
        abs(spearmanr(pairs["composition_distance"], pairs["mean_relative_rmse"]).statistic - 0.638)
        < 0.001
    )
    return sites, profiles, pairs


def make_figure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    sites, profiles, pairs = read_results()
    codes = {}
    for category, prefix in (("conifer", "C"), ("broadleaf", "B")):
        selected = sites.loc[sites["forest_group"].eq(category)].sort_values("selection_order")
        codes.update(
            {site: f"{prefix}{index}" for index, site in enumerate(selected["site_code"], 1)}
        )
    ordered = pd.concat(
        [
            sites.loc[sites["forest_group"].eq(category)].sort_values("selection_order")
            for category in ("conifer", "broadleaf")
        ]
    )
    composition = profiles.set_index("site_code").loc[ordered["site_code"]]

    fig = plt.figure(figsize=(7.35, 5.35), facecolor="white")
    left = fig.add_axes([0.075, 0.225, 0.305, 0.665])
    right = fig.add_axes([0.48, 0.245, 0.405, 0.62])
    y = np.arange(len(composition))
    start = np.zeros(len(composition))
    for name, label, color in CLASSES:
        values = composition[name].to_numpy()
        left.barh(y, values, left=start, height=0.77, color=color, label=label)
        start += values
    left.set_yticks(y, [codes[site] for site in ordered["site_code"]])
    left.invert_yaxis()
    left.axhline(9.5, color="#BFC6C3", linewidth=0.8)
    left.set_xlim(0, 1)
    left.set_xticks([0, 0.5, 1])
    left.set_xlabel("Share of mapped tree pixels\nin whole site boundary", labelpad=4)
    left.spines["left"].set_visible(False)
    left.tick_params(axis="y", length=0)
    left.text(-0.12, 1.035, "a", transform=left.transAxes, fontsize=10.5, fontweight="bold")
    left.legend(
        loc="upper left",
        bbox_to_anchor=(-0.02, -0.15),
        frameon=False,
        ncol=2,
        fontsize=6.6,
        columnspacing=0.65,
        handlelength=1.1,
        handletextpad=0.45,
        labelspacing=0.35,
    )

    transfer_norm = Normalize(vmin=1.0, vmax=4.7)
    density = None
    for pair_type, _, marker in PAIR_TYPES:
        subset = pairs.loc[pairs["pair_type"].eq(pair_type)]
        density = right.scatter(
            subset["composition_distance"],
            subset["distance_km"],
            c=subset["mean_relative_rmse"],
            cmap="viridis",
            norm=transfer_norm,
            marker=marker,
            s=30 if marker != "D" else 27,
            edgecolors="white",
            linewidths=0.3,
            alpha=0.88,
            rasterized=True,
        )
    right.set_xlim(0, 0.93)
    right.set_ylim(0, 270)
    right.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    right.set_yticks([0, 50, 100, 150, 200, 250])
    right.set_xlabel("Composition distance (Bray-Curtis)", labelpad=4)
    right.set_ylabel("Geographic distance (km)", labelpad=5)
    right.grid(color="#E7EAE8", linewidth=0.6, zorder=0)
    right.set_axisbelow(True)
    right.text(-0.12, 1.062, "b", transform=right.transAxes, fontsize=10.5, fontweight="bold")
    right.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="",
                markerfacecolor="#737E7B",
                markeredgecolor="white",
                markersize=6,
                label=label,
            )
            for _, label, marker in PAIR_TYPES
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=6.6,
        columnspacing=0.75,
        handletextpad=0.28,
    )
    if density is None:
        raise RuntimeError("No transfer pairs were plotted")
    color_axis = fig.add_axes([0.915, 0.305, 0.013, 0.48])
    colorbar = fig.colorbar(density, cax=color_axis)
    colorbar.set_ticks([1, 2, 3, 4])
    colorbar.set_label("Mean transfer / local RMSE", fontsize=7.2)
    colorbar.ax.tick_params(labelsize=6.8)

    OUT.mkdir(exist_ok=True)
    base = OUT / "figure07"
    fig.savefig(base.with_suffix(".png"), dpi=320, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
