"""Build Figure 5 with observed, predicted, and residual maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "outputs/manuscript_current"
TARGETS = ROOT / "data/processed/phase22_cairngorms_surface_targets.parquet"
PREDICTIONS = ROOT / "data/processed/phase29_cairngorms_v2_surface_predictions.parquet"
PERFORMANCE = ROOT / "results/tables/cairngorms_performance.csv"
OUTCOMES = [
    ("canopy_surface_cv", "canopy-height CV", "ratio"),
    ("canopy_rumple", "canopy rumple", "ratio"),
    ("canopy_open_fraction", "canopy openings", "fraction"),
]


def panel_letter(axis: plt.Axes, letter: str) -> None:
    axis.text(
        -0.16,
        1.04,
        letter,
        transform=axis.transAxes,
        fontweight="bold",
        fontsize=11,
    )


def cell_axes(fig: plt.Figure, grid: plt.GridSpec, row: int, col: int):
    cell = grid[row, col].subgridspec(1, 2, width_ratios=[1, 0.045], wspace=0.09)
    return fig.add_subplot(cell[0]), fig.add_subplot(cell[1])


def make_figure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
        }
    )
    targets = pd.read_parquet(TARGETS).reset_index(drop=True)
    predictions = pd.read_parquet(PREDICTIONS)
    predictions = predictions.loc[
        predictions["version"].eq("v2")
        & predictions["model_family"].eq("tessera")
        & predictions["variant"].eq("raw")
    ]
    scores = pd.read_csv(PERFORMANCE)
    scores = scores.loc[
        scores["version"].eq("v2")
        & scores["model_family"].eq("tessera")
        & scores["variant"].eq("raw")
    ].set_index("target")
    assert len(targets) == 17316
    frames = [predictions.loc[predictions["target"].eq(target)] for target, _, _ in OUTCOMES]
    for frame in frames:
        assert len(frame) == len(targets)
        assert set(frame["row_id"]) == set(targets["row_id"])

    scratch, scratch_axis = plt.subplots()
    density_max = max(
        scratch_axis.hexbin(frame["observed"], frame["predicted"], gridsize=43, mincnt=1)
        .get_array()
        .max()
        for frame in frames
    )
    plt.close(scratch)
    density_norm = LogNorm(1, density_max)

    block = targets["spatial_block"].value_counts().index[0]
    spatial = targets.loc[targets["spatial_block"].eq(block)]
    fig = plt.figure(figsize=(10.0, 6.0))
    grid = fig.add_gridspec(2, 3, wspace=0.54, hspace=0.55)

    for col, ((target, label, unit), frame) in enumerate(zip(OUTCOMES, frames)):
        axis, color_axis = cell_axes(fig, grid, 0, col)
        image = axis.hexbin(
            frame["observed"],
            frame["predicted"],
            gridsize=43,
            mincnt=1,
            norm=density_norm,
            cmap="viridis",
            linewidths=0,
            rasterized=True,
        )
        low = min(frame["observed"].min(), frame["predicted"].min())
        high = max(frame["observed"].max(), frame["predicted"].max())
        pad = 0.02 * (high - low)
        axis.set_xlim(low - pad, high + pad)
        axis.set_ylim(low - pad, high + pad)
        axis.plot(
            [low - pad, high + pad],
            [low - pad, high + pad],
            linestyle="--",
            linewidth=0.8,
            color="#B84A43",
        )
        axis.set_box_aspect(1)
        score = scores.loc[target]
        axis.text(
            0.04,
            0.95,
            rf"$R^2={score['r2']:.2f}$" + "\n" + f"RMSE = {score['rmse']:.3f}",
            transform=axis.transAxes,
            va="top",
            fontsize=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
        )
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.set_xlabel(f"LiDAR-observed {label}\n({unit})")
        axis.set_ylabel(f"Model prediction ({unit})")
        panel_letter(axis, "abc"[col])
        if col < 2:
            color_axis.set_axis_off()
        else:
            fig.colorbar(image, cax=color_axis).set_label("Observations per hexagon (log scale)")

        data = spatial[["row_id", "bng_x", "bng_y", target]].merge(
            frame[["row_id", "predicted"]], on="row_id", validate="one_to_one"
        )
        data["residual"] = data["predicted"] - data[target]
        limit = float(np.quantile(np.abs(data["residual"]), 0.99))
        axis, color_axis = cell_axes(fig, grid, 1, col)
        image = axis.scatter(
            data["bng_x"] / 1000,
            data["bng_y"] / 1000,
            c=data["residual"],
            s=28,
            alpha=0.76,
            marker="s",
            linewidths=0,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            rasterized=True,
        )
        axis.set_box_aspect(1)
        axis.set_xlim(spatial["bng_x"].min() / 1000 - 0.04, spatial["bng_x"].max() / 1000 + 0.04)
        axis.set_ylim(spatial["bng_y"].min() / 1000 - 0.04, spatial["bng_y"].max() / 1000 + 0.04)
        axis.set_xlabel("Easting (km)")
        axis.set_ylabel("Northing (km)" if col == 0 else "")
        axis.xaxis.set_major_locator(MaxNLocator(3))
        axis.yaxis.set_major_locator(MaxNLocator(3))
        axis.ticklabel_format(useOffset=False)
        fig.colorbar(image, cax=color_axis, extend="both").set_label(f"Residual ({unit})")
        panel_letter(axis, "def"[col])

    fig.subplots_adjust(left=0.065, right=0.945, top=0.95, bottom=0.10)
    OUT.mkdir(exist_ok=True)
    base = OUT / "figure05"
    fig.savefig(base.with_suffix(".png"), dpi=260, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
