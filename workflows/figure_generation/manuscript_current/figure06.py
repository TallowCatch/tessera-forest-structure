"""Build height-adjusted Cairngorms prediction Figure 6."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "outputs/manuscript_current"
PREDICTIONS = ROOT / "data/processed/phase29_cairngorms_v2_surface_predictions.parquet"
PERFORMANCE = ROOT / "results/tables/cairngorms_performance.csv"
OUTCOMES = [
    ("canopy_surface_cv", "Canopy-height CV"),
    ("canopy_rumple", "Canopy rumple"),
    ("canopy_open_fraction", "Canopy openings"),
]


def adjusted_frames() -> tuple[list[pd.DataFrame], pd.DataFrame]:
    predictions = pd.read_parquet(PREDICTIONS)
    predictions = predictions.loc[
        predictions["version"].eq("v2")
        & predictions["model_family"].eq("tessera")
        & predictions["variant"].eq("height_adjusted")
    ]
    scores = pd.read_csv(PERFORMANCE)
    scores = scores.loc[
        scores["version"].eq("v2")
        & scores["model_family"].eq("tessera")
        & scores["variant"].eq("height_adjusted")
    ].set_index("target")
    frames = [predictions.loc[predictions["target"].eq(target)] for target, _ in OUTCOMES]
    for frame in frames:
        assert len(frame) == 17316
        assert frame["row_id"].is_unique
    return frames, scores


def make_figure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "axes.labelsize": 7.6,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
        }
    )
    frames, scores = adjusted_frames()
    scratch, scratch_axis = plt.subplots()
    maximum = max(
        scratch_axis.hexbin(frame["observed"], frame["predicted"], gridsize=43, mincnt=1)
        .get_array()
        .max()
        for frame in frames
    )
    plt.close(scratch)

    fig = plt.figure(figsize=(7.35, 3.25), facecolor="white")
    starts = (0.115, 0.402, 0.689)
    density = None
    for index, ((target, label), frame) in enumerate(zip(OUTCOMES, frames)):
        axis = fig.add_axes([starts[index], 0.215, 0.222, 0.68])
        density = axis.hexbin(
            frame["observed"],
            frame["predicted"],
            gridsize=43,
            mincnt=1,
            norm=LogNorm(1, maximum),
            cmap="magma",
            linewidths=0,
            rasterized=True,
        )
        lower = min(frame["observed"].min(), frame["predicted"].min())
        upper = max(frame["observed"].max(), frame["predicted"].max())
        padding = 0.02 * (upper - lower)
        axis.set_xlim(lower - padding, upper + padding)
        axis.set_ylim(lower - padding, upper + padding)
        axis.set_box_aspect(1)
        axis.plot(
            [lower - padding, upper + padding],
            [lower - padding, upper + padding],
            color="#B84A43",
            linestyle="--",
            linewidth=0.8,
        )
        score = scores.loc[target]
        axis.text(
            0.045,
            0.95,
            rf"$R^2={score['r2']:.2f}$" + "\n" + f"RMSE = {score['rmse']:.3f}",
            transform=axis.transAxes,
            va="top",
            fontsize=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
        )
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.set_xlabel(f"Observed height-adjusted\n{label.lower()}", labelpad=4)
        if index == 0:
            axis.set_ylabel("Predicted height-adjusted value", labelpad=5)
        axis.text(
            -0.16,
            1.055,
            "abc"[index],
            transform=axis.transAxes,
            fontsize=10.5,
            fontweight="bold",
        )

    if density is None:
        raise RuntimeError("No density panels were rendered")
    color_axis = fig.add_axes([0.923, 0.285, 0.011, 0.53])
    colorbar = fig.colorbar(density, cax=color_axis)
    colorbar.set_label("Units per hexagon", fontsize=7.2)
    colorbar.ax.tick_params(labelsize=6.8)
    OUT.mkdir(exist_ok=True)
    base = OUT / "figure06"
    fig.savefig(
        base.with_suffix(".png"),
        dpi=320,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.14,
    )
    fig.savefig(base.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
