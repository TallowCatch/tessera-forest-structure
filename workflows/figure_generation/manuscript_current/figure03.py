"""Build observed canopy relationships above their held-out height fits."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "outputs/manuscript_current"
TARGETS = ROOT / "data/processed/cairngorms_surface_targets.parquet"
HEIGHT_DIR = ROOT / "data/interim/cairngorms_height_adjusted"

OUTCOMES = [
    ("canopy_surface_cv", "Canopy-height CV", "ratio"),
    ("canopy_rumple", "Canopy rumple", "ratio"),
    ("canopy_open_fraction", "Canopy openings", "fraction"),
]
ADJUSTED_TARGETS = [
    "canopy_surface_sd_m",
    "canopy_surface_cv",
    "canopy_surface_rcv",
    "canopy_rumple",
    "canopy_open_fraction",
    "canopy_height_kurtosis",
]


def held_out_components(n_units: int) -> np.ndarray:
    values = np.full((n_units, len(ADJUSTED_TARGETS)), np.nan, dtype=np.float32)
    owner = np.zeros(n_units, dtype=np.int8)
    for fold in range(5):
        with np.load(HEIGHT_DIR / f"fold_{fold}.npz") as source:
            test = source["test_indices"].astype(np.int64)
            values[test] = source["height_test_predictions"].astype(np.float32)
            owner[test] += 1
    if not np.all(owner == 1) or not np.isfinite(values).all():
        raise RuntimeError("Height components do not cover each unit exactly once")
    return values


def panel_letter(axis: plt.Axes, letter: str) -> None:
    axis.text(
        -0.13,
        1.025,
        letter,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
    )


def make_figure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.7,
            "axes.labelsize": 7.7,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    frame = pd.read_parquet(TARGETS).reset_index(drop=True)
    components = held_out_components(len(frame))
    mean_height = frame["canopy_mean_height_m"].to_numpy(dtype=float)
    p95_height = frame["canopy_p95_height_m"].to_numpy(dtype=float)

    fig = plt.figure(figsize=(7.2, 5.1), facecolor="white")
    starts = (0.065, 0.370, 0.675)
    plot_width = 0.220
    bar_gap = 0.018
    bar_width = 0.008
    bar_height = 0.285
    top_binned = []

    for col, (target, title, unit) in enumerate(OUTCOMES):
        left = starts[col]
        fig.text(left + plot_width / 2, 0.968, title, ha="center", va="top", fontsize=8.4)

        observed_axis = fig.add_axes([left, 0.575, plot_width, 0.325])
        observed = frame[target].to_numpy(dtype=float)
        density = observed_axis.hexbin(
            mean_height,
            observed,
            gridsize=43,
            mincnt=1,
            cmap="magma",
            linewidths=0,
        )
        observed_axis.set_xlim(5, 33)
        observed_axis.set_xlabel("Mean canopy height (m)")
        observed_axis.set_ylabel(f"Observed value ({unit})")
        observed_axis.grid(color="#e2e4e5", linewidth=0.4, alpha=0.6)
        observed_axis.set_axisbelow(True)
        panel_letter(observed_axis, "abc"[col])
        top_binned.append(density)

        fitted_axis = fig.add_axes([left, 0.105, plot_width, 0.325])
        fitted = components[:, ADJUSTED_TARGETS.index(target)]
        lower, upper = np.quantile(fitted, [0.01, 0.99])
        fitted_image = fitted_axis.hexbin(
            mean_height,
            p95_height,
            C=fitted,
            reduce_C_function=np.mean,
            gridsize=43,
            mincnt=1,
            cmap="viridis",
            vmin=lower,
            vmax=upper,
            linewidths=0,
        )
        fitted_axis.set_xlim(5, 33)
        fitted_axis.set_ylim(11, 41)
        fitted_axis.set_xlabel("Mean canopy height (m)")
        if col == 0:
            fitted_axis.set_ylabel("p95 canopy height (m)")
        else:
            fitted_axis.tick_params(labelleft=False)
        fitted_axis.grid(color="#e2e4e5", linewidth=0.4, alpha=0.6)
        fitted_axis.set_axisbelow(True)
        panel_letter(fitted_axis, "def"[col])

        color_axis = fig.add_axes([left + plot_width + bar_gap, 0.125, bar_width, bar_height])
        colorbar = fig.colorbar(fitted_image, cax=color_axis, extend="both", extendrect=True)
        colorbar.ax.tick_params(labelsize=6.6, length=2, pad=2)
        if col == 2:
            colorbar.set_label("Fitted outcome value", fontsize=7.0, labelpad=3)

    max_count = max(int(np.max(item.get_array())) for item in top_binned)
    count_norm = LogNorm(vmin=1, vmax=max_count)
    for item in top_binned:
        item.set_norm(count_norm)
    count_axis = fig.add_axes([starts[-1] + plot_width + bar_gap, 0.595, bar_width, bar_height])
    count_bar = fig.colorbar(top_binned[-1], cax=count_axis)
    count_bar.set_label("Units per hexagon (log scale)", fontsize=7.0, labelpad=3)
    count_bar.ax.minorticks_off()
    count_bar.ax.tick_params(labelsize=6.6, length=2, pad=2)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figure03.pdf", dpi=360, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT / "figure03.png", dpi=360, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
