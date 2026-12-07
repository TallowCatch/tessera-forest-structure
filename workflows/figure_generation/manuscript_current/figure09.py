"""Compare observed and predicted forest structure at two survey times."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/processed"
OUTPUT = ROOT / "outputs/manuscript_current"
SIDE_M = 2500


def choose_window(frame: pd.DataFrame) -> tuple[float, float]:
    x = frame["rd_x"].to_numpy()
    y = frame["rd_y"].to_numpy()
    starts_x = np.arange(np.floor(x.min() / 250) * 250, x.max() - SIDE_M + 251, 250)
    starts_y = np.arange(np.floor(y.min() / 250) * 250, y.max() - SIDE_M + 251, 250)
    candidates = [
        (
            int(np.count_nonzero((x >= x0) & (x < x0 + SIDE_M) & (y >= y0) & (y < y0 + SIDE_M))),
            x0,
            y0,
        )
        for x0 in starts_x
        for y0 in starts_y
    ]
    if not candidates:
        raise ValueError("Example site is smaller than the fixed map window")
    _, x0, y0 = max(candidates, key=lambda value: (value[0], -value[1], -value[2]))
    return float(x0), float(y0)


def draw_units(
    ax: plt.Axes,
    frame: pd.DataFrame,
    column: str,
    norm: Normalize,
    cmap: mpl.colors.Colormap,
    window: tuple[float, float],
) -> None:
    x0, y0 = window
    scoped = frame[
        frame["rd_x"].between(x0, x0 + SIDE_M, inclusive="left")
        & frame["rd_y"].between(y0, y0 + SIDE_M, inclusive="left")
    ]
    centers = scoped[["rd_x", "rd_y"]].to_numpy(dtype=float)
    corners = np.array([[-25, -25], [25, -25], [25, 25], [-25, 25]])
    tiles = centers[:, None, :] + corners[None, :, :]
    ax.add_collection(
        PolyCollection(
            tiles,
            array=scoped[column].to_numpy(dtype=float),
            cmap=cmap,
            norm=norm,
            edgecolor="none",
            linewidth=0,
            rasterized=True,
        )
    )
    ax.set_xlim(x0, x0 + SIDE_M)
    ax.set_ylim(y0, y0 + SIDE_M)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#a6abad")
        spine.set_linewidth(0.55)


def add_scale_bar(ax: plt.Axes, window: tuple[float, float]) -> None:
    x0, y0 = window
    ax.add_patch(
        Rectangle(
            (x0 + 90, y0 + 65),
            690,
            220,
            facecolor="white",
            edgecolor="none",
            alpha=0.88,
            zorder=5,
        )
    )
    ax.plot([x0 + 180, x0 + 680], [y0 + 160, y0 + 160], color="#25292b", lw=1.8, zorder=6)
    ax.text(x0 + 430, y0 + 205, "500 m", ha="center", va="bottom", fontsize=7.5, zorder=6)


def main() -> None:
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42})
    predictions = pd.read_parquet(DATA / "dutch_temporal_transfer_predictions.parquet")
    cohort = pd.read_parquet(DATA / "dutch_temporal_transfer_cohort.parquet")
    one_outcome = predictions[predictions["outcome"] == "height_cv"]
    counts = one_outcome.groupby("site_code").size().sort_values()
    site = str(counts.index[len(counts) // 2])
    assert site == "meinweg"
    example = one_outcome[one_outcome["site_code"] == site].merge(
        cohort[["unit_id", "rd_x", "rd_y", "ahn3_year", "ahn4_year"]],
        on="unit_id",
        validate="one_to_one",
    )
    assert example["ahn3_year"].eq(2018).all()
    assert example["ahn4_year"].eq(2021).all()
    window = choose_window(example)

    fig = plt.figure(figsize=(8.0, 6.4), facecolor="white")
    x_positions = [0.075, 0.385, 0.695]
    y_positions = [0.565, 0.17]
    width = 0.265
    height = 0.335
    panels = [
        ("observed_ahn3", "a", "AHN3 LiDAR, 2018"),
        ("observed_ahn4", "b", "AHN4 LiDAR, 2021"),
        ("observed_change", "c", "Observed change"),
        ("predicted_ahn3", "d", "AHN3 prediction"),
        ("predicted_ahn4_temporal", "e", "AHN4 prediction"),
        ("predicted_change", "f", "Predicted change"),
    ]
    level_norm = Normalize(vmin=0.20, vmax=0.80)
    change_norm = TwoSlopeNorm(vmin=-0.30, vcenter=0, vmax=0.30)
    level_cmap = plt.get_cmap("viridis")
    change_cmap = plt.get_cmap("RdBu_r")
    for index, (column, letter, label) in enumerate(panels):
        row, col = divmod(index, 3)
        ax = fig.add_axes([x_positions[col], y_positions[row], width, height])
        is_change = col == 2
        draw_units(
            ax,
            example,
            column,
            change_norm if is_change else level_norm,
            change_cmap if is_change else level_cmap,
            window,
        )
        ax.text(0, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")
        ax.set_title(label, fontsize=8.5, pad=9)
        if index == 3:
            add_scale_bar(ax, window)

    level_axis = fig.add_axes([0.19, 0.115, 0.345, 0.018])
    level_bar = mpl.colorbar.ColorbarBase(
        level_axis,
        cmap=level_cmap,
        norm=level_norm,
        orientation="horizontal",
        extend="max",
        ticks=[0.2, 0.4, 0.6, 0.8],
    )
    level_bar.set_label("Height CV", fontsize=8)
    level_bar.ax.tick_params(labelsize=7, length=2)
    change_axis = fig.add_axes([0.74, 0.115, 0.175, 0.018])
    change_bar = mpl.colorbar.ColorbarBase(
        change_axis,
        cmap=change_cmap,
        norm=change_norm,
        orientation="horizontal",
        extend="both",
        ticks=[-0.3, 0, 0.3],
    )
    change_bar.set_label("Change in height CV", fontsize=8)
    change_bar.ax.tick_params(labelsize=7, length=2)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "pdf"]:
        fig.savefig(
            OUTPUT / f"figure09.{suffix}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
