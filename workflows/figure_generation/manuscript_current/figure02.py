"""Build the Cairngorms training and validation workflow figure."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "workflows/figure_generation"))

import workflow_figure_components as components  # noqa: E402

OUT = REPO / "outputs/manuscript_current"
FOLD_COLOURS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2"]
INK = "#30383d"
ARROW = "#465157"


def arrow(fig: plt.Figure, points: list[tuple[float, float]], *, dashed: bool = False) -> None:
    path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
    fig.add_artist(
        FancyArrowPatch(
            path=path,
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.1,
            linestyle="--" if dashed else "-",
            color=ARROW,
            zorder=2,
        )
    )


def heading(
    fig: plt.Figure, letter: str, title: str, left: float, width: float, top: float
) -> None:
    fig.text(left - 0.035, top, letter, ha="left", va="bottom", fontsize=10.5, fontweight="bold")
    fig.text(left + width / 2, top, title, ha="center", va="bottom", fontsize=9.0, color=INK)


def map_axis(
    fig: plt.Figure,
    bounds: list[float],
    frame: pd.DataFrame,
    colors: np.ndarray | pd.Series,
    *,
    cmap: str | mpl.colors.Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    marker_size: float = 4.0,
    window: bool = False,
) -> plt.Axes:
    axis = fig.add_axes(bounds)
    axis.scatter(
        frame["bng_x"],
        frame["bng_y"],
        c=colors,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        marker="s",
        s=marker_size,
        linewidths=0,
        rasterized=True,
    )
    if window:
        axis.set_xlim(296000, 298000)
        axis.set_ylim(818000, 820000)
    else:
        axis.set_xlim(269000, 307500)
        axis.set_ylim(787500, 825000)
    axis.set_aspect("equal")
    axis.axis("off")
    return axis


def embedding_views(examples: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    patches = np.load(components.PATCH_VALUES, mmap_mode="r")
    scales = np.load(components.PATCH_SCALES, mmap_mode="r")
    row_ids = np.load(components.PATCH_IDS, mmap_mode="r")
    index_by_id = pd.Series(np.arange(len(row_ids)), index=row_ids.astype(np.int64))
    indices = index_by_id.reindex(examples["row_id"].astype(np.int64)).to_numpy()
    if not np.isfinite(indices).all():
        raise RuntimeError("The selected workflow window is missing Tessera patches")
    indices = indices.astype(np.int64)

    centres = patches[indices, :, 2, 2].astype(np.float32)
    centres *= scales[indices, 2, 2][:, None].astype(np.float32)
    mean = centres.mean(axis=0, keepdims=True)
    centred = centres - mean
    _, _, vectors = np.linalg.svd(centred, full_matrices=False)
    projected = centred @ vectors[:3].T
    low = np.percentile(projected, 2, axis=0)
    high = np.percentile(projected, 98, axis=0)
    denominator = np.maximum(high - low, 1e-6)
    centre_rgb = np.clip((projected - low) / denominator, 0, 1)

    valid_counts = np.count_nonzero(
        np.isfinite(scales[indices]) & (scales[indices] > 0), axis=(1, 2)
    )
    candidates = np.flatnonzero(valid_counts == valid_counts.max())
    distances = (examples.iloc[candidates]["bng_x"].to_numpy() - 297000) ** 2
    distances += (examples.iloc[candidates]["bng_y"].to_numpy() - 819000) ** 2
    chosen = indices[candidates[np.argmin(distances)]]
    patch = patches[chosen].astype(np.float32).transpose(1, 2, 0)
    patch *= scales[chosen, :, :, None].astype(np.float32)
    patch_rgb = np.clip(((patch - mean) @ vectors[:3].T - low) / denominator, 0, 1)
    patch_rgb[~np.isfinite(scales[chosen]) | (scales[chosen] <= 0)] = 1
    return centre_rgb, patch_rgb


def make_figure() -> None:
    components.configure_style()
    mpl.rcParams.update({"font.size": 9.0, "pdf.fonttype": 42})
    targets = pd.read_parquet(components.TARGETS).reset_index(drop=True)
    examples = components.metric_frame()
    example_rgb, patch_rgb = embedding_views(examples)

    predictions = pd.read_parquet(REPO / "data/processed/cairngorms_surface_predictions.parquet")
    predictions = predictions[
        (predictions["variant"] == "raw")
        & (predictions["version"] == "v2")
        & (predictions["model_family"] == "tessera")
        & (predictions["target"] == "canopy_rumple")
    ][["row_id", "observed", "predicted"]]
    mapped = targets[["row_id", "bng_x", "bng_y"]].merge(
        predictions, on="row_id", how="inner", validate="one_to_one"
    )
    mapped["observed_percentile"] = mapped["observed"].rank(pct=True)
    mapped["predicted_percentile"] = mapped["predicted"].rank(pct=True)
    window = examples[["row_id"]].merge(mapped, on="row_id", how="inner", validate="one_to_one")

    fold_owner = np.full(len(targets), -1, dtype=np.int8)
    for fold in range(5):
        with np.load(components.HEIGHT_FOLDS / f"fold_{fold}.npz") as source:
            fold_owner[source["test_indices"].astype(np.int64)] = fold
    if np.any(fold_owner < 0):
        raise RuntimeError("A Cairngorms unit is missing a held-out fold")

    fig = plt.figure(figsize=(8.2, 5.2), facecolor="white")
    fig.text(
        0.040, 0.780, "TRAIN", fontsize=9.3, color="#657176", rotation=90, ha="center", va="center"
    )
    fig.text(
        0.040,
        0.155,
        "VALIDATE",
        fontsize=9.3,
        color="#657176",
        rotation=90,
        ha="center",
        va="center",
    )

    heading(fig, "a", "LiDAR target", 0.120, 0.180, 0.925)
    heading(fig, "c", "Feature summary and model", 0.405, 0.195, 0.925)
    heading(fig, "b", "Tessera embeddings", 0.745, 0.180, 0.925)
    heading(fig, "e", "Predicted rumple", 0.405, 0.190, 0.578)
    map_axis(
        fig,
        [0.120, 0.690, 0.180, 0.210],
        window,
        window["observed_percentile"],
        cmap="viridis",
        vmin=0,
        vmax=1,
        marker_size=12,
        window=True,
    )
    map_axis(
        fig,
        [0.745, 0.690, 0.180, 0.210],
        examples,
        example_rgb,
        marker_size=12,
        window=True,
    )
    summary_axis = fig.add_axes([0.425, 0.760, 0.155, 0.090])
    summary_axis.set_xlim(0, 1)
    summary_axis.set_ylim(0, 1)
    summary_axis.axis("off")
    summary_colours = ["#e1b8c9", "#cc91aa", "#b66b90", "#994e78", "#7c385f"]
    for index, colour in enumerate(summary_colours):
        summary_axis.add_patch(
            Rectangle(
                (0.03 + 0.06 * index, 0.40 - 0.08 * index),
                0.68,
                0.47,
                facecolor=colour,
                edgecolor="white",
                linewidth=0.65,
            )
        )

    patch_axis = fig.add_axes([0.652, 0.755, 0.065, 0.080])
    patch_axis.imshow(patch_rgb, interpolation="nearest")
    patch_axis.add_patch(
        Rectangle((-0.5, -0.5), 5, 5, fill=False, edgecolor="#647376", linewidth=0.8)
    )
    patch_axis.axis("off")
    fig.text(0.6845, 0.746, r"$5\times5$", ha="center", va="top", fontsize=7.6, color=INK)
    model_axis = fig.add_axes([0.425, 0.645, 0.150, 0.075])
    model_axis.set_xlim(0, 1)
    model_axis.set_ylim(0, 1)
    model_axis.axis("off")
    model_axis.add_patch(
        FancyBboxPatch(
            (0.02, 0.05),
            0.96,
            0.90,
            boxstyle="round,pad=0.01,rounding_size=0.10",
            facecolor="white",
            edgecolor="#647376",
            linewidth=0.9,
        )
    )
    model_axis.text(
        0.5, 0.5, "Prediction\nmodel", ha="center", va="center", fontsize=8.5, color=INK
    )
    arrow(fig, [(0.300, 0.795), (0.355, 0.795), (0.355, 0.6825), (0.420, 0.6825)])
    arrow(fig, [(0.745, 0.795), (0.722, 0.795)])
    arrow(fig, [(0.652, 0.795), (0.585, 0.795)])
    arrow(fig, [(0.500, 0.753), (0.500, 0.725)])
    arrow(fig, [(0.500, 0.633), (0.500, 0.610)])

    map_axis(
        fig,
        [0.405, 0.360, 0.190, 0.220],
        mapped,
        mapped["predicted_percentile"],
        cmap="viridis",
        vmin=0,
        vmax=1,
        marker_size=2.7,
    )
    color_axis = fig.add_axes([0.615, 0.390, 0.010, 0.160])
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap="viridis"),
        cax=color_axis,
    )
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["low", "median", "high"])
    cb.ax.tick_params(labelsize=8.2, length=2, pad=2)
    cb.set_label("Rumple percentile", fontsize=8.4, labelpad=2)

    heading(fig, "d", "Observed rumple", 0.120, 0.180, 0.280)
    heading(fig, "f", "Spatial folds", 0.405, 0.190, 0.258)
    map_axis(
        fig,
        [0.120, 0.040, 0.180, 0.220],
        mapped,
        mapped["observed_percentile"],
        cmap="viridis",
        vmin=0,
        vmax=1,
        marker_size=2.7,
    )
    map_axis(
        fig,
        [0.405, 0.040, 0.190, 0.220],
        targets,
        fold_owner,
        cmap=mpl.colors.ListedColormap(FOLD_COLOURS),
        vmin=-0.5,
        vmax=4.5,
        marker_size=2.7,
    )
    legend = [
        Line2D([], [], marker="s", linestyle="none", markersize=5, color=color, label=str(i + 1))
        for i, color in enumerate(FOLD_COLOURS)
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.505, 0.003),
        ncol=5,
        frameon=False,
        handletextpad=0.12,
        columnspacing=0.45,
        fontsize=8.1,
    )
    arrow(fig, [(0.300, 0.150), (0.405, 0.150)])
    arrow(fig, [(0.500, 0.360), (0.500, 0.290)])
    score_axis = fig.add_axes([0.7775, 0.1125, 0.115, 0.075])
    score_axis.axis("off")
    score_axis.add_patch(
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#818b8e", linewidth=0.8)
    )
    score_axis.text(0.5, 0.68, "Held-out", ha="center", va="center", fontsize=7.4)
    score_axis.text(0.5, 0.28, "$R^2$ and RMSE", ha="center", va="center", fontsize=7.5)
    arrow(fig, [(0.595, 0.150), (0.7725, 0.150)])

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figure02.pdf", dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT / "figure02.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
