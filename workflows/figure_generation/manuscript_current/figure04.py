"""Build the Tessera versus conventional-predictor Figure 4."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PUBLIC = ROOT / "results/tables"
HISTORY = PUBLIC / "diagnostics"
OUT = ROOT / "outputs/manuscript_current"

ROWS = [
    ("P95 canopy height", "canopy_p95_height_m", None),
    ("Canopy-height SD", "canopy_surface_sd_m", None),
    ("Canopy-height CV", "canopy_surface_cv", None),
    ("Robust canopy-height CV", "canopy_surface_rcv", None),
    ("Canopy rumple", "canopy_rumple", None),
    ("Canopy openings", "canopy_open_fraction", None),
    ("Height kurtosis", "canopy_height_kurtosis", None),
    ("Return-height entropy", None, "lidar_canopy_shannon_50m"),
    ("Return-height CV", None, "lidar_height_cv_50m"),
    ("Robust return-height CV", None, "lidar_rcv_50m"),
    ("RMS return height", None, "lidar_rms_50m"),
]


def one_value(frame: pd.DataFrame, **filters: str) -> float:
    selected = frame
    for column, value in filters.items():
        selected = selected.loc[selected[column] == value]
    if len(selected) != 1:
        raise ValueError(f"Expected one result for {filters}, got {len(selected)}")
    return float(selected.iloc[0]["r2"])


def collect_values() -> dict[str, list[tuple[float, float] | None]]:
    chm_tessera = pd.read_csv(PUBLIC / "cairngorms_performance.csv")
    pc = pd.read_csv(PUBLIC / "cairngorms_point_cloud_performance.csv")
    chm_conventional_raw = pd.read_csv(HISTORY / "cairngorms_conventional_raw_macro.csv")
    chm_conventional_adjusted = pd.read_csv(HISTORY / "cairngorms_conventional_adjusted_macro.csv")
    assert set(chm_tessera["n"]) == {17316}
    assert set(pc["n"]) == {16831}
    assert set(chm_conventional_raw["n"]) == {17316}
    assert set(chm_conventional_adjusted["n"]) == {17316}

    values: dict[str, list[tuple[float, float] | None]] = {"raw": [], "adjusted": []}
    for _, chm_target, pc_target in ROWS:
        for variant, results in values.items():
            if variant == "adjusted" and chm_target == "canopy_p95_height_m":
                results.append(None)
                continue
            if chm_target is not None:
                tessera = one_value(
                    chm_tessera,
                    variant="raw" if variant == "raw" else "height_adjusted",
                    version="v2",
                    model_family="tessera",
                    target=chm_target,
                )
                source = chm_conventional_raw if variant == "raw" else chm_conventional_adjusted
                conventional = one_value(
                    source,
                    model="conventional_mlp" if variant == "raw" else "conventional",
                    target=chm_target,
                    **({"scheme": "balanced"} if variant == "raw" else {}),
                )
            else:
                target = pc_target + ("_height_adjusted" if variant == "adjusted" else "")
                tessera = one_value(pc, model="tessera_v2", target=target)
                conventional = one_value(pc, model="conventional", target=target)
            results.append((tessera, conventional))

    assert round(values["raw"][2][0], 3) == 0.798
    assert round(values["adjusted"][4][0], 3) == 0.648
    return values


def make_figure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.4,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    values = collect_values()
    fig = plt.figure(figsize=(7.35, 4.85), facecolor="white")
    left = fig.add_axes([0.265, 0.14, 0.325, 0.74])
    right = fig.add_axes([0.645, 0.14, 0.325, 0.74], sharey=left)
    family_colors = ("#4D82AE",) + ("#218F80",) * 6 + ("#B65A8D",) * 4
    conventional_color = "#626B70"
    y_positions = list(reversed(range(len(ROWS))))

    for axis, variant, letter, xlabel in (
        (left, "raw", "a", "Original outcomes"),
        (right, "adjusted", "b", "Height-adjusted outcomes"),
    ):
        axis.set_xlim(-0.08, 0.93)
        axis.set_ylim(-0.6, len(ROWS) - 0.4)
        axis.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
        axis.set_yticks(y_positions)
        axis.grid(axis="x", color="#E6E8E7", linewidth=0.6, zorder=0)
        axis.axvline(0, color="#65706C", linewidth=0.8, zorder=1)
        for divider in (3.5, 9.5):
            axis.axhline(divider, color="#CDD3D1", linewidth=0.7, zorder=1)

        for row, pair in enumerate(values[variant]):
            if pair is None:
                continue
            y = y_positions[row]
            tessera, conventional = pair
            tessera_color = family_colors[row]
            axis.plot(
                [conventional, tessera],
                [y, y],
                color="#AAB3AF",
                linewidth=1.05,
                zorder=2,
            )
            axis.scatter(
                conventional,
                y,
                marker="s",
                s=28,
                facecolor="white",
                edgecolor=conventional_color,
                linewidth=1.35,
                zorder=4,
            )
            axis.scatter(
                tessera,
                y,
                marker="o",
                s=31,
                facecolor=tessera_color,
                edgecolor="white",
                linewidth=0.35,
                zorder=5,
            )
            axis.text(
                tessera + 0.025,
                y,
                f"{tessera:.2f}",
                ha="left",
                va="center",
                fontsize=6.9,
                color="#252B2A",
            )
        axis.set_xlabel(f"{xlabel}\nEqual-fold mean $R^2$", labelpad=6)
        axis.text(-0.09, 1.025, letter, fontsize=10.5, fontweight="bold", transform=axis.transAxes)

    left.set_yticklabels([row[0] for row in ROWS])
    right.tick_params(axis="y", labelleft=False, length=0)
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=family_colors[0],
                markeredgecolor="white",
                markersize=6.8,
                label="Tessera: stature",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=family_colors[1],
                markeredgecolor="white",
                markersize=6.8,
                label="Tessera: surface",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=family_colors[-1],
                markeredgecolor="white",
                markersize=6.8,
                label="Tessera: vertical returns",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="none",
                markerfacecolor="white",
                markeredgecolor=conventional_color,
                markeredgewidth=1.3,
                markersize=6.3,
                label="Sentinel-1/2 + terrain",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.56, 0.995),
        ncol=4,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.35,
        fontsize=7.2,
    )
    OUT.mkdir(exist_ok=True)
    base = OUT / "figure04"
    fig.savefig(base.with_suffix(".png"), dpi=320, facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
