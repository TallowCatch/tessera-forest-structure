"""Render composition profiles and transfer diagnostics from completed tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

CLASS_COLUMNS = [
    "larix",
    "picea",
    "pinus",
    "fagus",
    "quercus",
    "other_needleleaf",
    "other_broadleaf",
]
COLORS = ["#627fb4", "#37745c", "#9cb945", "#85558c", "#c28a38", "#5fa5a8", "#cb6d76"]
PAIR_STYLES = {
    "conifer": ("#2c8473", "o", "Conifer-conifer"),
    "broadleaf": ("#c27732", "^", "Broadleaf-broadleaf"),
    "between": ("#969b9e", "x", "Between groups"),
}


def draw_scatter(ax, data, include_between: bool) -> None:
    for group, (color, marker, label) in PAIR_STYLES.items():
        if group == "between" and not include_between:
            continue
        part = data[data.pair_type == group]
        ax.scatter(
            part.composition_distance,
            part.mean_relative_rmse,
            color=color,
            marker=marker,
            s=20,
            alpha=0.65,
            linewidths=0.7,
            label=label,
        )
    ax.set_xlim(-0.025, 1.025)
    ax.set_yscale("log")
    ax.set_ylim(0.85, 6.3)
    ax.set_yticks([1, 2, 4])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax.axhline(1, color="#62686c", linestyle="--", linewidth=0.7)
    ax.set_xlabel("Composition distance (Bray-Curtis)")
    ax.set_ylabel("Transfer RMSE / local-model RMSE")
    ax.spines[["top", "right"]].set_visible(False)


def plot_results(config, sites, profiles, pairs, summary, output: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    codes, counters = {}, {"conifer": 0, "broadleaf": 0}
    for row in sites.itertuples():
        counters[row.forest_group] += 1
        codes[row.site_code] = ("C" if row.forest_group == "conifer" else "B") + str(
            counters[row.forest_group]
        )
    order = sites.sort_values(["forest_group", "selection_order"], ascending=[False, True])
    for support in profiles.support.unique():
        fig = plt.figure(figsize=(10.5, 6.4), layout="constrained")
        grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.8], hspace=0.12, wspace=0.07)
        axa = fig.add_subplot(grid[:, 0])
        axb = fig.add_subplot(grid[0, 1])
        axc = fig.add_subplot(grid[1, 1])
        composition = (
            profiles[profiles.support == support].set_index("site_code").loc[order.site_code]
        )
        left = np.zeros(len(composition))
        for name, color, label in zip(
            CLASS_COLUMNS, COLORS, config["genus_classes"].values(), strict=True
        ):
            axa.barh(
                np.arange(len(composition)),
                composition[name],
                left=left,
                height=0.79,
                color=color,
                label=label,
            )
            left += composition[name].to_numpy()
        axa.set_yticks(np.arange(len(composition)), [codes[x] for x in order.site_code])
        axa.invert_yaxis()
        axa.set_xlim(0, 1)
        axa.set_xlabel("Proportion of mapped tree pixels")
        axa.set_xticks([0, 0.5, 1])
        axa.spines[["top", "right", "left"]].set_visible(False)
        axa.tick_params(axis="y", length=0)
        axa.axhline(9.5, color="#bfc3c4", linewidth=0.8)
        axa.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-0.1, -0.09))
        data = pairs[pairs.support == support]
        draw_scatter(axb, data, True)
        draw_scatter(axc, data[data.same_group], False)
        axb.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
        rows = summary[(summary.support == support) & (summary.outcome == "all_outcomes")]
        overall = rows[(rows.scope == "all") & ~rows.adjusted].iloc[0]
        within = rows[(rows.scope == "within") & rows.adjusted].iloc[0]
        displayed_effect = 0.0 if abs(within.correlation) < 0.005 else within.correlation
        axb.text(
            0.02,
            0.97,
            f"All 190 forest pairs\nSpearman r = {overall.correlation:.2f}",
            transform=axb.transAxes,
            va="top",
            fontsize=8.5,
        )
        axc.text(
            0.02,
            0.97,
            f"90 pairs within forest groups\nAdjusted r = {displayed_effect:.2f} "
            f"({within.lower_95:.2f}, {within.upper_95:.2f})",
            transform=axc.transAxes,
            va="top",
            fontsize=8.5,
        )
        for ax, letter in [(axa, "a"), (axb, "b"), (axc, "c")]:
            ax.text(-0.09, 1.05, letter, transform=ax.transAxes, weight="bold", fontsize=11)
        name = (
            "composition_transfer"
            if support == "forest_boundary"
            else "composition_transfer_footprints"
        )
        fig.savefig(output / (name + ".pdf"), bbox_inches="tight")
        fig.savefig(output / (name + ".png"), dpi=240, bbox_inches="tight")
        plt.close(fig)
