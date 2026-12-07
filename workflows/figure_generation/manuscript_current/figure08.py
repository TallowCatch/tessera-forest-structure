"""Build the current manuscript local-reference figure."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / "results/tables"
OUTPUT = ROOT / "outputs/manuscript_current"

CHARCOAL = "#42484f"
GREEN = "#238f7a"
ORANGE = "#d97732"
GRID = "#e5e7e8"


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "pdf"]:
        fig.savefig(OUTPUT / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def reference_figure() -> None:
    curve = pd.read_csv(TABLES / "local_reference_curve.csv")
    curve = curve[curve["cohort"] == "matched_200_eligible_folds"]
    budgets = [0, 2, 5, 10, 25, 50, 100, 200]
    positions = {budget: position for position, budget in enumerate(budgets)}
    fig, ax = plt.subplots(figsize=(7.2, 3.65))
    methods = [
        ("source_offset", "Transfer + local mean-error adjustment", GREEN),
        ("target_only_ridge", "Model fitted only with local units", ORANGE),
    ]
    for method, label, color in methods:
        subset = curve[curve["method"] == method]
        summary = subset.groupby("budget", as_index=False)["r2_median"].median()
        ax.plot(
            [positions[int(budget)] for budget in summary["budget"]],
            summary["r2_median"],
            marker="o",
            markersize=5,
            linewidth=1.8,
            color=color,
            label=label,
        )
    baseline = curve[curve["method"] == "source_ridge"]["r2_median"].median()
    ax.axhline(baseline, color=CHARCOAL, linewidth=1.5, label="Unchanged transferred model")
    ax.axhline(0, color="#777e81", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(budgets)), [str(budget) for budget in budgets])
    ax.set_xlim(-0.25, 7.25)
    ax.set_ylim(-1.35, 0.48)
    ax.set_xlabel("Local LiDAR reference units")
    ax.set_ylabel("Median held-out $R^2$ across six outcomes")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.17, top=0.96)
    save(fig, "figure08")


if __name__ == "__main__":
    style()
    reference_figure()
