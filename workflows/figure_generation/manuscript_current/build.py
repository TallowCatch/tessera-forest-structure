"""Check inputs and build the nine current main-text manuscript figures."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/manuscript_current"

INPUTS = {
    "01": (
        "data/processed/cairngorms_surface_targets.parquet",
        "data/processed/savelsbos_targets.parquet",
        "data/processed/savelsbos_site.gpkg",
        "data/processed/dutch_eligible_units_map.parquet",
        "data/external/ahn4_selection/Nature2000_NL_RDnew.shp",
        "results/tables/dutch_forest_sites.csv",
    ),
    "02": (
        "data/processed/cairngorms_surface_targets.parquet",
        "data/processed/cairngorms_surface_predictions.parquet",
        "data/interim/cairngorms_embedding_patches/patch_quantized.npy",
        "data/interim/cairngorms_embedding_patches/patch_scales.npy",
        "data/interim/cairngorms_embedding_patches/row_id.npy",
        *(f"data/interim/cairngorms_height_adjusted/fold_{fold}.npz" for fold in range(5)),
    ),
    "03": (
        "data/processed/cairngorms_surface_targets.parquet",
        *(f"data/interim/cairngorms_height_adjusted/fold_{fold}.npz" for fold in range(5)),
    ),
    "04": (
        "results/tables/cairngorms_performance.csv",
        "results/tables/cairngorms_point_cloud_performance.csv",
        "results/tables/diagnostics/cairngorms_conventional_raw_macro.csv",
        "results/tables/diagnostics/cairngorms_conventional_adjusted_macro.csv",
    ),
    "05": (
        "data/processed/phase22_cairngorms_surface_targets.parquet",
        "data/processed/phase29_cairngorms_v2_surface_predictions.parquet",
        "results/tables/cairngorms_performance.csv",
    ),
    "06": (
        "data/processed/phase29_cairngorms_v2_surface_predictions.parquet",
        "results/tables/cairngorms_performance.csv",
    ),
    "07": (
        "results/tables/dutch_forest_sites.csv",
        "results/tables/dutch_forest_composition.csv",
        "results/tables/dutch_composition_transfer_pairs.csv",
    ),
    "08": ("results/tables/local_reference_curve.csv",),
    "09": (
        "data/processed/dutch_temporal_transfer_predictions.parquet",
        "data/processed/dutch_temporal_transfer_cohort.parquet",
    ),
}


def missing_inputs(number: str) -> list[str]:
    missing = [path for path in INPUTS[number] if not (ROOT / path).exists()]
    if number == "01":
        natural_earth = ROOT / "data/external/natural_earth_admin0_10m/ne_10m_admin_0_countries.shp"
        natural_earth_fallback = (
            ROOT / "data/external/natural_earth_admin0/ne_110m_admin_0_countries.shp"
        )
        if not natural_earth.exists() and not natural_earth_fallback.exists():
            missing.append("data/external/natural_earth_admin0*/ne_*_admin_0_countries.shp")
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "figures", nargs="*", choices=sorted(INPUTS), help="figure numbers (default: all)"
    )
    parser.add_argument(
        "--check", action="store_true", help="check required local files without rendering"
    )
    args = parser.parse_args()
    selected = args.figures or sorted(INPUTS)
    unavailable = False
    for number in selected:
        missing = missing_inputs(number)
        if missing:
            unavailable = True
            print(f"Figure {number}: missing {len(missing)} input(s)")
            for path in missing:
                print(f"  {path}")
            continue
        print(f"Figure {number}: inputs present", flush=True)
        if not args.check:
            subprocess.run([sys.executable, str(HERE / f"figure{number}.py")], cwd=ROOT, check=True)
            print(f"  wrote {OUTPUT / f'figure{number}.pdf'}", flush=True)
    return 1 if unavailable else 0


if __name__ == "__main__":
    sys.exit(main())
