#!/usr/bin/env python3
"""Test mapped forest composition against the existing Dutch transfer errors."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import scipy
import shapely
import yaml
from analysis import (
    composition_distance,
    dyad_indices,
    holm_adjust,
    node_bootstrap,
    qap_test,
    rank_effect,
    symmetrize_transfer,
)
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.transform import rowcol
from rasterio.windows import Window, from_bounds
from shapely.geometry import box, mapping

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("parameters.yaml")
CLASS_COLUMNS = [
    "larix",
    "picea",
    "pinus",
    "fagus",
    "quercus",
    "other_needleleaf",
    "other_broadleaf",
]


def log(message: str) -> None:
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def profile_record(counts: np.ndarray, support: str, site: pd.Series, pixels: int) -> dict:
    if counts[:7].sum() == 0:
        raise ValueError(f"No mapped trees for {site.site_code}/{support}")
    if counts[8:255].sum():
        raise ValueError("Unexpected genus-map class")
    proportions = counts[:7] / counts[:7].sum()
    return {
        "site_code": site.site_code,
        "site_name": site.site_name,
        "forest_group": site.forest_group,
        "support": support,
        "total_support_pixels": pixels,
        "mapped_pixels": int(counts[:8].sum()),
        "tree_pixels": int(counts[:7].sum()),
        "non_tree_pixels": int(counts[7]),
        "nodata_pixels": int(counts[255]),
        "mapped_fraction": float(counts[:8].sum() / pixels),
        **dict(zip(CLASS_COLUMNS, proportions, strict=True)),
    }


def count_boundary(geometry, sources: list, block_side: int) -> tuple[np.ndarray, int]:
    counts = np.zeros(256, dtype=np.int64)
    pixels = 0
    for source in sources:
        intersection = geometry.intersection(box(*source.bounds))
        if intersection.is_empty or intersection.area == 0:
            continue
        raw = from_bounds(*intersection.bounds, source.transform)
        c0, r0 = max(0, math.floor(raw.col_off)), max(0, math.floor(raw.row_off))
        c1 = min(source.width, math.ceil(raw.col_off + raw.width))
        r1 = min(source.height, math.ceil(raw.row_off + raw.height))
        shape = mapping(intersection)
        for row in range(r0, r1, block_side):
            for column in range(c0, c1, block_side):
                window = Window(
                    column, row, min(block_side, c1 - column), min(block_side, r1 - row)
                )
                mask = geometry_mask(
                    [shape],
                    (int(window.height), int(window.width)),
                    source.window_transform(window),
                    invert=True,
                )
                if mask.any():
                    labels = source.read(1, window=window)[mask]
                    counts += np.bincount(labels, minlength=256)
                    pixels += len(labels)
    return counts, pixels


def sample_points(points: np.ndarray, sources: list) -> np.ndarray:
    labels = np.full(len(points), 255, dtype=np.uint8)
    assigned = np.zeros(len(points), dtype=bool)
    for source in sources:
        b = source.bounds
        valid = (
            (points[:, 0] >= b.left)
            & (points[:, 0] < b.right)
            & (points[:, 1] > b.bottom)
            & (points[:, 1] <= b.top)
        )
        if not valid.any():
            continue
        if np.any(assigned & valid):
            raise ValueError("Overlapping native genus-map tiles")
        rows, columns = rowcol(source.transform, points[valid, 0], points[valid, 1])
        rows, columns = np.asarray(rows), np.asarray(columns)
        r0, c0 = int(rows.min()), int(columns.min())
        window = Window(c0, r0, int(columns.max()) - c0 + 1, int(rows.max()) - r0 + 1)
        raster = source.read(1, window=window)
        labels[valid] = raster[rows - r0, columns - c0]
        assigned[valid] = True
    return labels


def extract_profiles(config: dict, sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    inputs = config["inputs"]
    boundaries = gpd.read_file(ROOT / inputs["boundaries"])
    name = inputs["boundary_name_field"]
    selected = boundaries[boundaries[name].isin(sites.site_name)].dissolve(by=name)
    if set(selected.index) != set(sites.site_name):
        raise ValueError("Incomplete selected boundary coverage")
    native = selected.to_crs("EPSG:3035")
    rd = selected.to_crs("EPSG:28992")
    units = pd.read_parquet(ROOT / inputs["reconstructed_units"])
    if set(units.site_code) != set(sites.site_code):
        raise ValueError("Incomplete reconstructed-site coverage")
    tile_paths = sorted((ROOT / inputs["genus_tiles"]).glob("*.tif"))
    if not tile_paths:
        raise FileNotFoundError("No local genus tiles")
    transformer = Transformer.from_crs("EPSG:28992", "EPSG:3035", always_xy=True)
    offsets = np.array([(x, y) for y in [-20, -10, 0, 10, 20] for x in [-20, -10, 0, 10, 20]])
    records, checks = [], []
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(p)) for p in tile_paths]
        for source in sources:
            if source.crs.to_epsg() != 3035 or source.res != (10, 10):
                raise ValueError("Unexpected genus-map grid")
        covered_area = shapely.union_all([box(*source.bounds) for source in sources])
        if any(geometry.difference(covered_area).area > 1 for geometry in native.geometry):
            raise ValueError("Selected site boundary extends outside local genus tiles")
        for _, site in sites.iterrows():
            counts, pixels = count_boundary(
                native.loc[site.site_name].geometry,
                sources,
                config["analysis"]["maximum_raster_block_side"],
            )
            records.append(profile_record(counts, "forest_boundary", site, pixels))
            frame = units[units.site_code == site.site_code]
            points_rd = (frame[["rd_x", "rd_y"]].to_numpy()[:, None, :] + offsets).reshape(-1, 2)
            inside = shapely.contains_xy(
                rd.loc[site.site_name].geometry, points_rd[:, 0], points_rd[:, 1]
            )
            points_rd = points_rd[inside]
            points = np.column_stack(transformer.transform(points_rd[:, 0], points_rd[:, 1]))
            labels = sample_points(points, sources)
            counts = np.bincount(labels, minlength=256)
            records.append(profile_record(counts, "reconstructed_units", site, len(labels)))
            checks.append(
                {
                    "site_code": site.site_code,
                    "frozen_pre_embedding_units": int(site.retained_units),
                    "reconstructed_units": len(frame),
                    "count_difference": len(frame) - int(site.retained_units),
                }
            )
            log(f"composition {site.site_name}: boundary and reconstructed support complete")
    return pd.DataFrame(records), pd.DataFrame(checks)


def transfer_matrices(config: dict, sites: pd.DataFrame) -> tuple[dict, np.ndarray]:
    frame = pd.read_csv(ROOT / config["inputs"]["transfer"])
    codes = sites.site_code.tolist()
    outcomes = list(config["outcomes"])
    if len(frame) != len(codes) * (len(codes) - 1) * len(outcomes):
        raise ValueError("Unexpected number of transfer records")
    if set(frame.target) != set(outcomes) or set(frame.source_site) != set(codes):
        raise ValueError("Unexpected outcome/site set")
    if frame.duplicated(["source_site", "target_site", "target"]).any():
        raise ValueError("Duplicate transfer records")
    ratio = frame.relative_rmse.to_numpy()
    if not np.isfinite(ratio).all() or np.any(ratio <= 0):
        raise ValueError("Non-positive or non-finite transfer ratios")
    if not np.allclose(ratio, frame.rmse / frame.local_rmse):
        raise ValueError("Relative RMSE does not match local baseline")
    matrices = {}
    for outcome in outcomes:
        data = frame[frame.target == outcome]
        matrix = data.pivot(index="source_site", columns="target_site", values="relative_rmse")
        matrix = matrix.reindex(index=codes, columns=codes).to_numpy(copy=True)
        np.fill_diagonal(matrix, 0)
        if not np.isfinite(matrix).all():
            raise ValueError("Missing directed transfer pair")
        matrices[outcome] = symmetrize_transfer(matrix)
    matrices["all_outcomes"] = np.mean(list(matrices.values()), axis=0)
    geo = frame.groupby(["source_site", "target_site"]).distance_km.mean().unstack()
    geo = geo.reindex(index=codes, columns=codes).to_numpy(copy=True)
    np.fill_diagonal(geo, 0)
    if not np.isfinite(geo).all() or not np.allclose(geo, geo.T):
        raise ValueError("Incomplete or asymmetric geographic distance")
    return matrices, geo


def analyze(config: dict, sites: pd.DataFrame, profiles: pd.DataFrame) -> tuple:
    settings = config["analysis"]
    matrices, geo = transfer_matrices(config, sites)
    groups = sites.forest_group.to_numpy()
    records, influence, pairs = [], [], []
    aggregate_cases = [
        ("all", False),
        ("within", False),
        ("within", True),
        ("all", True),
        ("conifer", True),
        ("broadleaf", True),
    ]
    for support in profiles.support.unique():
        profile = profiles[profiles.support == support].set_index("site_code").loc[sites.site_code]
        x = composition_distance(profile[CLASS_COLUMNS].to_numpy())
        i, j = dyad_indices(groups, "all")
        for first, second in zip(i, j, strict=True):
            pairs.append(
                {
                    "support": support,
                    "first_site": sites.iloc[first].site_code,
                    "second_site": sites.iloc[second].site_code,
                    "same_group": bool(groups[first] == groups[second]),
                    "pair_type": groups[first] if groups[first] == groups[second] else "between",
                    "composition_distance": x[first, second],
                    "distance_km": geo[first, second],
                    "mean_relative_rmse": matrices["all_outcomes"][first, second],
                    **{k: v[first, second] for k, v in matrices.items() if k != "all_outcomes"},
                }
            )
        cases = [("all_outcomes", scope, adj) for scope, adj in aggregate_cases]
        cases.extend((outcome, "within", True) for outcome in config["outcomes"])
        for outcome, scope, adjusted in cases:
            y = matrices[outcome]
            effect, pvalue = qap_test(
                x,
                y,
                geo,
                groups,
                scope,
                adjusted,
                settings["permutations"],
                settings["seed"],
                restrict_groups=not (scope == "all" and not adjusted),
            )
            low, high = float("nan"), float("nan")
            undefined_bootstrap = 0
            if outcome == "all_outcomes":
                low, high, undefined_bootstrap = node_bootstrap(
                    x,
                    y,
                    geo,
                    groups,
                    scope,
                    adjusted,
                    settings["bootstrap_replicates"],
                    settings["seed"] + 1,
                )
            loo = []
            for forest in range(len(sites)):
                keep = np.arange(len(sites)) != forest
                ix = np.ix_(keep, keep)
                value = rank_effect(x[ix], y[ix], geo[ix], groups[keep], scope, adjusted)
                loo.append(value)
                influence.append(
                    {
                        "support": support,
                        "outcome": outcome,
                        "scope": scope,
                        "adjusted": adjusted,
                        "excluded_site": sites.iloc[forest].site_code,
                        "correlation": value,
                    }
                )
            records.append(
                {
                    "support": support,
                    "outcome": outcome,
                    "scope": scope,
                    "adjusted": adjusted,
                    "dyads": len(dyad_indices(groups, scope)[0]),
                    "correlation": effect,
                    "lower_95": low,
                    "upper_95": high,
                    "qap_p": pvalue,
                    "undefined_bootstrap_draws": undefined_bootstrap,
                    "leave_one_out_min": float(np.nanmin(loo)),
                    "leave_one_out_max": float(np.nanmax(loo)),
                    "undefined_leave_one_out": int(np.sum(~np.isfinite(loo))),
                }
            )
            log(f"statistics {support}/{outcome}/{scope}/adjusted={adjusted}: complete")
    summary = pd.DataFrame(records)
    summary["holm_p"] = np.nan
    for support in profiles.support.unique():
        mask = (summary.support == support) & (summary.outcome != "all_outcomes")
        summary.loc[mask, "holm_p"] = holm_adjust(summary.loc[mask, "qap_p"].to_numpy())
    return summary, pd.DataFrame(pairs), pd.DataFrame(influence)


def main() -> None:
    start = time.monotonic()
    config = yaml.safe_load(CONFIG.read_text())
    sites = pd.read_csv(ROOT / config["inputs"]["sites"]).sort_values("selection_order")
    sites = sites.reset_index(drop=True)
    if len(sites) != config["analysis"]["expected_sites"]:
        raise ValueError("Unexpected site count")
    if sites.forest_group.value_counts().to_dict() != {"conifer": 10, "broadleaf": 10}:
        raise ValueError("Expected ten sites per group")
    output = ROOT / config["outputs"]["directory"]
    output.mkdir(parents=True, exist_ok=True)
    profiles, checks = extract_profiles(config, sites)
    profiles.to_csv(output / "forest_composition.csv", index=False)
    checks.to_csv(output / "support_reconstruction_check.csv", index=False)
    summary, pairs, influence = analyze(config, sites, profiles)
    summary.to_csv(output / "composition_transfer_statistics.csv", index=False)
    pairs.to_csv(output / "composition_transfer_pairs.csv", index=False)
    influence.to_csv(output / "leave_one_forest_out.csv", index=False)
    from plot_results import plot_results

    plot_results(config, sites, profiles, pairs, summary, output)
    input_paths = [
        ROOT / config["inputs"][key] for key in ["sites", "transfer", "reconstructed_units"]
    ]
    shape_path = ROOT / config["inputs"]["boundaries"]
    input_paths.extend(shape_path.parent.glob(shape_path.stem + ".*"))
    input_paths.extend((ROOT / config["inputs"]["genus_tiles"]).glob("*.tif"))
    source_paths = [
        *Path(__file__).parent.glob("*.py"),
        CONFIG,
        Path(__file__).with_name("experiment.md"),
    ]
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - start,
        "status": "exploratory_post_hoc",
        "configuration": config,
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "rasterio": rasterio.__version__,
        },
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sorted(input_paths)},
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sorted(source_paths)},
        "forests": len(sites),
        "directed_pairs": 380,
        "undirected_pairs": 190,
        "within_group_pairs": 90,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary[summary.outcome == "all_outcomes"].to_string(index=False))
    log(f"completed in {time.monotonic() - start:.1f} seconds; outputs in {output}")


if __name__ == "__main__":
    main()
