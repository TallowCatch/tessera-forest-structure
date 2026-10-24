"""Dyadic composition-transfer statistics with forest-level resampling."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata


def composition_distance(proportions: np.ndarray) -> np.ndarray:
    proportions = np.asarray(proportions, dtype=float)
    if proportions.ndim != 2 or not np.isfinite(proportions).all():
        raise ValueError("Composition must be a finite 2-D array")
    if np.any(proportions < 0) or not np.allclose(proportions.sum(axis=1), 1):
        raise ValueError("Composition rows must be nonnegative and sum to one")
    return squareform(pdist(proportions, metric="braycurtis"))


def symmetrize_transfer(directed: np.ndarray) -> np.ndarray:
    directed = np.asarray(directed, dtype=float)
    if directed.ndim != 2 or directed.shape[0] != directed.shape[1]:
        raise ValueError("Directed transfer matrix must be square")
    if not np.isfinite(directed).all():
        raise ValueError("Directed transfer matrix has missing entries")
    return (directed + directed.T) / 2


def dyad_indices(groups: np.ndarray, scope: str) -> tuple[np.ndarray, np.ndarray]:
    i, j = np.triu_indices(len(groups), 1)
    if scope == "all":
        keep = np.ones(len(i), dtype=bool)
    elif scope == "within":
        keep = groups[i] == groups[j]
    elif scope in {"conifer", "broadleaf"}:
        keep = (groups[i] == scope) & (groups[j] == scope)
    else:
        raise ValueError(scope)
    return i[keep], j[keep]


def nuisance_design(
    geo: np.ndarray, groups: np.ndarray, i: np.ndarray, j: np.ndarray, adjusted: bool
) -> np.ndarray:
    columns = [np.ones(len(i))]
    if adjusted:
        columns.append(rankdata(geo[i, j]))
        conifer = ((groups[i] == "conifer") & (groups[j] == "conifer")).astype(float)
        different = (groups[i] != groups[j]).astype(float)
        for values in [conifer, different]:
            if np.ptp(values) > 0:
                columns.append(values)
    return np.column_stack(columns)


def residual_basis(design: np.ndarray) -> np.ndarray:
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    tolerance = max(design.shape) * np.finfo(float).eps * s[0]
    return u[:, s > tolerance]


def residualize(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return values - basis @ (basis.T @ values)


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / denominator) if denominator > 1e-10 else float("nan")


def rank_effect(
    x: np.ndarray,
    y: np.ndarray,
    geo: np.ndarray,
    groups: np.ndarray,
    scope: str,
    adjusted: bool,
) -> float:
    i, j = dyad_indices(groups, scope)
    basis = residual_basis(nuisance_design(geo, groups, i, j, adjusted))
    return correlation(
        residualize(rankdata(x[i, j]), basis),
        residualize(rankdata(y[i, j]), basis),
    )


def permute_forests(
    groups: np.ndarray, rng: np.random.Generator, restrict_groups: bool = True
) -> np.ndarray:
    if not restrict_groups:
        return rng.permutation(len(groups))
    indices = np.arange(len(groups))
    for group in np.unique(groups):
        positions = np.flatnonzero(groups == group)
        indices[positions] = rng.permutation(positions)
    return indices


def qap_test(
    x: np.ndarray,
    y: np.ndarray,
    geo: np.ndarray,
    groups: np.ndarray,
    scope: str,
    adjusted: bool,
    permutations: int,
    seed: int,
    restrict_groups: bool = True,
) -> tuple[float, float]:
    i, j = dyad_indices(groups, scope)
    basis = residual_basis(nuisance_design(geo, groups, i, j, adjusted))
    x_residual = residualize(rankdata(x[i, j]), basis)
    y_residual = residualize(rankdata(y[i, j]), basis)
    observed = correlation(x_residual, y_residual)
    if not np.isfinite(observed):
        return observed, float("nan")
    residual_matrix = np.zeros_like(x, dtype=float)
    residual_matrix[i, j] = x_residual
    residual_matrix[j, i] = x_residual
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, permutations, 512):
        size = min(512, permutations - start)
        permuted = np.stack([permute_forests(groups, rng, restrict_groups) for _ in range(size)])
        values = residual_matrix[permuted[:, i], permuted[:, j]]
        # DSP: remove nuisance effects again after the matrix permutation.
        values -= (values @ basis) @ basis.T
        denominator = np.linalg.norm(values, axis=1) * np.linalg.norm(y_residual)
        null = np.divide(
            values @ y_residual,
            denominator,
            out=np.full(size, np.nan),
            where=denominator > 1e-10,
        )
        if not np.isfinite(null).all():
            raise ValueError("Degenerate permutation design")
        extreme += int(np.sum(np.abs(null) >= abs(observed) - 1e-12))
    return observed, (extreme + 1) / (permutations + 1)


def node_bootstrap(
    x: np.ndarray,
    y: np.ndarray,
    geo: np.ndarray,
    groups: np.ndarray,
    scope: str,
    adjusted: bool,
    replicates: int,
    seed: int,
) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        draw = np.concatenate(
            [rng.choice(p := np.flatnonzero(groups == g), len(p)) for g in np.unique(groups)]
        )
        selected_groups = groups[draw]
        i, j = dyad_indices(selected_groups, scope)
        different_forest = draw[i] != draw[j]
        i, j = i[different_forest], j[different_forest]
        xi, yi = draw[i], draw[j]
        basis = residual_basis(nuisance_design(geo, groups, xi, yi, adjusted))
        value = correlation(
            residualize(rankdata(x[xi, yi]), basis),
            residualize(rankdata(y[xi, yi]), basis),
        )
        values.append(value)
    undefined = int(np.sum(~np.isfinite(values)))
    if undefined:
        return float("nan"), float("nan"), undefined
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high), 0


def holm_adjust(pvalues: np.ndarray) -> np.ndarray:
    order = np.argsort(pvalues)
    adjusted = np.maximum.accumulate(pvalues[order] * np.arange(len(order), 0, -1))
    result = np.empty(len(order), dtype=float)
    result[order] = np.minimum(adjusted, 1)
    return result
