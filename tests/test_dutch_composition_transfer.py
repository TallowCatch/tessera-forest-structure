"""Scientific invariants for the composition-transfer follow-up."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "workflows/dutch_composition_transfer/analysis.py"
SPEC = spec_from_file_location("dutch_composition_analysis", PATH)
assert SPEC and SPEC.loader
ANALYSIS = module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def test_bray_curtis_known_proportions_and_symmetry() -> None:
    distance = ANALYSIS.composition_distance(np.array([[1, 0], [0, 1], [0.5, 0.5]]))
    assert np.allclose(distance, [[0, 1, 0.5], [1, 0, 0.5], [0.5, 0.5, 0]])
    with pytest.raises(ValueError):
        ANALYSIS.composition_distance(np.array([[0, 0], [1, 0]]))


def test_transfer_directions_are_combined_once_per_dyad() -> None:
    directed = np.array([[0, 2, 4], [6, 0, 8], [10, 12, 0]])
    assert np.allclose(ANALYSIS.symmetrize_transfer(directed), [[0, 4, 7], [4, 0, 10], [7, 10, 0]])
    groups = np.array(["conifer"] * 10 + ["broadleaf"] * 10)
    assert len(ANALYSIS.dyad_indices(groups, "all")[0]) == 190
    assert len(ANALYSIS.dyad_indices(groups, "within")[0]) == 90


def test_forest_permutations_preserve_broad_groups() -> None:
    groups = np.array(["conifer"] * 4 + ["broadleaf"] * 4)
    rng = np.random.default_rng(42)
    for _ in range(10):
        indices = ANALYSIS.permute_forests(groups, rng)
        assert np.array_equal(groups[indices], groups)
        assert sorted(indices) == list(range(8))


def test_qap_retains_sign_and_uses_the_same_null_for_reverse_signal() -> None:
    rng = np.random.default_rng(4)
    groups = np.array(["conifer"] * 4 + ["broadleaf"] * 4)
    x = ANALYSIS.composition_distance(rng.dirichlet([1, 1, 1], 8))
    geo = np.abs(np.arange(8)[:, None] - np.arange(8)[None, :]).astype(float)
    positive = ANALYSIS.qap_test(x, x, geo, groups, "within", True, 99, 9)
    negative = ANALYSIS.qap_test(x, -x, geo, groups, "within", True, 99, 9)
    assert np.isclose(positive[0], 1)
    assert np.isclose(negative[0], -1)
    assert positive[1] == negative[1]
    assert 0 < positive[1] <= 1


def test_holm_multiple_comparison_adjustment() -> None:
    assert np.allclose(ANALYSIS.holm_adjust(np.array([0.01, 0.03, 0.2])), [0.03, 0.06, 0.2])


def test_bootstrap_reports_undefined_composition_instead_of_discarding_draws() -> None:
    groups = np.array(["conifer"] * 5 + ["broadleaf"] * 5)
    x = np.zeros((10, 10))
    geo = np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]).astype(float)
    low, high, undefined = ANALYSIS.node_bootstrap(x, geo, geo, groups, "within", True, 10, 4)
    assert np.isnan(low) and np.isnan(high)
    assert undefined == 10


def test_transfer_matrices_accept_read_only_pandas_arrays(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(PATH.parent))
    runner_path = PATH.with_name("run.py")
    runner_spec = spec_from_file_location("dutch_composition_runner", runner_path)
    assert runner_spec and runner_spec.loader
    runner = module_from_spec(runner_spec)
    runner_spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "ROOT", tmp_path)

    pd.DataFrame(
        [
            ("A", "B", "height_cv", 2.0, 1.0, 2.0, 12.0),
            ("B", "A", "height_cv", 3.0, 1.0, 3.0, 12.0),
        ],
        columns=[
            "source_site",
            "target_site",
            "target",
            "rmse",
            "local_rmse",
            "relative_rmse",
            "distance_km",
        ],
    ).to_csv(tmp_path / "transfer.csv", index=False)
    config = {"inputs": {"transfer": "transfer.csv"}, "outcomes": {"height_cv": "Height CV"}}
    sites = pd.DataFrame({"site_code": ["A", "B"]})

    matrices, distance = runner.transfer_matrices(config, sites)
    assert np.allclose(matrices["height_cv"], [[0, 2.5], [2.5, 0]])
    assert np.allclose(distance, [[0, 12], [12, 0]])
