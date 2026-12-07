"""Check the current figure workflow's tracked inputs and repository paths."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "workflows/figure_generation/manuscript_current/build.py"


def load_build():
    spec = spec_from_file_location("current_manuscript_figures", BUILD)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_current_figures_have_one_generator_and_in_repo_inputs():
    build = load_build()
    assert sorted(build.INPUTS) == [f"{number:02}" for number in range(1, 10)]
    for number, paths in build.INPUTS.items():
        assert (BUILD.parent / f"figure{number}.py").is_file()
        assert paths
        for path in paths:
            resolved = (ROOT / path).resolve()
            assert resolved.is_relative_to(ROOT.resolve())


def test_table_only_figures_have_tracked_inputs():
    build = load_build()
    for number in ("04", "07", "08"):
        assert build.missing_inputs(number) == []
        for path in build.INPUTS[number]:
            assert path.startswith("results/tables/")
