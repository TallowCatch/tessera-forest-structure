"""Check that the temporal table includes the audited diagnostic metrics."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "workflows/figure_generation/temporal_transfer_table.py"
SPEC = spec_from_file_location("temporal_transfer_table", SCRIPT)
assert SPEC and SPEC.loader
TABLE = module_from_spec(SPEC)
SPEC.loader.exec_module(TABLE)


def test_diagnostic_panel_uses_summary_bias_and_rank() -> None:
    summary = pd.read_csv(TABLE.SUMMARY)
    ratios = pd.read_csv(TABLE.RATIOS)
    tabular = TABLE.build_tabular(summary, ratios)

    assert r"\textbf{(c) Bias and rank agreement}" in tabular
    for outcome in TABLE.OUTCOMES:
        values = [TABLE.LABELS[outcome]]
        for comparison in (
            "same_time_ahn3",
            "temporal_transfer_ahn4",
            "contemporary_ahn4",
        ):
            values.append(f"{TABLE.metric(summary, outcome, comparison, 'median_bias'):.4f}")
            values.append(f"{TABLE.metric(summary, outcome, comparison, 'median_spearman'):.3f}")
        assert " & ".join(values) + r" \\" in tabular
