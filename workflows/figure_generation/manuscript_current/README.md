# Current main-text figures

This is the source for Figures 1–9 in the December 2026 manuscript revision.
The scripts generate PDF and PNG files in `outputs/manuscript_current/`.
That output directory is ignored by Git to avoid duplicate binary copies of
figures already stored with the manuscript. The older `make_figures.py` workflow
and tracked `results/figures/main/` files preserve earlier figure versions;
they are **not** the current nine-figure set.

From the repository root, in the full analysis environment:

```bash
python workflows/figure_generation/manuscript_current/build.py --check
python workflows/figure_generation/manuscript_current/build.py
python workflows/figure_generation/manuscript_current/build.py 04 07 08
```

`--check` lists missing inputs for each requested figure. Figures 4, 7 and 8
use only tracked aggregate CSV files. Other figures need unit-level local
products in `data/processed/` or `data/interim/`; the check prints their exact
paths. Their upstream analysis code is indexed in
`research_history/EXPERIMENT_INDEX.md`. Figure 1 also needs the public Dutch
selection and Natural Earth boundaries. It fetches EOX Sentinel-2 cloudless
tiles and the Cairngorms OpenStreetMap boundary on first use, then caches them
under ignored `data/external/`. The close-up tiles are the same EOX imagery
source used in the manuscript figure. No generated or AI imagery is used.

The two conventional-predictor CSVs in `results/tables/diagnostics/` are
aggregate, five-fold Cairngorms results copied from the archived original
experiment outputs (formerly
`phase22_cairngorms_spatial_unet_macro.csv` and
`phase23_cairngorms_height_adjusted_macro.csv`). They contain no LiDAR units
or embeddings. Figure 4 needs these alongside the already tracked Tessera
performance tables; it no longer depends on a sibling private-materials
directory.

The scripts reproduce the current figure designs from their inputs, but this
public repository does not contain the collaborator-supplied Cairngorms LiDAR,
experimental Tessera v2 embeddings, or the resulting large local unit-level
products. A fresh full-data rerun still requires access to those inputs, as
described in `docs/data_sources.md`.
