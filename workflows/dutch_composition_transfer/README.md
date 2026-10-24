# Composition and transfer among Dutch forests

This exploratory follow-up to the 20-forest experiment tests whether mapped
tree-category composition predicts source-target transfer loss. It reuses the
existing ridge results and European Tree Genus Map 2020; it does not refit the
prediction models.

The analysis plan, hypothesis, dependence-aware statistics, and limitations
are in [experiment.md](experiment.md). [parameters.yaml](parameters.yaml)
defines inputs, seeds, and resampling counts.

Run from the repository root using the conda environment or the `analysis`
optional dependencies:

```bash
python -u workflows/dutch_composition_transfer/run.py
```

The workflow requires the local genus-map tiles, original Natura 2000 boundaries,
the saved transfer tables, and the explicitly labelled reconstructed unit map
at `data/processed/dutch_eligible_units_map.parquet`. Rebuild that map with
`python workflows/figure_generation/rebuild_dutch_eligible_units.py` when the
original local copy is unavailable.
It writes profiles, statistics, plots, and provenance to
`output/composition_transfer/`. The reconstructed support is a sensitivity
analysis because the exact original modelling cohort is no longer stored
locally. The boundary-based primary summary does not require that cohort.

The completed run on 7 October 2026 found a positive overall association
between composition distance and transfer loss, but a small and uncertain
association within broad forest groups after geographic adjustment. The
reconstructed-unit sensitivity supported the same within-group conclusion.
See `results/reports/dutch_composition_transfer.md` for the curated result and
secondary analyses.
