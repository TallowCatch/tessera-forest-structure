# Composition and Dutch transfer loss

Analysis plan recorded 7 October 2026, before extracting genus profiles or
calculating their associations with transfer loss. This is an exploratory,
post hoc follow-up to existing transfer results, not a registered prospective
experiment. No new model training is involved.

Question: are larger differences in mapped forest composition associated with
higher transferred-to-local RMSE among the 20 fixed Dutch study forests, and
does an association remain within conifer/broadleaf groups after accounting
for geographic distance?

Prediction: composition distance has a positive association with transfer
loss. A small, uncertain, or negative within-group association weakens the
specific claim that genus composition explains the remaining within-group
transfer differences. Neither outcome establishes a causal mechanism.

## Inputs and supports

Use the existing 2,280 ridge single-source rows: 380 directed source-target
pairs and six outcomes. Do not change site selection, models, or targets.
Normalize errors by the destination's existing local-model RMSE. Average the
six ratios equally, then average both transfer directions to form 190
undirected dyads. This uses the same arithmetic outcome averaging as the
existing transfer figure. Report each outcome separately as secondary results.

Primary composition: count native 10 m European Tree Genus Map 2020 pixels
whose centres fall inside each selected Natura 2000 boundary. Normalize the
counts for classes 0-6 to sum to one. Exclude class 7 (no trees) and nodata;
report their counts and map coverage. Classify categories using the published
legend, without merging categories after examining results.

Sensitivity composition: sample the 25 underlying 10 m centres in each locally
reconstructed 50 m unit, restrict them to the corresponding site boundary,
and normalize mapped tree-category counts. These 38,359 reconstructed units
are not the exact 38,297 modelling units or the frozen 38,355 pre-embedding
cohort. Do not describe them as exact. Existing reconstruction discrepancies
are retained and reported. The primary boundary summary does not depend on
this reconstruction.

Bray-Curtis distance for proportions p and q is
`sum(abs(p-q))/sum(p+q) = 0.5 * sum(abs(p-q))`, ranging from zero to one.
Use this fixed distance for both supports; do not search across metrics.

## Statistics

Primary endpoint: partial Spearman correlation between composition distance
and mean transfer penalty for the 90 same-group undirected pairs, controlling
for ranked geographic distance and a conifer-pair indicator. The indicator
allows different baseline penalties in conifer and broadleaf comparisons.

Inference: 9,999 forest-label matrix permutations, restricted within the ten
conifer and ten broadleaf forests. For covariate-adjusted tests, use the
double-semi-partialing MRQAP procedure: regress ranked composition distance on
the nuisance variables, permute the residual matrix's rows and columns
together, then partial out nuisance variables again when relating that
permuted predictor to ranked transfer penalty. Use partial correlation (a
monotone equivalent of its t-statistic for a fixed design size) and two-sided
permutation P values with the plus-one correction. These tests assume
forest-label exchangeability within groups and remain exploratory.

Report 95% percentile intervals from 2,000 stratified forest-node bootstrap
samples for aggregate endpoints. Sample ten forests with replacement in each
group, retain cross-forest dyads, and exclude copies of a forest paired with
itself. Report leave-one-forest-out ranges as an influence diagnostic. Forests
are the dependence units; 190 dyads are not 190 independent forests.

Secondary aggregate endpoints: ordinary Spearman across all 190 pairs,
ordinary Spearman across same-group pairs, partial correlation across all
pairs controlling distance and the three pair types, and separate within-
conifer/within-broadleaf correlations controlling distance. Report all.
Apply Holm adjustment to the six outcome-specific primary-scope permutation
P values within each support. The reconstructed support is a sensitivity
analysis, not a second confirmatory test. No established practical threshold
for this coefficient is assumed; report effect size and uncertainty.

The unadjusted all-pairs correlation uses unrestricted forest-label permutations
to test the overall relationship. Covariate-adjusted and within-group tests
use the restricted permutations specified above.

## Engineering and execution limits

Require all 20 sites, all six outcomes, all 380 directed pairs, positive finite
RMSE ratios, nonempty tree profiles, and complete selected-boundary matching.
Stop rather than silently remove a site or outcome. No network downloads,
paid/cloud jobs, GPUs, or changes to the manuscript. One execution plus at
most two same-design repairs for implementation failures; retain any failure
record. Maximum wall time 600 seconds per execution, one process, raster
boundary counting in blocks no larger than 1,024 squared pixels, and expected
new output storage below 50 MB. Unit-footprint sampling reads one native tile
at a time (at most 100 MB of label data). Estimated peak memory below 512 MB.

Check known Bray-Curtis cases, dyad symmetry/aggregation, stratum-preserving
permutations, and covariate residualization before running. Save input hashes,
configuration, software versions, cohort counts, profiles, dyads, statistics,
influence results, and rendered plots. Interpret null or negative findings
without adding undeclared analyses to obtain a favourable result.

## Sources and limits

- European Tree Genus Map legend and early-access caveats:
  https://zenodo.org/records/13341104
- Bray-Curtis definition:
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.braycurtis.html
- MRQAP double-semi-partialing:
  Dekker, Krackhardt and Snijders (2007), doi:10.1007/s11336-007-9016-1,
  https://www.stats.ox.ac.uk/~snijders/DekkerKrackhardtSnijders.pdf
- Existing transfer construction:
  `research_history/scripts/evaluate_dutch_expanded.py`, aggregation section.

The map estimates genus groups from Sentinel-1/Sentinel-2 and is an early-access
product, not independent field composition. Its 2020 date does not match every
LiDAR campaign. Category proportions omit species-level and within-stand
information. Shared Earth-observation inputs can make composition a proxy for
other remotely sensed site differences. Any association is observational and
cannot isolate composition from management, structure, or survey differences.

## Implementation amendment after attempt 1

The first attempt completed profile extraction but stopped during the
reconstructed-support, broadleaf-only bootstrap when a resample had no
composition variation. The implementation now records the number of undefined
bootstrap draws. If any draw is undefined, that endpoint's bootstrap interval
is reported as undefined rather than discarding draws or inventing a zero
correlation. Permutation effects, endpoint definitions, seeds and replicate
counts are unchanged. This is an engineering/reporting repair; it does not
change which hypothesis is tested.
