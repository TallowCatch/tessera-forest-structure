# Composition and Dutch transfer: exploratory results

The initial analysis was completed on 7 October 2026 and reproduced on
24 October 2026 using the fixed 20-forest transfer results. No prediction
models were refitted or new data downloaded. The analysis is post hoc and
observational.

## Main finding

Greater compositional distance was associated with greater transfer loss across
all forest pairs. However, mapped genus-group composition did not robustly
explain the remaining transfer differences within the conifer and broadleaf
groups. The reconstructed-unit sensitivity gave the same within-group result.
This is a narrower conclusion than saying that composition has no role.

| Comparison | Dyads | Correlation | 95% forest-bootstrap interval | Permutation P |
|---|---:|---:|---:|---:|
| All pairs, forest-boundary composition | 190 | 0.638 | 0.459 to 0.802 | 0.0001 |
| Same-group pairs, unadjusted | 90 | 0.189 | -0.119 to 0.477 | 0.1809 |
| Same-group pairs, adjusted for distance and group-specific baseline (primary) | 90 | 0.088 | -0.290 to 0.406 | 0.5143 |
| Same-group pairs, reconstructed-footprint sensitivity, adjusted | 90 | -0.001 | -0.344 to 0.339 | 0.9943 |

The ordinary correlations are Spearman correlations. Adjusted values are
partial Spearman correlations. The bootstrap resamples forests within the two
broad groups, and permutation tests permute rows and columns of forest-level
matrices together. The 190 dyads are not treated as 190 independent sites.
There are 20 forests; the same-group subset contains 45 conifer and 45 broadleaf
pairs. The conditional tests use the double-semi-partialing procedure recorded
in the protocol, with 9,999 permutations and 2,000 bootstrap replicates.

## Secondary aggregate results

| Support | Scope and adjustment | Correlation | Bootstrap interval | Permutation P |
|---|---|---:|---:|---:|
| Forest boundary | All pairs, controlling distance and pair type | 0.305 | -0.007 to 0.582 | 0.0224 |
| Reconstructed units | All pairs, controlling distance and pair type | 0.163 | -0.142 to 0.467 | 0.2448 |
| Forest boundary | Conifer pairs, controlling distance | 0.106 | -0.547 to 0.565 | 0.6347 |
| Forest boundary | Broadleaf pairs, controlling distance | 0.059 | -0.468 to 0.568 | 0.7086 |
| Reconstructed units | Conifer pairs, controlling distance | -0.174 | -0.574 to 0.445 | 0.4219 |
| Reconstructed units | Broadleaf pairs, controlling distance | 0.121 | Undefined: 1 of 2,000 draws lacked composition variation | 0.4426 |

The positive all-pairs adjusted association in the boundary summary is an
exploratory secondary result. It did not persist clearly under the footprint
summary, and its bootstrap interval included zero. It should not be promoted
as robust evidence that composition resolves the within-group transfer problem.
Bootstrap intervals and permutation tests answer different resampling
questions; their numerical agreement is not assumed.

For the primary endpoint, excluding each forest in turn gave correlations from
-0.018 to 0.143. For the reconstructed-unit sensitivity the range was -0.118
to 0.073. Thus the small adjusted within-group effect is not hiding a large
association that appears when one forest is omitted.

## Outcome-specific within-group results

Each outcome is adjusted for geographic distance and the conifer/broadleaf
within-pair baseline. Holm-adjusted P values account for the six outcomes
within each support. All six adjusted P values were 1.0 under both supports.

| Outcome | Boundary partial correlation | Boundary raw P | Footprint partial correlation | Footprint raw P |
|---|---:|---:|---:|---:|
| P95 height | 0.171 | 0.1921 | 0.005 | 0.9664 |
| Height SD | 0.136 | 0.2767 | 0.073 | 0.5459 |
| Height CV | 0.024 | 0.8478 | 0.014 | 0.9069 |
| Return entropy | 0.075 | 0.5426 | -0.096 | 0.4210 |
| Pulse penetration | -0.142 | 0.3019 | -0.082 | 0.5365 |
| Sigma-z | 0.128 | 0.3266 | 0.024 | 0.8427 |

## Composition definition and cohort coverage

Composition is the proportion of mapped tree pixels assigned to Larix, Picea,
Pinus, Fagus, Quercus, other needleleaf and other broadleaf. Non-tree pixels are
excluded from the composition denominator. Bray-Curtis distance between two
proportion vectors equals half their summed absolute differences: zero means
identical mapped proportions and one means no category overlap.

The primary summary uses native 10 m map pixels inside the selected Natura 2000
boundaries. It covers 11,310,631 mapped tree pixels across the 20 sites, with
complete map coverage of the counted boundary pixels. The sensitivity uses
953,491 mapped tree centres inside the reconstructed 50 m footprints and site
boundaries. Profiles and full coverage counts are in
`results/tables/dutch_forest_composition.csv`.

The footprint input contains 38,359 reconstructed units. Frozen pre-embedding
counts total 38,355 and the original modelling cohort contained 38,297 units.
Several reconstructed site counts differ from the frozen counts by one or two
units. Matching aggregate counts does not establish exact membership, and the
original embedding-validity filter is not reconstructed here. This sensitivity
must not be labelled as an exact analysis of the modelling footprints.

The early-access map uses broad categories and estimated genus labels, not
field inventories. It was also derived from Sentinel-1 and Sentinel-2, so
composition may proxy other Earth-observation differences. A null within-group
result cannot rule out effects of species composition, age, management,
structure, or survey conditions that this map does not resolve.

## Figures and interpretation

`results/figures/main/fig07_composition_transfer.pdf` uses the primary boundary summary:
(a) the 20 forest composition profiles; (b) all forest pairs; and (c) the
same-group subset. The points in (c) show the original pairwise values; its
annotation reports the covariate-adjusted association, not a fitted line through
those points. Each pair's vertical value averages the transferred/local RMSE
ratios over the six outcomes and both transfer directions. The dashed line
marks equality with local training. Forest codes match the site table.

The footprint version is in
`results/figures/diagnostics/composition_transfer_footprints.pdf`.

The results support this interpretation:

> Compositional distance was positively associated with transfer loss across
> the 20 Dutch forests, but the association was weak within the broad forest
> groups after accounting for geographic distance. A sensitivity analysis
> using reconstructed analysis footprints gave the same result. These findings
> are consistent with the broad conifer-broadleaf contrast, but do not establish
> that mapped genus composition explains the remaining variation in transfer
> performance among forests within those groups.

## Reproduction and provenance

Run `python -u workflows/dutch_composition_transfer/run.py` from the repository
root with the listed local inputs. Settings and the recorded pre-analysis
contrast are in `workflows/dutch_composition_transfer/`.

Curated outputs are in `results/tables/` with `dutch_composition_` or
`dutch_forest_composition` prefixes. The run manifest in `provenance/` records
inputs, code, configuration, software versions, and hashes. The attempts record
preserves the initial bootstrap failure and its reporting repair. The follow-up
should remain limited to the declared comparisons rather than selecting another
distance measure in search of a stronger relationship.

Sources: [tree-genus map](https://zenodo.org/records/13341104),
[Bray-Curtis definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.braycurtis.html),
[MRQAP method](https://www.stats.ox.ac.uk/~snijders/DekkerKrackhardtSnijders.pdf).
