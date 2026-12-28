# Archived distance proxy and current BVSE coverage

## What the 8,006-row historical distribution represents

The Stage 3 `estimated_barrier` field equals `1 / min_distance` to numerical precision. Its units are Å⁻¹. The distribution and 572-row cutoff in this folder describe that reciprocal-distance proxy, not migration-energy barriers, measured conductivity, or a verified fast/slow transport classification.

The corrected proxy summary is in `data/reciprocal_distance_proxy_statistics.csv`. The cutoff `estimated_barrier < 0.40 Å⁻¹` is equivalent to `min_distance > 2.5 Å`. The 572 count is retained as a historical screening count only.

## Actual BVlain calculations

A separate BVlain 0.25.1 calculation at 0.20 Å produced 1D, 2D and 3D percolation barriers for 7,211 of the exact 8,006 Stage 3 IDs. The 795 failed rows were retried with the same settings and remained failed. The full per-row output is in `../review_revision/data/BVSE_stage3_020A.csv`; Table S5 in the supplementary document gives the failure breakdown.

Separate 0.10 Å BVlain values are available for the 15 shortlisted structures in `../review_revision/data/bvlain_shortlist_fine.csv`. Those 15 were selected by the historical distance workflow, so the subset does not define a full-dataset barrier distribution.

## Interpretation

The archive’s old mean, threshold count, figures and classifier labels were generated from the reciprocal-distance field. They are not results of a dataset-wide BVSE computation. No full-dataset energy label is assigned to the 795 failed structures, and the manuscript does not present a complete energy-label classifier result.

The previous files and an unverified 25-structure proxy-to-barrier check are preserved in `legacy_archive/` for provenance. The current corrected proxy plot and statistics replace the misleading descriptions.
