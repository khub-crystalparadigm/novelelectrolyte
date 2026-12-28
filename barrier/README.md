# Barrier data: reciprocal-distance proxy and explicit BVSE results

The archived Stage 3 quantity `estimated_barrier` is `1 / min_distance` in Å⁻¹, not an energy barrier. Its historical cutoff of 0.40 Å⁻¹ retained 572 structures; that count is a proxy-label count, not a count of BVSE-confirmed fast conductors.

## Current files

- `data/reciprocal_distance_proxy_statistics.csv` — distribution of the archived reciprocal-distance proxy over all 8,006 Stage 3 rows.
- `data/reciprocal_distance_proxy_screening_summary.csv` — archived proxy and downstream filter counts, labeled as proxy workflow.
- `figures/reciprocal_distance_proxy_distribution.png` — corrected plot with units of Å⁻¹ and no physical barrier interpretation.
- `../review_revision/data/BVSE_stage3_020A.csv` — actual BVlain results at 0.20 Å: 7,211 computed and 795 failed.
- `../review_revision/data/BVSE_stage3_failure_summary.csv` — retry failure categories.
- `../review_revision/data/bvlain_shortlist_fine.csv` — separate 0.10 Å calculations for the 15 shortlisted structures.

BVlain 0.25.1 returned 1D, 2D and 3D values for 7,211 of the 8,006 exact Stage 3 IDs. The remaining rows were retried. BVlain lacks required parameters for 693 promethium-containing and 40 hydrogen-containing structures; 56 have no standard charge-balanced oxidation-state guess; 6 have other unsupported element or charge lookups. No barriers are assigned to those failed rows.

The archived files with prior `BVSE_*` names and the unverified 25-structure consistency CSV are in `legacy_archive/`. They are preserved for provenance but must not be used as evidence of full-set BVSE labels.
