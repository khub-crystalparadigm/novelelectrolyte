# Evidence for the manuscript and replies

| Evidence | Location |
| --- | --- |
| Recovered production trajectories | [Six original MD case folders](<../../../../additional data/drive_md_source/>) and the [Drive source manifest](<../../../../additional data/drive_md_source/manifest.json>) |
| MD inputs and fits | [15 original shortlisted structures](../../../../datasets/top_15_cif/), [six trajectory-derived MSD files](../../../02_results/drive_md_refits/), [original-window reproduction](../../../02_results/drive_md_refits/manuscript_fit_comparison.csv), [common fit windows](../../../02_results/drive_md_refits/fixed_window_fits.csv) and [two-block check](../../../02_results/drive_md_refits/two_block_diagnostics.csv) |
| Correlation and Arrhenius calculations | [Paired inputs](../../../08_arrhenius_rank_audit/six_paired_inputs.csv), [all 720 assignments](../../../08_arrhenius_rank_audit/all_720_permutations.csv), [coefficients and p values](../../../08_arrhenius_rank_audit/correlation_summary.csv) and [prefactor reconstruction](../../../08_arrhenius_rank_audit/prefactor_inferred_from_rounded_table.csv) |
| Initial screening and final BVSE | [Initial stage data](<../../../../datasets/STAGE-3(8006).csv>), [calculated barriers and status for 8,006 rows](../../../03_supplementary/BVSE_stage3_020A.csv), [795-failure summary](../../../03_supplementary/BVSE_stage3_failure_summary.csv) and [15 fine-grid barriers](../../../02_results/bvlain_shortlist_fine.csv) |
| ML and feature selection | [Historical provenance](../../../10_historical_provenance/README.md), [feature-selection audit](../../../07_feature_selection_audit/README.md), [internal BVSE benchmark](../../../05_internal_bvse_benchmark/README.md), [full reciprocal-distance benchmark](../../../06_full_reciprocal_distance/Summary.md) and [matched target comparison](../../../09_bvse_grouped_sensitivity/Summary.md) |

The six production trajectories contain 6,001 frames sampled every 0.2 ps. Each original MD source folder also includes the available run metadata, logs or MSD files. The refits measure sensitivity within these trajectories. Independent production replicas are a separate calculation.
