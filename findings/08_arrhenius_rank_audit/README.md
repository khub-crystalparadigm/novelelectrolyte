# Arrhenius prefactor, label provenance, and rank comparison

## Where the labels came from

The archived cutoff was `1 / min_distance < 0.40 Å⁻¹`, equivalent to `min_distance > 2.50 Å`. The archive labels match this rule for all 8,006 IDs. A cell written as `1 / d` uses the numeral one in the numerator and a distance in the denominator. For the 15 shortlisted bromides, the stored distance matches the shortest periodic Li–Br separation in the corresponding CIF. That check does not identify the exact neighbor rule used for every chemistry in the original dataset. No area enters the division.

For LiCaTbBr₆, the checked distance is 2.8065 Å, giving 0.3563 Å⁻¹ and original label 1. The separate fine-grid 3D percolation barrier is 0.5273 eV. The 0.20 Å BVlain run supplies the dataset-wide training labels. The fine grid supplies the shortlist comparison. The historical classifier inputs were structural and compositional descriptors. The reciprocal-distance rule supplied the **output labels**.

The Stage 3 BVSE training rule is a computed 3D barrier below 0.40 eV. The original distance labels were 572 positive and 7,434 negative. The BVSE run supplies 368 positive and 6,843 negative labels, with 795 failed calculations left blank. The reconstructed labels match the earlier internal BVSE benchmark and use its saved material split. The five models have already been run on these labels.

## What the prefactor does

Equation (1) takes the form σ(T) = (A/T) exp[−E/(kᵦT)]. A common A ≈ 10⁴ S K cm⁻¹ reproduces the archived temperature columns within rounding. A common positive rescaling of A multiplies every estimated conductivity by the same factor at fixed temperature. This leaves rank order, Spearman ρ, and Pearson r unchanged. There is no evidence that an error in that prefactor caused either a ranking disagreement or the discrepancy in the original labels.

The numerical comparison with MD uses explicit fine-grid barriers for the six shortlisted structures whose MSD fits met the criterion. The other nine shortlist structures have BVSE results and fall outside the accepted MD comparison. For each coefficient, all 720 assignments of the six MD outcomes are tested. Raw Pearson coefficients and Spearman coefficients appear in Table S8 of the updated local supplement. Log-conductivity Pearson sensitivity is recorded in the CSV.

## Files

- [All 8,006 old and new label records](stage3_label_audit.csv)
- [BVSE model input and target file](training_dataset_BVSE_3D.csv)
- [BVSE composition split manifest](bvse_split_manifest.csv)
- [Previously completed model results on these labels](../05_internal_bvse_benchmark/results/all_test_results.csv)
- [Six paired inputs](six_paired_inputs.csv)
- [Correlation summary](correlation_summary.csv)
- [All 720 permutations](all_720_permutations.csv)
- [Prefactors reconstructed from the rounded table](prefactor_inferred_from_rounded_table.csv)
- [Verification summary](verification.json)
- [Numerical audit script](audit.py)
