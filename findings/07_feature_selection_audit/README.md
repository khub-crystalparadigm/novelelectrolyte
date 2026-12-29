# Feature-selection and SMOTE-NC audit

The original manuscript §3.4 describes removing leakage fields and constant descriptors, followed by Pearson pruning at |r| > 0.75. This audit reproduces the exact 44-feature file with the original source-column order and all 8,006 rows. The result identifies a reproducible procedure consistent with the archive. The original feature-selection script remains unavailable.

| Stage | Count | Change |
| --- | ---: | --- |
| Recovered source file | 169 | Includes material ID, formula and derived outputs |
| Numeric candidate features | 161 | Exclude ID, formula, text crystal system and five target-derived fields |
| Varying numeric candidate features | 141 | Exclude 20 constant columns |
| Historical model inputs | 44 | Exclude 97 columns under the source-order Pearson rule |

The five excluded target-derived fields are `estimated_barrier`, `min_distance`, `sigma_800K`, `sigma_1200K` and `ratio`. The Pearson rule drops a column if it exceeds the threshold against any earlier column. The earlier column can itself be dropped. For example, shear modulus is removed due to its correlation with the earlier bulk modulus column (|r| ≈ 0.912). The archived 44 inputs match the reconstructed column order and their source values after joining by material ID (maximum absolute difference about 6.62 × 10⁻²⁴).

At the manuscript's 0.75 cutoff, the same source-order rule yields 46 features on either reconstructed historical training subset. Both add `MagpieData mean NpUnfilled` and `avg_dev CN_VoronoiNN`. The composition-grouped training subset yields 42. The 168 sensitivity cases vary row subset, threshold, column order, and pruning algorithm. The [exact-match cutoff intervals](exact_match_cutoff_intervals.csv) show that lower, undocumented thresholds could also match the archived list on the two historical training subsets. That is why the result supports the all-row reconstruction at the reported setting without proving what the original script did.

## SMOTE-NC was a later decision

The original SMOTE-NC pipeline loads the prepared 44-feature file, splits the rows and resamples only the training partition. The nominal minority shares were 20%, 30% and 40%. The archived comparison code uses the maximum **test F1** to choose among these variants. The saved metric table independently shows that 20% also wins on **validation F1** for each conventional model across the three settings tried.

| Model | Validation F1 at 20% / 30% / 40% | Test F1 at 20% / 30% / 40% |
| --- | --- | --- |
| XGBoost | 0.9213 / 0.9040 / 0.9101 | 0.8889 / 0.8571 / 0.8634 |
| Random forest | 0.8791 / 0.8729 / 0.8743 | 0.8478 / 0.8191 / 0.8254 |
| Gradient boosting | 0.9091 / 0.8889 / 0.8989 | 0.8715 / 0.8556 / 0.8587 |
| Logistic regression | 0.8710 / 0.8663 / 0.8557 | 0.8324 / 0.8211 / 0.8163 |

These ratio comparisons refer to the archived distance-defined labels and four conventional models. SMOTE changes the number of training rows and their class balance. It leaves the 44 input columns in place. A model may still perform best without SMOTE or with a tuned threshold.

## Evidence files

- [Column-by-column audit](feature_fate_169_columns.csv)
- [168 correlation-filter configurations](correlation_sensitivity.csv)
- [Historical SMOTE F1 by split and ratio](historical_smote_f1.csv)
- [Actual augmented training sizes](historical_smote_training_counts.csv)
- [Verification summary](audit_result.json)
- [Reproducible audit script](audit.py)
