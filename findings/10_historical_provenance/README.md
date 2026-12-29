# Historical training labels, shortlist and MD audit

The first Git commit, `68d6041`, contains both the classifier target and the screening quantity. Their contents match the current Git checkout after normalizing Windows line endings. The 8,006-row Stage 3 CSV is also byte-identical to the local upload `bvse 8k.csv`. The audit traced material IDs, reconstructed the target and shortlist, and replayed the historical conventional-model configurations.

## Which labels the models used

The archived Stage 3 field `estimated_barrier` equals `1 / min_distance` for all 8,006 structures, with a maximum numerical difference of 4.44 × 10⁻¹⁶ Å⁻¹. The numerator is the number one. The denominator is the stored interatomic distance in Å. Across the 15 shortlisted CIFs, the distance equals the nearest periodic Li–Br separation. The audit did not reconstruct the neighbor-selection method for the other chemistries.

The classifier CSV contains 44 descriptors and a binary `label`. Joining by material ID, every label equals the rule `1 / min_distance < 0.40 Å⁻¹`, or `min_distance > 2.50 Å`. The same 572 positive IDs appear in Stage 4. The archived conventional pipelines and the TabPFN notebook use the binary label as the target. The distance and its reciprocal are absent from the 44 inputs. The prior claim that these records were low-energy BVSE labels needs the distinction now made in the revised methods and abstract. Earlier BVSE experiments may have existed, but the project files examined supply no separate energy output linked to this original training run.

The later 0.20 Å BVlain run calculates 1D, 2D and 3D percolation barriers in eV. At the 3D cutoff of 0.40 eV, the same IDs give the following counts. Failed calculations stay unlabeled.

| Original distance label | 3D BVSE < 0.40 eV | 3D BVSE ≥ 0.40 eV | Calculation failed |
| --- | ---: | ---: | ---: |
| Positive | 33 | 518 | 21 |
| Negative | 335 | 6,325 | 774 |
| Total | 368 | 6,843 | 795 |

## What weighting, oversampling and the metric explain

The original conventional split used 5,604 training, 1,201 validation and 1,201 test rows, with 400, 86 and 86 positives, respectively. We re-created the split in archive order with seed 42. Each archived SMOTE-NC training table contains the same 5,604 originals in the same order plus 901, 1,837 or 3,086 synthetic rows. The two held-out sets were untouched. The historical selection of the oversampling ratio used test F1. This differs from the historical weighted threshold search, which used validation F1.

The values below are test F1. Each cell shows the detailed archive value followed by the replay value. The replay used scikit-learn 1.8.0 and XGBoost 3.2.0. Seven of the 24 values match at full precision, including all six logistic regression strategies and Random Forest at 20% SMOTE-NC. The largest absolute difference is 0.0250. The source of the remaining differences is unresolved. A version or execution difference can affect replay, but the label source is established independently by the row-by-row audit.

| Model | Unweighted | Weighted | Weighted and threshold tuned | SMOTE-NC 20% | SMOTE-NC 30% | SMOTE-NC 40% |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | .8864 / .8977 | .8632 / .8617 | .8889 / .8639 | .8889 / .8764 | .8571 / .8681 | .8634 / .8525 |
| Random Forest | .8706 / .8837 | .8495 / .8449 | .8353 / .8372 | .8478 / .8478 | .8191 / .8280 | .8254 / .8316 |
| Gradient Boosting | .8571 / .8736 | .8556 / .8571 | .8851 / .8864 | .8715 / .8603 | .8556 / .8508 | .8587 / .8449 |
| Logistic Regression | .8372 / .8372 | .7830 / .7830 | .8315 / .8315 | .8324 / .8324 | .8211 / .8211 | .8163 / .8163 |

Weighting at the default 0.50 threshold reduced archive test F1 for all four models. For logistic regression, it raised recall from 0.8372 to 0.9651 while lowering precision from 0.8372 to 0.6587. Unweighted accuracy was 0.9767. Accuracy should be read with minority-class metrics because predicting the negative class for all 1,201 historical test structures gives 0.9284 accuracy and zero positive-class F1. The 20% SMOTE-NC logistic regression output has average precision 0.9306, recall 0.8953, precision 0.7778 and F1 0.8324. Those metrics describe different properties of the same output.

The archived TabPFN notebook used its own 60/20/20 split and recorded precision 0.9052, recall 0.9130, F1 0.9091 and ROC-AUC 0.9974 on 1,602 test rows. The original cloud checkpoint and its predicted probabilities were unavailable for independent replay. A separate archived tuning script includes a fallback that generates validation and test probabilities from the known classes. All 12 recorded fields in its threshold table, including test F1 0.9556, match that fallback. Its SMOTE-NC metrics are literal constants in the source. These tuning and oversampling values are unsuitable as model evidence. The current manuscript cites the separately archived 0.9091 notebook baseline and leaves the unsupported tuning values out.

A genuine local TabPFN-v2 run trained on the geometric target over all 8,006 structures gave held-out F1 0.930 under a different, composition-grouped split and 64 descriptors. On identical rows, features and split for both targets, local TabPFN F1 was 0.886 for distance and 0.650 for BVSE. Five composition-grouped splits showed the same direction for each of the four conventional models. These later runs compare targets under controlled conditions. They measure a different question from the historical metric replay. [Full-size distance bench](../06_full_reciprocal_distance/Summary.md) · [Matched target benchmarks](../09_bvse_grouped_sensitivity/Summary.md)

## How the shortlist and MD values were recovered

The 15 lowest archived reciprocal distances out of the 346 Stage 7 rows recover all 15 original CIF IDs. Ordering by calculated 3D BVSE instead recovers only Li₂CaBr₄ among the candidates ranked 15th or better at 0.20 Å spacing, including a tie at the boundary. The separate fine-grid calculation on the original 15 finds one 3D barrier below 0.40 eV, again Li₂CaBr₄. LiCaTbBr₆ ranks sixth by the original distance score and 64th by the 0.20 Å 3D barrier among the 346. It has the highest 300 K MD conductivity among the six accepted fits.

Reprocessing the six recovered trajectories in their original MSD windows reproduces the reported values. Their conductivities range from 1.4414 × 10⁻⁴ to 1.3167 × 10⁻² S/cm. The MD values follow from the trajectories, fit windows, mobile-ion counts and cell volumes. The screening labels determine which materials proceeded to MD. For example, LiCaTbBr₆ gives 13.1668 mS/cm and LiCaNdBr₆ gives 0.1441 mS/cm. LiCaDyBr₆ gives 0.2914 mS/cm in its archived window and is sensitive to the other windows tested. The Li₂CaBr₄ comparison of 6.59 mS/cm from MD and 0.30 mS/cm from the room-temperature report is a separate material-specific comparison. The experimental phase assignment remains unresolved. [MD fit checks](../02_results/drive_md_refits/MD_Findings.md)

## Implications for the manuscript and response

The current manuscript already distinguishes the geometric screening and ML target from the separate BVSE calculations. The audit supports that account. It leaves the original shortlist and the trajectory-derived MD values intact. A reviewer need not ask directly about the classifier labels for the methods and abstract to identify the target accurately. The new BVSE-label model experiments can stay internal if the journal revision does not use them to make a model claim.

For R1.4, the response can state that a common assumed A of approximately 1.0 × 10⁴ S K cm⁻¹ reproduces the archived arithmetic and lacks an independent calibration. For R2.3, retain the distinction between the archived Table 4 rank comparison and the later BVSE-based comparison. The archived Spearman coefficient is −0.43, with exact p = 0.419. For the six paired fine-grid 3D barriers and MD conductivities, Spearman ρ = −0.17 (p = 0.75) and raw Pearson r = −0.14 (p = 0.75 when rounded). A common positive rescaling of A at 300 K preserves the ranking, so an error in A would not explain the rank result. The accepted MD subset supplies little evidence of ranking agreement. [Full rank checks and permutations](../08_arrhenius_rank_audit/README.md)

## Reproducible files

- [Audit and model replay code](audit.py)
- [Verification and archive checksums](verification.json)
- [Historical split by material ID](historical_split.csv)
- [All 24 conventional classifier comparisons](historical_replay.csv)
- [TabPFN fallback check](tabpfn_fallback_check.csv)
- [All 346 Stage 7 structures and ranks](shortlist_provenance.csv)
- [Six accepted MD fits paired with fine-grid BVSE](accepted_md_comparison.csv)
