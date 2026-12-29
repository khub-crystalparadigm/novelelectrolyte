# How sensitive is the BVSE benchmark to the split?

The conventional benchmarks use five rotating, composition-grouped folds on the same 7,211 structures. Each outer fold serves as test once. In each rotation we select features only on three training folds and choose the class-balancing strategy and decision threshold on the separate validation fold. The model families and candidate strategies are the same for both targets. Each material has one held-out prediction per target and model.

| Conventional model | Old distance F1, mean ± SD | BVSE F1, mean ± SD | Old average precision | BVSE average precision | Old F1 higher, folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient boosting | 0.887 ± 0.044 | 0.490 ± 0.081 | 0.953 | 0.471 | 5/5 |
| Logistic regression | 0.862 ± 0.041 | 0.413 ± 0.075 | 0.941 | 0.350 | 5/5 |
| Random forest | 0.907 ± 0.026 | 0.576 ± 0.042 | 0.966 | 0.611 | 5/5 |
| XGBoost | 0.904 ± 0.027 | 0.535 ± 0.069 | 0.970 | 0.600 | 5/5 |

Fold standard deviations describe split-to-split variation. The folds share training structures across rotations, so these standard deviations are not confidence intervals for the difference.

## TabPFN on the exact same split

Both runs use the same pretrained checkpoint, 64 descriptors, all 4,327 training rows, 1,442 validation rows and 1,442 test rows. Each uses its own validation-selected threshold.

| Target | Threshold | F1 | Precision | Recall | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original geometric label | 0.44 | 0.886 | 0.856 | 0.918 | 0.976 |
| Calculated 3D barrier label | 0.31 | 0.650 | 0.800 | 0.548 | 0.743 |

This paired TabPFN check uses one split. The five-fold robustness result applies to the four conventional models.

## What we can say about BVSE and MD

The model checks predict a binary BVSE cutoff across thousands of structures. The MD comparison asks whether the fine-grid barrier orders conductivity for six accepted trajectories. The two evaluations have different outcomes and sample sizes, so their numerical scores are not comparable.

At fixed temperature, a lower migration barrier can favor faster motion when other properties are comparable. A static percolation barrier does not include the full finite-temperature dynamics. Conductivity also depends on the population of mobile ions and how their motion contributes to transport. The six materials provide limited information about an association.

| Fine-grid 3D barrier vs MD conductivity | Coefficient | Exact p |
| --- | ---: | ---: |
| Pearson on raw conductivity | -0.143 | 0.747 |
| Pearson on log₁₀ conductivity | -0.343 | 0.581 |
| Spearman on conductivity ranks | -0.174 | 0.750 |

With one structure removed at a time, the raw Pearson coefficient ranges from -0.359 to +0.115. These checks retain the six-material result as the primary comparison. They provide little evidence that the calculated barriers reliably order the MD conductivities.

Methods context: [BVSE pathway screening](https://pmc.ncbi.nlm.nih.gov/articles/PMC7242435/) and [sampling uncertainty in molecular dynamics](https://www.nature.com/articles/s41524-018-0074-y).

[Fold-wise metrics](results/fold_test_metrics.csv) · [Paired differences](results/paired_fold_differences.csv) · [TabPFN matched results](results/tabpfn_matched_target_metrics.csv) · [Window and transform checks](results/window_and_scale_correlations.csv) · [Leave-one-out coefficients](results/leave_one_material_out.csv)
