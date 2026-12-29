# Full reciprocal-distance benchmark

Internal analysis saved in the connected research folder.

All 8,006 structures have a valid reciprocal-distance target, including 795 rows with failed BVSE calculations. The original field matches the direct calculation 1/min_distance to a maximum absolute difference of 4.44e-16 Å⁻¹. The original strict cutoff selects 572 structures.

Each reduced composition belongs to one partition. The 7,211 earlier split assignments were preserved, and the 795 added structures were assigned by composition. The run uses the same 64 descriptors, without the reciprocal distance, minimum distance, or derived conductivity fields as inputs. The final split is 4,806 training, 1,600 validation and 1,600 held-out test structures.

## Original binary class, 1/min_distance < 0.40 Å⁻¹

| Model | Test F1 | Precision | Recall | Average precision |
| --- | ---: | ---: | ---: | ---: |
| TabPFN-v2 | 0.930 | 0.930 | 0.930 | 0.981 |
| RandomForest | 0.902 | 0.876 | 0.930 | 0.968 |
| XGBoost | 0.895 | 0.862 | 0.930 | 0.968 |
| LogisticRegression | 0.886 | 0.886 | 0.886 | 0.945 |
| GradientBoosting | 0.847 | 0.766 | 0.947 | 0.949 |

## Direct numeric target, 1/min_distance in Å⁻¹

| Model | Test MAE (Å⁻¹) | RMSE (Å⁻¹) | R² |
| --- | ---: | ---: | ---: |
| TabPFN-v2 | 0.0057 | 0.0174 | 0.978 |
| RandomForest | 0.0083 | 0.0205 | 0.969 |
| XGBoost | 0.0096 | 0.0180 | 0.976 |
| GradientBoosting | 0.0114 | 0.0202 | 0.970 |
| Ridge regression | 0.0157 | 0.0264 | 0.949 |
| Linear regression | 0.0157 | 0.0264 | 0.949 |

Logistic regression estimates a class probability. Linear and ridge regression are the corresponding numeric baselines. Both TabPFN tasks use one locally loaded v2 checkpoint and the complete training context.

The two tasks measure recovery of a geometric quantity computed from a stored interatomic distance. They do not establish a migration energy or conductivity. Use the composition-matched 7,211-row benchmark for a controlled comparison of distance and BVSE targets. The 8,006-row extension adds coverage to the distance benchmark.

See [saved results](results/) and [figures](figures/). The shared 1,442-ID report keeps a link to the previous evaluation cohort, with models trained for the enlarged dataset.
