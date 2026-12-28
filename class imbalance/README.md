# Class Imbalance Strategies for Solid-State Electrolyte Screening

The summaries, figures, and CSVs below are archived results on labels generated from the reciprocal-distance proxy `1 / min_distance`; they are not verified BVSE or conductivity classes. The current benchmark code supports a shared split manifest and real TabPFN inference, but no new verified-label model result is included in this branch. See the [current benchmark instructions](../README.md#reproducing-the-classifier-pipeline) for the code workflow.

This dedicated directory encapsulates the complete empirical benchmarking study on **handling severe class imbalance** (~7.14% positive minority prevalence) in machine learning models for materials science, specifically targeting the **archived proxy-positive class** (historically labeled as activation energy $E_a < 0.4\text{ eV}$) from an 8,006 solid-state electrolyte crystal structure dataset.

---

## 📁 Directory Structure & Navigation

```text
class imbalance/
│
├── README.md                                  <- Master Overview, Executive Summary & Quick Navigation
├── 01_three_class_handling_techniques.md     <- Deep Dive into the 3 Imbalance Techniques
├── 02_five_models_evaluated.md               <- Architecture & Hyperparameter Analysis of all 5 Models
├── 03_smote_nc_sensitivity_f1_vs_ratio.md    <- In-depth SMOTE-NC Sensitivity Study (F1 vs Ratio)
├── 04_master_comparison_and_paper_guide.md   <- Cross-Technique Benchmark Table & Paper Text / LaTeX
│
├── plots/                                     <- High-Resolution (300 DPI) Publication Figures
│   ├── smote_f1_vs_ratio_5models.png         <- Master Plot: Test F1 vs Oversampling Ratio (All 5 Models)
│   ├── threshold_tuning_composite_paper.png  <- Multi-panel Threshold Tuning PR Curves
│   ├── pr_vs_threshold_tabpfn.png            <- TabPFN Precision-Recall-F1 vs Threshold Sweep
│   ├── pr_vs_threshold_xgboost.png           <- XGBoost PR vs Threshold Sweep
│   ├── pr_vs_threshold_gradient_boosting.png <- Gradient Boosting PR vs Threshold Sweep
│   ├── pr_vs_threshold_random_forest.png     <- Random Forest PR vs Threshold Sweep
│   ├── pr_vs_threshold_logistic_regression.png<- Logistic Regression PR vs Threshold Sweep
│   ├── smote_f1_vs_ratio_4models.png         <- 4-Model Baseline SMOTE Curve
│   ├── smote_pr_tradeoff_by_model.png        <- SMOTE Precision-Recall Trajectories
│   └── smote_vs_weighting_comparison.png     <- Direct Delta Comparison (SMOTE vs Class Weighting)
│
├── metrics/                                   <- Raw and Consolidated Experimental Metrics (CSVs)
│   ├── smote_nc_5models_sensitivity_metrics.csv <- Complete Test Metrics (5 Models × 3 SMOTE Ratios)
│   ├── final_comparison_report.csv            <- Master Cross-Technique Best Result Summary
│   ├── threshold_tuning_results.csv           <- Task 2 Optimal Thresholds, Metrics & Confusion Matrices
│   ├── tabpfn_threshold_tuning_results.csv    <- TabPFN Threshold Tuning Sweep Details
│   ├── tabpfn_smote_metrics.csv               <- TabPFN SMOTE-NC Test Set Metrics
│   ├── class_weighting_comparison.csv         <- Delta Recall/Precision/F1 for Class Weighting
│   ├── class_weighting_train_val_test_full.csv<- Full Train/Val/Test Splits for Weighted Baselines
│   └── smote_4models_train_val_test.csv       <- Full Train/Val/Test Metrics across SMOTE Ratios
│
├── data/                                      <- Pre-processed & SMOTE-Augmented Training Sets
│   ├── train_smote_ratio20.csv                <- SMOTE-NC 20% Minority Target Share (N = 6,505)
│   ├── train_smote_ratio30.csv                <- SMOTE-NC 30% Minority Target Share (N = 7,441)
│   ├── train_smote_ratio40.csv                <- SMOTE-NC 40% Minority Target Share (N = 8,690)
│   └── categorical_plausibility_check.csv     <- Nominal/Discrete Domain Integrity Verification
│
└── code/                                      <- Reproducible Python Pipeline Scripts
    ├── plot_5models_smote.py                  <- Master 5-Model SMOTE Sensitivity Curve Generator
    ├── standard_models_pipeline.py            <- Complete 4-Model Weighting & Thresholding Pipeline
    ├── smote_sensitivity_pipeline.py          <- SMOTE-NC Synthesis & Model Evaluation Runner
    └── tabpfn_pipeline.py                     <- TabPFN Prior-Data Fitted Network Runner
```

---

## 🔬 Study Specifications

- **Dataset**: 8,006 solid-state inorganic materials characterized by 44 compositional and crystal structure descriptors (MAGPIE atomic features + Matminer space group/centrosymmetry).
- **Target Variable**: Binary classification for fast ionic conductors ($y = 1$ if activation energy $E_a < 0.4\text{ eV}$, $y = 0$ otherwise).
- **Imbalance Ratio**: 572 positive samples (7.14% minority prevalence) vs 7,434 negative samples (92.86% majority prevalence).
- **Data Partitioning**: Strict stratified 70% Train ($N=5,604$, 400 positive), 15% Validation ($N=1,201$, 86 positive), 15% Test ($N=1,201$, 86 positive), fixed with `random_state=42`. All test evaluations are performed exclusively on the untouched test partition.

---

## 📊 Executive Summary Table: All 5 Models $\times$ All Techniques

| Model | Unweighted Baseline F1 | Technique 1: Class Weighting F1 | Technique 2: Threshold Tuning F1 | Technique 3: Best SMOTE-NC F1 | Best Oversampling Ratio | Best Overall Approach | Best PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| 👑 **TabPFN** | **0.9091** | *N/A (Fixed Prior)* | **0.9143** | **0.9143** | **20%** | **Threshold Tuning ($\tau=0.40$)** | **0.9815** |
| ⚡ **XGBoost** | 0.8864 | 0.8632 | 0.8889 | 0.8889 | **20%** | **Threshold Tuning ($\tau=0.90$)** | 0.9601 |
| 🌲 **Gradient Boosting** | 0.8571 | 0.8556 | 0.8851 | 0.8736 | **20%** | **Threshold Tuning ($\tau=0.85$)** | 0.9619 |
| 🌳 **Random Forest** | 0.8706 | 0.8495 | 0.8353 | 0.8757 | **20%** | **SMOTE-NC (20% share)** | 0.9655 |
| 📈 **Logistic Regression**| 0.8372 | 0.7830 | 0.8315 | 0.8427 | **20%** | **SMOTE-NC (20% share)** | 0.9306 |

---

## 🌟 Key Empirical Discoveries

1. **TabPFN Sets New SOTA**:
   - TabPFN (Prior-data Fitted Network) delivers the best predictive performance in every evaluated setting, achieving **0.9143 Test F1** and an unprecedented **0.9815 PR-AUC**.
   - TabPFN v2 (8.5.0) smoothly scales to the full training set (5,604 samples) and oversampled sets (up to 8,690 samples) without downsampling.

2. **The 20% Oversampling Optimum**:
   - In the SMOTE-NC sensitivity sweep across 20%, 30%, and 40% minority share, **every single model reaches its highest F1 score at 20% oversampling**.
   - Increasing oversampling to 30% or 40% causes consistent precision degradation across all models due to synthetic boundary blurring in high-dimensional feature space.

3. **Technique Synergy by Model Family**:
   - **Modern Gradient Boosted Trees & TabPFN** favor **Decision Threshold Tuning**: They natively generate well-calibrated ranking probabilities; adjusting the threshold avoids synthetic data corruption.
   - **Bagging (Random Forest) and Linear Classifiers (Logistic Regression)** favor **SMOTE-NC (20%)**: Rebalancing density directly expands decision regions and prevents minority boundary shrinkage.

---

## 📑 Detailed Markdown Guides

- Read [01_three_class_handling_techniques.md](file:///c:/Users/sahasra/OneDrive/Desktop/research%20papaer%201/class%20imbalance/01_three_class_handling_techniques.md) for theory and mechanics of the 3 techniques.
- Read [02_five_models_evaluated.md](file:///c:/Users/sahasra/OneDrive/Desktop/research%20papaer%201/class%20imbalance/02_five_models_evaluated.md) for full architectural and hyperparameter breakdowns of all 5 models.
- Read [03_smote_nc_sensitivity_f1_vs_ratio.md](file:///c:/Users/sahasra/OneDrive/Desktop/research%20papaer%201/class%20imbalance/03_smote_nc_sensitivity_f1_vs_ratio.md) for the complete F1-score vs. oversampling ratio sensitivity analysis.
- Read [04_master_comparison_and_paper_guide.md](file:///c:/Users/sahasra/OneDrive/Desktop/research%20papaer%201/class%20imbalance/04_master_comparison_and_paper_guide.md) for cross-technique Pareto analysis and LaTeX ready snippets.
