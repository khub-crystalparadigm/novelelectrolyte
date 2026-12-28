# The 5 Machine Learning Models Evaluated

> **Archive interpretation:** the 8,006 labels used by these historical benchmark outputs came from the reciprocal-distance proxy `1 / min_distance`, not computed BVSE barriers. Phrases such as “fast conductor” refer only to the archived proxy-positive class. These metrics measure reproduction of those labels, not ionic transport or experimental conductivity.

To comprehensively evaluate class imbalance handling across diverse inductive biases, we benchmarked five distinct model families spanning foundation models, gradient-boosted ensembles, bagging ensembles, and linear baselines.

---

## 1. TabPFN (Prior-Data Fitted Network for Tabular Data)

### 1.1 Architecture & Inductive Bias
- **Paradigm**: In-Context Tabular Foundation Model (Transformer Architecture).
- **Core Mechanism**: Pretrained offline on millions of synthetic causal Bayesian prior distributions generated via structural causal models. During inference, TabPFN takes the entire training set as in-context prompts and makes predictions on query samples in a single forward pass without iterative backpropagation.
- **Library Version**: `tabpfn 8.5.0` (PriorLabs TabPFN v2 client).
- **Context Limit**: Handles up to **10,000 samples** per context window. The entire training set (5,604 samples) and all SMOTE-augmented sets (up to 8,690 samples) fit without downsampling.

### 1.2 Performance & Imbalance Behavior
- **Test Set F1**: **0.9143** (highest archived proxy-label score in this benchmark).
- **PR-AUC**: **0.9815** (Highest across all models).
- **ROC-AUC**: **0.9976**.
- **Imbalance Response**:
  - Class Weighting: *Not supported* by transformer attention architecture.
  - Threshold Tuning ($\tau^* = 0.40$): Improves F1 from 0.9091 to **0.9143**, detecting 80 out of 86 proxy-positive samples with only 9 false alarms.
  - SMOTE-NC (20%): Matches threshold tuning at **0.9143 F1**, with PR-AUC of **0.9820**.

---

## 2. XGBoost (Extreme Gradient Boosted Decision Trees)

### 2.1 Architecture & Inductive Bias
- **Paradigm**: Regularized Second-Order Gradient Boosting.
- **Core Mechanism**: Minimizes regularized objective $\mathcal{L}^{(t)} = \sum_{i=1}^n [g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i)] + \Omega(f_t)$ where $g_i, h_i$ are first and second order loss gradients.
- **Hyperparameters**: `n_estimators=300`, `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`.

### 2.2 Performance & Imbalance Behavior
- **Test Set Baseline F1 (Unweighted)**: 0.8864 (Precision: 86.67%, Recall: 90.70%, PR-AUC: 0.9589).
- **With Class Weighting (`scale_pos_weight=13.01`)**: F1 drops to 0.8632 due to precision falling to 78.85% (22 false positives).
- **With Threshold Tuning ($\tau^*=0.90$)**: F1 rises to **0.8889** (Precision: 89.41%, Recall: 88.37%, PR-AUC: 0.9601), eliminating 13 false positives.
- **With SMOTE-NC (20% share)**: F1 reaches **0.8889** (Precision: 85.11%, Recall: 93.02%, PR-AUC: 0.9703).

---

## 3. Gradient Boosting Classifier (Scikit-Learn)

### 3.1 Architecture & Inductive Bias
- **Paradigm**: Sequential Stagewise Additive Gradient Boosted Trees.
- **Core Mechanism**: Fits decision trees to pseudo-residuals $-\left[\frac{\partial L(y_i, f(\mathbf{x}_i))}{\partial f(\mathbf{x}_i)}\right]$ using binomial deviance loss.
- **Hyperparameters**: `n_estimators=300`, `learning_rate=0.05`, `max_depth=5`, `subsample=0.8`, `random_state=42`.

### 3.2 Performance & Imbalance Behavior
- **Test Set Baseline F1 (Unweighted)**: 0.8571 (Precision: 84.27%, Recall: 87.21%, PR-AUC: 0.9653).
- **With Class Weighting**: F1 = 0.8556 (Recall increases to 93.02%, Precision drops to 79.21%).
- **With Threshold Tuning ($\tau^*=0.85$)**: F1 reaches **0.8851** (Precision: 87.50%, Recall: 89.53%, PR-AUC: 0.9619).
- **With SMOTE-NC (20% share)**: F1 reaches **0.8715** (Precision: 83.87%, Recall: 90.70%, PR-AUC: 0.9648).

---

## 4. Random Forest (Bagging Ensemble of Decision Trees)

### 4.1 Architecture & Inductive Bias
- **Paradigm**: Bootstrap Aggregation (Bagging) with Random Subspace Selection.
- **Core Mechanism**: Averages predictions over 300 deep unpruned decision trees trained on bootstrap samples with $\sqrt{D}$ random feature subsets per split.
- **Hyperparameters**: `n_estimators=300`, `max_depth=None`, `min_samples_split=2`, `max_features='sqrt'`, `random_state=42`.

### 4.2 Performance & Imbalance Behavior
- **Test Set Baseline F1 (Unweighted)**: 0.8706 (Precision: 88.10%, Recall: 86.05%, PR-AUC: 0.9731).
- **With Class Weighting (`balanced_subsample`)**: F1 drops to 0.8495 (Precision drops to 79.00%).
- **With Threshold Tuning ($\tau^*=0.70$)**: F1 drops to 0.8353 (Recall decreases to 82.56%).
- **With SMOTE-NC (20% share)**: F1 reaches **0.8757** (Precision: 79.59%, Recall: 90.70%, PR-AUC: 0.9655).
- **Key Insight**: Random Forest uniquely benefits most from SMOTE-NC rather than threshold tuning, because localized synthetic samples enrich the bootstrap subsets for tree splitting.

---

## 5. Logistic Regression (L2-Regularized Linear Baseline)

### 5.1 Architecture & Inductive Bias
- **Paradigm**: Regularized Generalized Linear Model with Sigmoid Link.
- **Preprocessing Pipeline**: Continuous descriptors standardized to $\mu=0, \sigma=1$ via `StandardScaler()`; categorical spacegroup descriptors one-hot encoded with `handle_unknown='ignore'`.
- **Hyperparameters**: `C=1.0`, `penalty='l2'`, `solver='lbfgs'`, `max_iter=2000`, `random_state=42`.

### 5.2 Performance & Imbalance Behavior
- **Test Set Baseline F1 (Unweighted)**: 0.8372 (Precision: 83.72%, Recall: 83.72%, PR-AUC: 0.9301).
- **With Class Weighting**: F1 drops severely to 0.7830. While recall jumps to 96.51% (83/86 detected), false positives jump to 43 (Precision drops to 65.87%).
- **With Threshold Tuning ($\tau^*=0.90$)**: F1 recovers to 0.8315.
- **With SMOTE-NC (20% share)**: F1 reaches **0.8427** (Precision: 77.78%, Recall: 89.53%, PR-AUC: 0.9306).

---

## 6. Cross-Model Inductive Comparison

| Model | Inductive Complexity | Sensitivity to Class Skew | Calibration Sharpness | Primary Failure Mode under Imbalance |
| :--- | :--- | :--- | :--- | :--- |
| **TabPFN** | High (Transformer Prior) | Low (Pretrained Bayesian In-Context) | Exceptionally High (sharp posterior) | Minor threshold offset at default 0.5 |
| **XGBoost** | High (Boosted Trees) | Moderate (Gradient scaling) | High (Shrinkage + Regularization) | False positive inflation with `scale_pos_weight` |
| **Gradient Boosting** | High (Stagewise Trees) | Moderate (Residual weighting) | Moderate-High | Over-penalizing majority margin |
| **Random Forest** | High (Bagging Ensemble) | High (Minority sparsity in bootstraps) | Moderate (Vote averaging compresses extremes)| Tree voting dilution on rare minority |
| **Logistic Regression** | Low (Linear Hyperplane) | Severe (Hyperplane shift) | Moderate-Low (Nonlinear boundaries missed) | Extreme precision collapse under class weighting |
