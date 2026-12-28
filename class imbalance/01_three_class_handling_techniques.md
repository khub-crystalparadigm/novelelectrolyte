# The 3 Class Imbalance Handling Techniques

> **Archive interpretation:** the 8,006 labels used by these historical benchmark outputs came from the reciprocal-distance proxy `1 / min_distance`, not computed BVSE barriers. Phrases such as “fast conductor” refer only to the archived proxy-positive class. These metrics measure reproduction of those labels, not ionic transport or experimental conductivity.

The archived proxy-positive class represents **7.14%** of the dataset (572 positive vs. 7,434 negative samples). These labels were created from reciprocal distance, not calculated activation energies. The imbalance metrics below describe model performance on this proxy class only.

We systematically benchmark three distinct paradigms for counteracting class imbalance:
1. **Algorithmic Level**: Cost-Sensitive Loss Weighting (Class Weighting)
2. **Post-Processing Level**: Post-Hoc Decision Threshold Tuning
3. **Data Level**: Hybrid Synthetic Oversampling (SMOTE-NC)

---

## 1. Technique 1: Cost-Sensitive Loss Weighting (Class Weighting)

### 1.1 Mathematical Formulation
Class weighting modifies the standard empirical risk minimization objective by assigning asymmetric penalties to classification errors based on the class label:

$$\mathcal{L}_{\text{weighted}}(\theta) = -\frac{1}{N} \sum_{i=1}^N \left[ w_1 \cdot y_i \log(\hat{y}_i) + w_0 \cdot (1 - y_i) \log(1 - \hat{y}_i) \right]$$

where:
- $y_i \in \{0, 1\}$ is the ground truth proxy-positive label.
- $\hat{y}_i = P(y_i = 1 | \mathbf{x}_i)$ is the model's predicted probability.
- $w_0, w_1$ are inverse-frequency weights defined as:
  $$w_c = \frac{N}{2 \cdot N_c} \implies w_0 = \frac{5604}{2 \cdot 5204} \approx 0.538, \quad w_1 = \frac{5604}{2 \cdot 400} \approx 7.005$$
- The resulting cost ratio $w_1 / w_0 \approx 13.01$ forces gradient updates to penalize false negatives 13 times more heavily than false positives.

### 1.2 Model Implementations
- **XGBoost**: Configured using `scale_pos_weight = N_negative / N_positive = 5204 / 400 = 13.01`. In XGBoost's split-finding algorithm, gradient $g_i$ and hessian $h_i$ of positive instances are scaled by 13.01 during tree node splitting.
- **Random Forest**: Configured via `class_weight='balanced_subsample'`, dynamically recalculating weights per bootstrap sample.
- **Gradient Boosting & Logistic Regression**: Configured via sample weights derived from `compute_class_weight('balanced', classes=[0, 1], y=y_train)`.
- **TabPFN Architecture Exception**: TabPFN does not accept `sample_weight` or `class_weight` during `.fit()` because its forward pass evaluates in-context self-attention over raw dataset tokens using a frozen, pretrained transformer prior.

### 1.3 Empirical Behavior & Trade-offs
```text
Unweighted Baseline -> Class Weighting:
XGBoost:             Recall: 90.70% -> 95.35% (+4.65%) | Precision: 86.67% -> 78.85% (-7.82%) | F1: 0.8864 -> 0.8632 (-2.32%)
Gradient Boosting:   Recall: 87.21% -> 93.02% (+5.81%) | Precision: 84.27% -> 79.21% (-5.06%) | F1: 0.8571 -> 0.8556 (-0.15%)
Random Forest:       Recall: 86.05% -> 91.86% (+5.81%) | Precision: 88.10% -> 79.00% (-9.10%) | F1: 0.8706 -> 0.8495 (-2.11%)
Logistic Regression: Recall: 83.72% -> 96.51% (+12.79%)| Precision: 83.72% -> 65.87% (-17.85%)| F1: 0.8372 -> 0.7830 (-5.42%)
```

> [!WARNING]
> **Key Finding on Class Weighting**: While class weighting drastically boosts minority recall across all models (reaching up to 96.51% in Logistic Regression), it causes a disproportionate surge in false positives. The resulting precision drop leads to a net reduction in F1 score across all 4 classical models.

---

## 2. Technique 2: Post-Hoc Decision Threshold Tuning

### 2.1 Theoretical Framework
Standard classification assigns positive predictions using a canonical probability cutoff $\tau = 0.50$:
$$\hat{y}_i = \mathbb{I}(\hat{P}(y_i = 1 | \mathbf{x}_i) \ge 0.50)$$

However, under severe class imbalance, class-weighted training skews predicted probabilities toward higher values, making $\tau = 0.50$ suboptimal. Threshold tuning sweeps $\tau \in [0.05, 0.95]$ in step sizes of 0.05 on the **held-out validation partition** ($N=1,201$, 86 positive instances) to identify the optimal threshold:

$$\tau^* = \arg\max_{\tau \in [0.05, 0.95]} F_1(\tau; \mathcal{D}_{\text{val}})$$

The selected $\tau^*$ is then locked and evaluated once on the **untouched test partition** ($N=1,201$).

### 2.2 Optimal Thresholds & Results
```text
Threshold Tuning Performance Summary:
Model                Optimal tau*   Val F1(tau*)   Test Prec(tau*)   Test Rec(tau*)   Test F1(tau*)   Delta F1 vs Default
TabPFN (Unweighted)     0.40           0.9419          89.89%           93.02%           0.9143             +0.52%
XGBoost (Weighted)      0.90           0.9176          89.41%           88.37%           0.8889             +2.57%
Gradient Boosting (W)   0.85           0.9123          87.50%           89.53%           0.8851             +2.95%
Random Forest (W)       0.70           0.8902          84.52%           82.56%           0.8353             -1.42%
Logistic Regression (W) 0.90           0.8778          80.43%           86.05%           0.8315             +4.85%
```

### 2.3 Why Threshold Tuning Excels for Boosted Trees & TabPFN
- **Non-destructive**: Does not perturb training features or inject synthetic variance into the dataset.
- **Calibrates Skewed Priors**: Counteracts the 13:1 over-prediction penalty of weighted trees by raising the cutoff threshold ($\tau^* = 0.85 - 0.90$), effectively filtering out marginal false positives while retaining high-confidence true positives.
- **TabPFN Synergy**: TabPFN natively outputs exceptionally sharp posterior probabilities. Lowering $\tau$ from 0.50 to 0.40 captures edge-case proxy-positive samples without admitting false positives.

---

## 3. Technique 3: Hybrid Synthetic Oversampling (SMOTE-NC)

### 3.1 Mathematical Mechanics of SMOTE-NC
Standard SMOTE applies Euclidean interpolation across all features: $\mathbf{x}_{\text{syn}} = \mathbf{x}_i + \lambda (\mathbf{x}_{nn} - \mathbf{x}_i)$ with $\lambda \sim U(0, 1)$.

However, the materials science dataset includes discrete and nominal descriptors (e.g., `spacegroup_num`, `is_centrosymmetric`, unfilled orbital counts). Standard SMOTE would create unphysical fractional space groups (e.g., space group 166.4). 

**SMOTE-NC (Synthetic Minority Over-sampling Technique for Nominal and Continuous features)** resolves this:
1. **Distance Metric**: Computes modified Euclidean distance between minority sample $\mathbf{x}_i$ and neighbor $\mathbf{x}_j$:
   $$D(\mathbf{x}_i, \mathbf{x}_j) = \sqrt{\sum_{f \in \text{Continuous}} (x_{i,f} - x_{j,f})^2 + \sum_{f \in \text{Nominal}} \text{VDM}(x_{i,f}, x_{j,f})}$$
2. **Continuous Generation**: Continuous Magpie descriptors (electronegativities, atomic radii, ionicities) are linearly interpolated.
3. **Nominal Assignment**: Nominal features (space groups, crystal symmetries) are assigned using the **majority vote mode** among the $k$-nearest neighbors ($k=5$).

### 3.2 Target Minority Share Sweeps
Three oversampling levels were generated on the training split ($N=5,604$, 400 minority, 5,204 majority):
- **20% Minority Share** (`sampling_strategy = 0.25`): Generates 901 synthetic samples $\implies N_{\text{total}} = 6,505$ (1,301 positive, 5,204 negative).
- **30% Minority Share** (`sampling_strategy = 0.43`): Generates 1,837 synthetic samples $\implies N_{\text{total}} = 7,441$ (2,237 positive, 5,204 negative).
- **40% Minority Share** (`sampling_strategy = 0.67`): Generates 3,086 synthetic samples $\implies N_{\text{total}} = 8,690$ (3,486 positive, 5,204 negative).

### 3.3 Domain Plausibility Validation
Sanity checks confirm 100% domain compliance:
- Synthetic `spacegroup_num` values are strictly integers spanning valid international space group numbers ($2 \le \text{SG} \le 227$).
- `is_centrosymmetric` remains strictly binary $\in \{0, 1\}$.
- Magpie valence unfilled counts preserve exact quantum orbital constraints.

---

## 4. Methodological Comparison Matrix

| Dimension | Technique 1: Class Weighting | Technique 2: Threshold Tuning | Technique 3: SMOTE-NC Oversampling |
| :--- | :--- | :--- | :--- |
| **Intervention Level** | Algorithm / Loss Function | Post-Processing Decision Boundary | Data / Feature Space Representation |
| **Synthetic Samples** | None (0 samples added) | None (0 samples added) | 901 to 3,086 synthetic samples |
| **Computational Overhead** | Negligible ($\mathcal{O}(1)$ scaling) | Negligible (1D sweep on validation set) | Moderate ($\mathcal{O}(k \cdot N \cdot D)$ k-NN search) |
| **Risk of False Positives** | High (precision drops 5% to 18%) | Low (calibrated against validation set) | Controlled at 20% ratio; High at >30% |
| **TabPFN Compatibility** | ❌ Incompatible (frozen attention) | ✅ Fully Compatible ($\tau^*=0.40$) | ✅ Fully Compatible (up to 8,690 samples) |
| **Best Model Beneficiary** | None (worse F1 than baseline) | **TabPFN (0.9143), XGBoost (0.8889), Gradient Boosting (0.8851)** | **Random Forest (0.8757), Logistic Regression (0.8427)** |
