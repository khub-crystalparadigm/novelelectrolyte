"""
Class Imbalance Handling for Solid-State Electrolyte Screening
=============================================================
Application: Binary Classification for Fast Ion Conductor Discovery (Ea < 0.4 eV)
Techniques: Class Weighting & Validation-Tuned Decision Thresholds
Constraint: No synthetic oversampling (No SMOTE/ADASYN)
Split: Stratified 70% Train, 15% Validation, 15% Test (random_state=42)

Author: Materials Science & Machine Learning Research Team
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)
from sklearn.utils.class_weight import compute_sample_weight

# Models
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from benchmark_data import RANDOM_STATE, load_and_split_data, run_parser

# Suppress warnings for clean reporting
warnings.filterwarnings("ignore")

# Ensure UTF-8 stdout encoding on Windows
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Set random seed
np.random.seed(RANDOM_STATE)

# Plotting aesthetic configuration
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14


# ==============================================================================
# 1. DATA LOADING AND STRATIFIED PARTITIONING
# ==============================================================================
def compute_metrics(y_true, y_pred, y_prob):
    """
    Computes standard classification metrics for binary minority classification.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except Exception:
        roc_auc = np.nan
    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except Exception:
        pr_auc = np.nan

    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    }


# ==============================================================================
# 3. TASK 1: MODEL INITIALIZATION & TRAINING (UNWEIGHTED & CLASS-WEIGHTED)
# ==============================================================================
def build_and_train_models(X_train, y_train):
    """
    Constructs and trains both unweighted and class-weighted versions of each model.
    
    MECHANICAL EXPLANATION OF CLASS WEIGHTING BY MODEL:
    --------------------------------------------------
    1. XGBoost:
       - Uses `scale_pos_weight = N_negative / N_positive` strictly on the training set.
       - Mechanism: In XGBoost's objective function, the gradients g_i and hessians h_i 
         for positive instances are multiplied by scale_pos_weight:
             L = sum_{i in neg} l(y_i, p_i) + scale_pos_weight * sum_{j in pos} l(y_j, p_j)
         This penalizes false negatives ~13x more heavily during tree split selection 
         and leaf weight calculations.
    
    2. Random Forest:
       - Uses `class_weight='balanced'`.
       - Mechanism: Automatically adjusts weights inversely proportional to class frequencies:
             w_c = N_total / (N_classes * N_c)
         In decision tree splits, impurity criteria (Gini / Entropy) weight each sample's 
         contribution by w_c, ensuring the minority class exerts equal influence on split 
         boundaries.
    
    3. Gradient Boosting Classifier (scikit-learn):
       - Notice: GradientBoostingClassifier does NOT have a class_weight init parameter.
       - Mechanism: We compute per-sample weights using `compute_sample_weight('balanced', y_train)`
         and pass them into `.fit(X_train, y_train, sample_weight=sample_weight)`.
         During iterative boosting, sample weights multiply individual pseudo-residuals and 
         weighted terminal leaf estimates, forcing subsequent regression trees to focus on 
         misclassified minority instances.
    
    4. Logistic Regression:
       - Uses `class_weight='balanced'` with a standard scaler pipeline.
       - Mechanism: In the negative log-likelihood (cross-entropy) loss:
             J(theta) = - sum w_i [y_i log(p_i) + (1 - y_i) log(1 - p_i)] + reg
         The loss gradient for positive samples is magnified by w_1/w_0, shifting the 
         hyperplane decision boundary away from the minority class.
    
    """
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    print(f"\nTraining set balance: Negative (0) = {n_neg}, Positive (1) = {n_pos}")
    print(f"Calculated scale_pos_weight for XGBoost = {scale_pos_weight:.4f}")

    models = {}

    # --- 1. XGBoost ---
    models["XGBoost (Unweighted)"] = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=RANDOM_STATE,
        eval_metric='logloss',
        n_jobs=-1
    )
    models["XGBoost (Weighted)"] = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric='logloss',
        n_jobs=-1
    )

    # --- 2. Random Forest ---
    models["Random Forest (Unweighted)"] = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    models["Random Forest (Weighted)"] = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # --- 3. Gradient Boosting ---
    models["Gradient Boosting (Unweighted)"] = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=RANDOM_STATE
    )
    models["Gradient Boosting (Weighted)"] = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=RANDOM_STATE
    )

    # --- 4. Logistic Regression ---
    models["Logistic Regression (Unweighted)"] = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])
    models["Logistic Regression (Weighted)"] = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE))
    ])

    # Train all models
    fitted_models = {}
    sample_weights_train = compute_sample_weight('balanced', y_train)

    for name, model in models.items():
        print(f"Training {name}...")
        if name == "Gradient Boosting (Weighted)":
            # Pass sample_weight explicitly to fit
            model.fit(X_train, y_train, sample_weight=sample_weights_train)
        else:
            model.fit(X_train, y_train)
        fitted_models[name] = model

    return fitted_models


def evaluate_task1(fitted_models, X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Evaluates all unweighted and class-weighted models on Train, Val, and Test sets.
    Returns structured DataFrames and markdown tables.
    """
    records = []
    
    splits = [
        ("Train", X_train, y_train),
        ("Val", X_val, y_val),
        ("Test", X_test, y_test)
    ]

    for model_name, model in fitted_models.items():
        for split_name, X_s, y_s in splits:
            y_prob = model.predict_proba(X_s)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
            
            m = compute_metrics(y_s, y_pred, y_prob)
            records.append({
                "Model": model_name,
                "Split": split_name,
                "Accuracy": m["Accuracy"],
                "Precision": m["Precision"],
                "Recall": m["Recall"],
                "F1": m["F1"],
                "ROC-AUC": m["ROC-AUC"],
                "PR-AUC": m["PR-AUC"]
            })

    df_task1 = pd.DataFrame(records)
    return df_task1


def create_task1_comparison_table(df_task1):
    """
    Creates side-by-side comparison table for Test set metrics:
    Unweighted vs Weighted (Recall, Precision, F1 for minority proxy-positive samples).
    """
    test_df = df_task1[df_task1["Split"] == "Test"].copy()
    
    base_names = [
        "XGBoost",
        "Random Forest",
        "Gradient Boosting",
        "Logistic Regression"
    ]
    if any("TabPFN" in m for m in test_df["Model"]):
        base_names.append("TabPFN")

    comparison_records = []
    for base in base_names:
        unweighted_row = test_df[test_df["Model"] == f"{base} (Unweighted)"]
        weighted_row = test_df[test_df["Model"] == f"{base} (Weighted)"]
        
        if len(unweighted_row) == 0:
            continue
            
        u_rec = unweighted_row["Recall"].values[0]
        u_prec = unweighted_row["Precision"].values[0]
        u_f1 = unweighted_row["F1"].values[0]
        u_roc = unweighted_row["ROC-AUC"].values[0]
        u_pr = unweighted_row["PR-AUC"].values[0]

        if len(weighted_row) > 0:
            w_rec = weighted_row["Recall"].values[0]
            w_prec = weighted_row["Precision"].values[0]
            w_f1 = weighted_row["F1"].values[0]
            w_roc = weighted_row["ROC-AUC"].values[0]
            w_pr = weighted_row["PR-AUC"].values[0]
            rec_diff = w_rec - u_rec
            prec_diff = w_prec - u_prec
            f1_diff = w_f1 - u_f1
        else:
            w_rec, w_prec, w_f1, w_roc, w_pr = np.nan, np.nan, np.nan, np.nan, np.nan
            rec_diff, prec_diff, f1_diff = np.nan, np.nan, np.nan

        comparison_records.append({
            "Base Model": base,
            "Unweighted Recall": u_rec,
            "Weighted Recall": w_rec,
            "Delta Recall": rec_diff,
            "Unweighted Precision": u_prec,
            "Weighted Precision": w_prec,
            "Delta Precision": prec_diff,
            "Unweighted F1": u_f1,
            "Weighted F1": w_f1,
            "Delta F1": f1_diff,
            "Unweighted PR-AUC": u_pr,
            "Weighted PR-AUC": w_pr
        })

    df_comp = pd.DataFrame(comparison_records)
    return df_comp


# ==============================================================================
# 4. TASK 2: DECISION THRESHOLD TUNING & CURVE GENERATION
# ==============================================================================
def tune_decision_thresholds(fitted_models, X_val, y_val, X_test, y_test, output_dir="."):
    """
    Performs grid sweep of decision thresholds strictly on the VALIDATION set,
    identifies optimal threshold maximizing validation F1, and evaluates on TEST set.
    Generates Precision-Recall-F1 vs Threshold curves for each model.
    """
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    
    tuning_models = {}
    for name, model in fitted_models.items():
        if "(Weighted)" in name:
            base = name.replace(" (Weighted)", "")
            tuning_models[base] = (name, model)
        elif "TabPFN" in name and "(Unweighted)" in name:
            tuning_models["TabPFN"] = (name, model)

    tuning_results = []
    threshold_curves_data = {}

    for base_name, (full_name, model) in tuning_models.items():
        print(f"\nTuning threshold for: {full_name} ...")
        y_val_prob = model.predict_proba(X_val)[:, 1]
        y_test_prob = model.predict_proba(X_test)[:, 1]

        # Sweep on validation set
        val_precisions = []
        val_recalls = []
        val_f1s = []

        best_val_f1 = -1.0
        best_threshold = 0.5

        for tau in thresholds:
            y_val_pred_tau = (y_val_prob >= tau).astype(int)
            p = precision_score(y_val, y_val_pred_tau, zero_division=0)
            r = recall_score(y_val, y_val_pred_tau, zero_division=0)
            f = f1_score(y_val, y_val_pred_tau, zero_division=0)
            
            val_precisions.append(p)
            val_recalls.append(r)
            val_f1s.append(f)

            # Maximize validation F1
            if f > best_val_f1:
                best_val_f1 = f
                best_threshold = tau
            elif f == best_val_f1 and best_val_f1 > 0:
                if p > precision_score(y_val, (y_val_prob >= best_threshold).astype(int), zero_division=0):
                    best_threshold = tau

        threshold_curves_data[base_name] = {
            "thresholds": thresholds,
            "precision": val_precisions,
            "recall": val_recalls,
            "f1": val_f1s,
            "optimal_threshold": best_threshold,
            "best_val_f1": best_val_f1
        }

        print(f"Optimal threshold on Validation set: tau* = {best_threshold:.2f} (Val F1 = {best_val_f1:.4f})")

        # Evaluate on Test set using optimal threshold
        y_test_pred_opt = (y_test_prob >= best_threshold).astype(int)
        test_p_opt = precision_score(y_test, y_test_pred_opt, zero_division=0)
        test_r_opt = recall_score(y_test, y_test_pred_opt, zero_division=0)
        test_f1_opt = f1_score(y_test, y_test_pred_opt, zero_division=0)
        test_cm_opt = confusion_matrix(y_test, y_test_pred_opt)

        # Default 0.5 threshold on Test set for direct comparison
        y_test_pred_def = (y_test_prob >= 0.5).astype(int)
        test_p_def = precision_score(y_test, y_test_pred_def, zero_division=0)
        test_r_def = recall_score(y_test, y_test_pred_def, zero_division=0)
        test_f1_def = f1_score(y_test, y_test_pred_def, zero_division=0)
        test_cm_def = confusion_matrix(y_test, y_test_pred_def)

        tuning_results.append({
            "Base Model": base_name,
            "Model Variant Used": full_name,
            "Optimal Threshold (Val)": best_threshold,
            "Val F1 at tau*": best_val_f1,
            "Val F1 at tau=0.5": f1_score(y_val, y_val_prob >= 0.5, zero_division=0),
            "Test Average Precision": average_precision_score(y_test, y_test_prob),
            "Test Precision (tau=0.5)": test_p_def,
            "Test Recall (tau=0.5)": test_r_def,
            "Test F1 (tau=0.5)": test_f1_def,
            "Test Confusion Matrix (tau=0.5)": test_cm_def.tolist(),
            "Test Precision (tau*)": test_p_opt,
            "Test Recall (tau*)": test_r_opt,
            "Test F1 (tau*)": test_f1_opt,
            "Test Confusion Matrix (tau*)": test_cm_opt.tolist()
        })

        # Plot individual curve
        plot_individual_threshold_curve(
            base_name,
            thresholds,
            val_precisions,
            val_recalls,
            val_f1s,
            best_threshold,
            best_val_f1,
            test_f1_opt,
            output_dir
        )

    # Plot multi-panel composite figure for publication
    plot_composite_threshold_curves(threshold_curves_data, output_dir)

    df_tuning = pd.DataFrame(tuning_results)
    return df_tuning, threshold_curves_data


def plot_individual_threshold_curve(model_name, thresholds, precisions, recalls, f1s, opt_tau, best_val_f1, test_f1, output_dir):
    """
    Plots and saves individual Precision-Recall-F1 vs. Threshold curve.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)

    ax.plot(thresholds, precisions, label='Precision (Positive Class)', color='#1f77b4', linewidth=2.5, linestyle='--')
    ax.plot(thresholds, recalls, label='Recall (Positive Class)', color='#d62728', linewidth=2.5, linestyle='-.')
    ax.plot(thresholds, f1s, label='F1-Score', color='#2ca02c', linewidth=3.0)

    # Mark optimal threshold with vertical line
    ax.axvline(x=opt_tau, color='#7f7f7f', linestyle=':', linewidth=2, label=f'Optimal $\\tau^* = {opt_tau:.2f}$')
    
    # Mark maximum F1 point
    ax.scatter([opt_tau], [best_val_f1], color='#2ca02c', s=100, zorder=5, edgecolors='black', linewidth=1.5)
    
    ax.annotate(
        f'$\\tau^*={opt_tau:.2f}$\nVal F1={best_val_f1:.3f}\nTest F1={test_f1:.3f}',
        xy=(opt_tau, best_val_f1),
        xytext=(opt_tau + 0.08 if opt_tau < 0.7 else opt_tau - 0.28, best_val_f1 - 0.12),
        arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=7),
        fontsize=10,
        fontweight='bold',
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#2ca02c", lw=1.5, alpha=0.95)
    )

    ax.set_title(f'Decision Threshold Tuning on Validation Set — {model_name}', pad=12, fontweight='bold')
    ax.set_xlabel('Classification Probability Threshold ($\\tau$)', labelpad=8)
    ax.set_ylabel('Metric Score on Validation Set', labelpad=8)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='lower left', frameon=True, framealpha=0.95, edgecolor='#cccccc')

    plt.tight_layout()
    clean_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    save_path = os.path.join(output_dir, f"pr_vs_threshold_{clean_name}.png")
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot: {save_path}")


def plot_composite_threshold_curves(curves_data, output_dir):
    """
    Plots a multi-panel figure containing threshold sweeps for all models.
    """
    n_models = len(curves_data)
    if n_models == 0:
        return
        
    cols = 2
    rows = (n_models + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 5 * rows), dpi=300)
    axes = np.array(axes).flatten()

    for idx, (model_name, data) in enumerate(curves_data.items()):
        ax = axes[idx]
        taus = data["thresholds"]
        p = data["precision"]
        r = data["recall"]
        f = data["f1"]
        opt_tau = data["optimal_threshold"]
        val_f1 = data["best_val_f1"]

        ax.plot(taus, p, label='Precision', color='#1f77b4', linewidth=2.0, linestyle='--')
        ax.plot(taus, r, label='Recall', color='#d62728', linewidth=2.0, linestyle='-.')
        ax.plot(taus, f, label='F1-Score', color='#2ca02c', linewidth=2.5)

        ax.axvline(x=opt_tau, color='#555555', linestyle=':', linewidth=1.8, label=f'$\\tau^* = {opt_tau:.2f}$')
        ax.scatter([opt_tau], [val_f1], color='#2ca02c', s=70, zorder=5, edgecolors='black')

        ax.set_title(f"{model_name}", fontweight='bold', fontsize=12)
        ax.set_xlabel('Probability Threshold ($\\tau$)', fontsize=10)
        ax.set_ylabel('Score', fontsize=10)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='lower left', fontsize=9, framealpha=0.9)

    # Hide extra subplots if odd count
    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle('Validation Set Decision Threshold Sweeps for Proxy-Label Screening ($E_a < 0.4\\text{ eV}$)',
                 fontsize=15, fontweight='bold', y=0.99)
    plt.tight_layout()
    composite_path = os.path.join(output_dir, "threshold_tuning_composite_paper.png")
    fig.savefig(composite_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved composite publication plot: {composite_path}")


# ==============================================================================
# 5. TASK 3: CONSOLIDATED SUMMARY TABLE GENERATION
# ==============================================================================
def generate_task3_summary(df_task1, df_tuning):
    """
    Creates the required final consolidated table for the research paper:
    Model | Unweighted F1 (test) | Class-weighted F1 (test) | Threshold-tuned F1 (test) | Optimal threshold value
    """
    test_df = df_task1[df_task1["Split"] == "Test"]
    
    summary_rows = []
    base_models = df_tuning["Base Model"].tolist()

    for base in base_models:
        # 1. Unweighted F1
        unw_row = test_df[test_df["Model"] == f"{base} (Unweighted)"]
        unw_f1 = unw_row["F1"].values[0] if len(unw_row) > 0 else np.nan

        # 2. Class-Weighted F1
        w_row = test_df[test_df["Model"] == f"{base} (Weighted)"]
        w_f1 = w_row["F1"].values[0] if len(w_row) > 0 else np.nan

        # 3. Threshold-tuned info
        tune_row = df_tuning[df_tuning["Base Model"] == base]
        if len(tune_row) > 0:
            opt_tau = tune_row["Optimal Threshold (Val)"].values[0]
            tuned_f1 = tune_row["Test F1 (tau*)"].values[0]
        else:
            opt_tau = np.nan
            tuned_f1 = np.nan

        summary_rows.append({
            "Model": base,
            "Unweighted F1 (test)": unw_f1,
            "Class-weighted F1 (test)": w_f1,
            "Threshold-tuned F1 (test, weighted model + tuned threshold)": tuned_f1,
            "Optimal threshold value": opt_tau
        })

    df_summary = pd.DataFrame(summary_rows)
    return df_summary


# ==============================================================================
# 6. MAIN PIPELINE EXECUTION & EXPORTS
# ==============================================================================
def comparison_rows(metrics, tuned):
    validation = metrics[metrics["Split"] == "Val"].set_index("Model")
    test = metrics[metrics["Split"] == "Test"].set_index("Model")
    rows = []
    for name, test_row in test.iterrows():
        model, variant = name.removesuffix(")").rsplit(" (", 1)
        rows.append({
            "Model": model,
            "Strategy": {"Unweighted": "Unweighted", "Weighted": "Class weighting"}[variant],
            "Validation F1": validation.loc[name, "F1"],
            "Test F1": test_row["F1"],
            "Test Average Precision": test_row["PR-AUC"],
            "Threshold": 0.5,
        })
    for _, row in tuned.iterrows():
        rows.append({
            "Model": row["Base Model"],
            "Strategy": "Class weighting + threshold tuning",
            "Validation F1": row["Val F1 at tau*"],
            "Test F1": row["Test F1 (tau*)"],
            "Test Average Precision": row["Test Average Precision"],
            "Threshold": row["Optimal Threshold (Val)"],
        })
    return pd.DataFrame(rows)


def main():
    print("=" * 80)
    print("CLASS IMBALANCE HANDLING PIPELINE: SOLID-STATE ELECTROLYTE SCREENING")
    print("=" * 80)

    run_dir = run_parser("Run the conventional classifier benchmark").parse_args().run_dir
    output_dir = run_dir / "standard"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load and partition data
    X_train, X_val, X_test, y_train, y_val, y_test, features = load_and_split_data(run_dir=run_dir)

    # Step 2: Build and train models (Task 1)
    fitted_models = build_and_train_models(X_train, y_train)

    # Step 3: Evaluate Task 1 (Train / Val / Test)
    df_task1 = evaluate_task1(fitted_models, X_train, y_train, X_val, y_val, X_test, y_test)
    df_comp = create_task1_comparison_table(df_task1)

    # Step 4: Decision threshold tuning (Task 2)
    df_tuning, curves_data = tune_decision_thresholds(
        fitted_models, X_val, y_val, X_test, y_test, output_dir=output_dir
    )

    # Step 5: Consolidated summary table for research paper (Task 3)
    df_summary = generate_task3_summary(df_task1, df_tuning)

    # ==========================================================================
    # SAVE ALL RESULTS AS CSV & JSON
    # ==========================================================================
    df_task1.to_csv(os.path.join(output_dir, "metrics_task1_train_val_test.csv"), index=False)
    df_comp.to_csv(os.path.join(output_dir, "metrics_task1_comparison.csv"), index=False)
    df_tuning.to_csv(os.path.join(output_dir, "task2_threshold_tuning_results.csv"), index=False)
    df_summary.to_csv(os.path.join(output_dir, "task3_summary_table.csv"), index=False)

    comparison_rows(df_task1, df_tuning).to_csv(output_dir / "strategy_metrics.csv", index=False)

    # Supplementary JSON file for metadata
    supplementary_dict = {
        "dataset_summary": {
            "total_samples": len(X_train) + len(X_val) + len(X_test),
            "n_features": len(features),
            "positive_class_ratio": float(y_train.mean()),
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test)
        },
        "task1_test_comparison": df_comp.to_dict(orient="records"),
        "task2_tuning": df_tuning.to_dict(orient="records"),
        "task3_summary": df_summary.to_dict(orient="records")
    }
    with open(os.path.join(output_dir, "class_imbalance_experiment_results.json"), "w") as f:
        json.dump(supplementary_dict, f, indent=2)

    # ==========================================================================
    # PRINT FORMATTED OUTPUT TABLES
    # ==========================================================================
    print("\n" + "=" * 80)
    print("TASK 1 — COMPLETE TRAIN / VAL / TEST METRICS (ALL MODELS)")
    print("=" * 80)
    try:
        print(df_task1.to_markdown(index=False, floatfmt=".4f"))
    except Exception:
        print(df_task1.to_string(index=False))

    print("\n" + "=" * 80)
    print("TASK 1 — SIDE-BY-SIDE COMPARISON (UNWEIGHTED vs WEIGHTED ON TEST SET)")
    print("=" * 80)
    try:
        print(df_comp.to_markdown(index=False, floatfmt=".4f"))
    except Exception:
        print(df_comp.to_string(index=False))

    print("\n" + "=" * 80)
    print("TASK 2 — DECISION THRESHOLD TUNING (VALIDATION-TUNED -> TEST EVALUATED)")
    print("=" * 80)
    tuning_display_cols = [
        "Base Model", "Optimal Threshold (Val)", "Val F1 at tau*",
        "Test Precision (tau=0.5)", "Test Recall (tau=0.5)", "Test F1 (tau=0.5)",
        "Test Precision (tau*)", "Test Recall (tau*)", "Test F1 (tau*)"
    ]
    try:
        print(df_tuning[tuning_display_cols].to_markdown(index=False, floatfmt=".4f"))
    except Exception:
        print(df_tuning[tuning_display_cols].to_string(index=False))

    print("\n" + "=" * 80)
    print("TASK 3 — FINAL CONSOLIDATED SUMMARY TABLE FOR RESEARCH PAPER")
    print("=" * 80)
    try:
        print(df_summary.to_markdown(index=False, floatfmt=".4f"))
    except Exception:
        print(df_summary.to_string(index=False))

    print("\nAll plots, CSVs, and JSON artifacts successfully saved.")
    return df_task1, df_comp, df_tuning, df_summary


if __name__ == "__main__":
    main()
