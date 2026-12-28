"""
SMOTE Sensitivity Check Pipeline for Solid-State Electrolyte Screening
======================================================================
Application: Binary Classification for Fast Ion Conductor Discovery (Ea < 0.4 eV)
Objective: Evaluate SMOTE-NC as an oversampling sensitivity check vs Class Weighting & Threshold Tuning.
Constraint: SMOTE-NC applied strictly to the training set only (No data leakage).
Outputs: The smote subdirectory of the selected run directory.

Author: Materials Science & Machine Learning Research Team
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC

# Models
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from benchmark_data import RANDOM_STATE, load_and_split_data, run_parser
from standard_models_pipeline import compute_metrics

# Configuration
warnings.filterwarnings("ignore")
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

np.random.seed(RANDOM_STATE)

# Plotting configuration
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['figure.titlesize'] = 14

CATEGORICAL_FEATURES = (
    "spacegroup_num",
    "is_centrosymmetric",
    "MagpieData mode MendeleevNumber",
    "MagpieData mode NsUnfilled",
    "MagpieData mode NpUnfilled",
)
SMOTE_RATIOS = {"20%": 0.25, "30%": 0.43, "40%": 0.67}


def generate_smote_datasets(X_train, y_train, output_dir=None):
    """Resample training rows only, keeping the same columns for every model."""
    smote_datasets = {}
    for ratio, strategy in SMOTE_RATIOS.items():
        sampler = SMOTENC(
            categorical_features=list(CATEGORICAL_FEATURES),
            sampling_strategy=strategy,
            random_state=RANDOM_STATE,
        )
        X_res, y_res = sampler.fit_resample(X_train, y_train)
        augmented = X_res.assign(
            label=y_res.to_numpy(),
            is_synthetic=np.arange(len(X_res)) >= len(X_train),
        )
        if output_dir is not None:
            filename = f"train_smote_ratio{ratio.rstrip('%')}.csv"
            augmented.to_csv(output_dir / filename, index=False)
        smote_datasets[ratio] = (X_res, y_res, augmented)
    return smote_datasets


def get_base_models():
    return {
        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            n_jobs=-1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=RANDOM_STATE
        ),
        "Logistic Regression": Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
        ])
    }


def train_and_evaluate_smote_models(
    smote_datasets, X_val, y_val, X_test, y_test,
    model_factory=get_base_models, include_train=True,
):
    """Select each model's SMOTE ratio on validation F1, then score it on test."""
    records = []
    selected = {}

    def score(name, model, ratio, split, features, labels):
        probs = model.predict_proba(features)[:, 1]
        metrics = compute_metrics(labels, (probs >= 0.5).astype(int), probs)
        record = {
            "Model": name, "SMOTE Ratio": ratio,
            "Sampling Strategy": SMOTE_RATIOS[ratio], "Split": split, **metrics,
        }
        records.append(record)
        return record

    for ratio, (features, labels, _) in smote_datasets.items():
        for name, model in model_factory().items():
            print(f"Training {name} with {ratio} SMOTE-NC minority share")
            model.fit(features, labels)
            if include_train:
                score(name, model, ratio, "Train (Augmented)", features, labels)
            val = score(name, model, ratio, "Val (Untouched)", X_val, y_val)
            if name not in selected or val["F1"] > selected[name][2]:
                selected[name] = model, ratio, val["F1"]

    summary = []
    for name, (model, ratio, val_f1) in selected.items():
        test = score(name, model, ratio, "Test (Untouched)", X_test, y_test)
        summary.append({
            "Model": name, "Strategy": "SMOTE-NC", "Validation F1": val_f1,
            "Test F1": test["F1"], "Test Average Precision": test["PR-AUC"],
            "Threshold": 0.5, "SMOTE Ratio": ratio,
        })

    return pd.DataFrame(records), pd.DataFrame(summary)


def perform_categorical_sanity_check(smote_datasets, output_dir):
    """
    For XGBoost at the 30% ratio dataset, conducts a plausibility check on synthetic samples:
    Compares min, max, mean, and unique domain of each categorical feature between
    real minority samples and synthetic minority samples.
    """
    df_30 = smote_datasets["30%"][2]
    
    real_minority = df_30[(df_30["label"] == 1) & (df_30["is_synthetic"] == False)]
    synth_minority = df_30[(df_30["label"] == 1) & (df_30["is_synthetic"] == True)]

    print(f"\n--- Task 4: Categorical Sanity Check on 30% SMOTE Dataset ---")
    print(f"Real minority count: {len(real_minority)}, Synthetic minority count: {len(synth_minority)}")

    sanity_records = []

    for col in CATEGORICAL_FEATURES:
        real_vals = real_minority[col].dropna()
        synth_vals = synth_minority[col].dropna()

        real_min = real_vals.min()
        real_max = real_vals.max()
        real_mean = real_vals.mean()
        real_uniques = set(real_vals.unique())

        synth_min = synth_vals.min()
        synth_max = synth_vals.max()
        synth_mean = synth_vals.mean()
        synth_uniques = set(synth_vals.unique())

        # Check if synthetic categories are a subset of known valid real categories
        in_domain = synth_uniques.issubset(real_uniques)
        
        # Check if integer values are preserved (no fraction values created for discrete IDs)
        is_integer_preserved = np.all(synth_vals == np.round(synth_vals))

        sanity_records.append({
            "Categorical Feature": col,
            "Real Min": real_min,
            "Real Max": real_max,
            "Real Mean": real_mean,
            "Real Unique Count": len(real_uniques),
            "Synthetic Min": synth_min,
            "Synthetic Max": synth_max,
            "Synthetic Mean": synth_mean,
            "Synthetic Unique Count": len(synth_uniques),
            "Synthetic Within Real Domain": in_domain,
            "Integer Preserved": is_integer_preserved
        })

    df_sanity = pd.DataFrame(sanity_records)
    sanity_path = os.path.join(output_dir, "categorical_plausibility_check.csv")
    df_sanity.to_csv(sanity_path, index=False)
    print(f"Saved categorical sanity check: {sanity_path}")
    return df_sanity


# ==============================================================================
# 6. PLOTTING & VISUALIZATION
# ==============================================================================
def generate_smote_plots(df_metrics, output_dir):
    """Plot validation F1 and the validation precision-recall trade-off."""
    val_df = df_metrics[df_metrics["Split"] == "Val (Untouched)"].copy()

    # --- Plot 1: Validation F1 vs SMOTE Ratio ---
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    models = ["XGBoost", "Gradient Boosting", "Random Forest", "Logistic Regression"]
    palette = {"XGBoost": "#1f77b4", "Gradient Boosting": "#2ca02c", "Random Forest": "#ff7f0e", "Logistic Regression": "#d62728"}

    for model_name in models:
        sub = val_df[val_df["Model"] == model_name]
        ax.plot(sub["SMOTE Ratio"], sub["F1"], marker='o', linewidth=2.5, markersize=8, label=model_name, color=palette[model_name])
        for _, row in sub.iterrows():
            ax.annotate(f"{row['F1']:.4f}", (row['SMOTE Ratio'], row['F1']), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=9)

    ax.set_title("SMOTE-NC Sensitivity: Validation F1-Score vs. Oversampling Ratio", pad=12, fontweight='bold')
    ax.set_xlabel("Target Minority Class Share in Training Data", labelpad=8)
    ax.set_ylabel("Validation F1-Score", labelpad=8)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(frameon=True, framealpha=0.95, loc='lower right')
    plt.tight_layout()
    plot1_path = os.path.join(output_dir, "smote_f1_vs_ratio.png")
    fig.savefig(plot1_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot: {plot1_path}")

    # --- Plot 2: Precision-Recall Trade-off across SMOTE Ratios ---
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    for model_name in models:
        sub = val_df[val_df["Model"] == model_name]
        ax.plot(sub["Recall"], sub["Precision"], marker='s', linewidth=2.0, markersize=8, label=model_name, color=palette[model_name])
        for _, row in sub.iterrows():
            ax.annotate(f"{row['SMOTE Ratio']}", (row['Recall'], row['Precision']), textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax.set_title("Validation Precision vs. Recall across SMOTE-NC Ratios (20%, 30%, 40%)", pad=12, fontweight='bold')
    ax.set_xlabel("Validation Recall (Proxy-Positive Class)", labelpad=8)
    ax.set_ylabel("Validation Precision (Proxy-Positive Class)", labelpad=8)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(frameon=True, framealpha=0.95, loc='lower left')
    plt.tight_layout()
    plot2_path = os.path.join(output_dir, "smote_pr_tradeoff_by_model.png")
    fig.savefig(plot2_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot: {plot2_path}")

def main():
    run_dir = run_parser("Run the four-model SMOTE-NC benchmark").parse_args().run_dir
    output_dir = run_dir / "smote"
    for subdir in ("data", "metrics", "plots"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, _ = load_and_split_data(run_dir=run_dir)
    datasets = generate_smote_datasets(X_train, y_train, output_dir / "data")
    metrics, summary = train_and_evaluate_smote_models(datasets, X_val, y_val, X_test, y_test)
    metrics.to_csv(output_dir / "metrics" / "task1_full_metrics.csv", index=False)
    summary.to_csv(output_dir / "metrics" / "strategy_metrics.csv", index=False)
    perform_categorical_sanity_check(datasets, output_dir / "metrics")
    generate_smote_plots(metrics, output_dir / "plots")


if __name__ == "__main__":
    main()
