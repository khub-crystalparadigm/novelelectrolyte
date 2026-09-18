import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['figure.titlesize'] = 15

# 1. Load data
df4 = pd.read_csv('smote_sensitivity_check/metrics/task1_full_metrics.csv')
test_df4 = df4[df4['Split'] == 'Test (Untouched)'][['Model', 'SMOTE Ratio', 'F1', 'Precision', 'Recall', 'Accuracy', 'ROC-AUC', 'PR-AUC']].copy()

df_tab = pd.read_csv('tabpfn_results/metrics/task_b_tabpfn_smote_metrics.csv')
test_tab = df_tab[['Model', 'SMOTE Ratio', 'F1', 'Precision', 'Recall', 'Accuracy', 'ROC-AUC', 'PR-AUC']].copy()

df_all = pd.concat([test_tab, test_df4], ignore_index=True)

# 2. Setup Figure
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)

models_order = ["TabPFN", "XGBoost", "Gradient Boosting", "Random Forest", "Logistic Regression"]
palette = {
    "TabPFN": "#7b1fa2",           # Rich Purple / Violet
    "XGBoost": "#1f77b4",          # Deep Blue
    "Gradient Boosting": "#2ca02c",# Green
    "Random Forest": "#ff7f0e",    # Warm Orange
    "Logistic Regression": "#d62728"# Crimson Red
}
markers = {
    "TabPFN": "D",
    "XGBoost": "s",
    "Gradient Boosting": "^",
    "Random Forest": "o",
    "Logistic Regression": "v"
}

# Fine-tuned text offsets to avoid collisions
text_offsets = {
    ("TabPFN", "20%"): (0, 9),
    ("TabPFN", "30%"): (0, 9),
    ("TabPFN", "40%"): (0, 9),
    ("XGBoost", "20%"): (0, 9),
    ("XGBoost", "30%"): (0, 9),
    ("XGBoost", "40%"): (0, 9),
    ("Gradient Boosting", "20%"): (0, -14),
    ("Gradient Boosting", "30%"): (0, -14),
    ("Gradient Boosting", "40%"): (0, -14),
    ("Random Forest", "20%"): (0, 9),
    ("Random Forest", "30%"): (0, -14),
    ("Random Forest", "40%"): (0, 9),
    ("Logistic Regression", "20%"): (0, -14),
    ("Logistic Regression", "30%"): (0, 9),
    ("Logistic Regression", "40%"): (0, -14),
}

ratios = ["20%", "30%", "40%"]

for model_name in models_order:
    sub = df_all[df_all["Model"] == model_name].copy()
    # Ensure correct order
    sub['SMOTE Ratio'] = pd.Categorical(sub['SMOTE Ratio'], categories=ratios, ordered=True)
    sub = sub.sort_values('SMOTE Ratio')
    
    ax.plot(
        sub["SMOTE Ratio"], 
        sub["F1"], 
        marker=markers[model_name], 
        linewidth=2.4, 
        markersize=8.5, 
        label=model_name, 
        color=palette[model_name],
        alpha=0.95
    )
    
    for _, row in sub.iterrows():
        ratio = row['SMOTE Ratio']
        val = row['F1']
        offset = text_offsets.get((model_name, ratio), (0, 8))
        va_align = 'bottom' if offset[1] > 0 else 'top'
        ax.annotate(
            f"{val:.4f}", 
            (ratio, val), 
            textcoords="offset points", 
            xytext=offset, 
            ha='center', 
            va=va_align,
            fontsize=8.5,
            fontweight='bold' if model_name == 'TabPFN' else 'normal',
            color=palette[model_name]
        )

ax.set_title("SMOTE-NC Sensitivity: Test F1-Score vs. Oversampling Ratio (All 5 Models)", pad=14, fontweight='bold')
ax.set_xlabel("Target Minority Class Share in Training Data", labelpad=10, fontweight='bold')
ax.set_ylabel("Test F1-Score (Fast Conductor $E_a < 0.4\\text{ eV}$)", labelpad=10, fontweight='bold')
ax.set_ylim(0.795, 0.935)
ax.grid(True, linestyle='--', alpha=0.55)

# Subtitle / note
ax.text(0.02, 0.04, "Evaluated on untouched held-out test partition (N=1,201, 86 fast conductors)", 
        transform=ax.transAxes, fontsize=9, fontstyle='italic', color='#555555',
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="#cccccc"))

ax.legend(frameon=True, framealpha=0.95, facecolor='white', edgecolor='#cccccc', loc='upper right', fontsize=10)
plt.tight_layout()

# Save output to multiple locations
output_paths = [
    "smote_f1_vs_ratio_5models.png",
    "smote_sensitivity_check/plots/smote_f1_vs_ratio_5models.png",
    "tabpfn_results/plots/smote_f1_vs_ratio_5models.png",
    r"C:\Users\sahasra\.gemini\antigravity-ide\brain\84248169-97aa-46d9-98ba-3cb663c5f4ef\smote_f1_vs_ratio_5models.png"
]

for p in output_paths:
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    fig.savefig(p, bbox_inches='tight', dpi=300)
    print(f"Saved: {p}")

plt.close(fig)
