import pandas as pd
import matplotlib.pyplot as plt

from benchmark_data import run_parser
from smote_sensitivity_pipeline import SMOTE_RATIOS


def plot_smote_validation(df_all, output_path):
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

    ratios = list(SMOTE_RATIOS)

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

    ax.set_title("SMOTE-NC Sensitivity: Validation F1-Score vs. Oversampling Ratio (All 5 Models)", pad=14, fontweight='bold')
    ax.set_xlabel("Target Minority Class Share in Training Data", labelpad=10, fontweight='bold')
    ax.set_ylabel("Validation F1-Score (Fast Conductor $E_a < 0.4\\text{ eV}$)", labelpad=10, fontweight='bold')
    ax.margins(y=0.15)
    ax.grid(True, linestyle='--', alpha=0.55)

    # Subtitle / note
    ax.text(0.02, 0.04, "Ratios selected on the shared validation partition",
            transform=ax.transAxes, fontsize=9, fontstyle='italic', color='#555555',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="#cccccc"))

    ax.legend(frameon=True, framealpha=0.95, facecolor='white', edgecolor='#cccccc', loc='upper right', fontsize=10)
    plt.tight_layout()

    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    run_dir = run_parser("Generate the comparison table and Figure 6").parse_args().run_dir
    validation_metrics = pd.concat([
        pd.read_csv(run_dir / "smote" / "metrics" / "task1_full_metrics.csv"),
        pd.read_csv(run_dir / "tabpfn" / "task_b_tabpfn_smote_metrics.csv"),
    ], ignore_index=True)
    validation_metrics = validation_metrics[validation_metrics["Split"] == "Val (Untouched)"]
    expected = pd.MultiIndex.from_product([
        ["TabPFN", "XGBoost", "Gradient Boosting", "Random Forest", "Logistic Regression"],
        SMOTE_RATIOS,
    ])
    observed = pd.MultiIndex.from_frame(validation_metrics[["Model", "SMOTE Ratio"]])
    if observed.has_duplicates or set(observed) != set(expected):
        raise ValueError("Expected one validation result per model and SMOTE-NC ratio.")

    comparison = pd.concat([
        pd.read_csv(run_dir / "standard" / "strategy_metrics.csv"),
        pd.read_csv(run_dir / "smote" / "metrics" / "strategy_metrics.csv"),
        pd.read_csv(run_dir / "tabpfn" / "strategy_metrics.csv"),
    ], ignore_index=True)
    comparison["Selected by validation F1"] = False
    selected = comparison.groupby("Model")["Validation F1"].idxmax()
    comparison.loc[selected, "Selected by validation F1"] = True
    comparison.to_csv(run_dir / "final_comparison_report.csv", index=False)
    plot_smote_validation(validation_metrics, run_dir / "smote_f1_vs_ratio_5models.png")


if __name__ == "__main__":
    main()
