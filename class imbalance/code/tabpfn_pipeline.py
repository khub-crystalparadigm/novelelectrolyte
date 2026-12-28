"""Benchmark TabPFN using genuine cloud predictions on the shared split."""

import json
import os
from importlib.metadata import version

import pandas as pd

from benchmark_data import RANDOM_STATE, load_and_split_data, run_parser
from smote_sensitivity_pipeline import generate_smote_datasets, train_and_evaluate_smote_models
from standard_models_pipeline import tune_decision_thresholds


def make_classifier(model_path):
    if not os.environ.get("TABPFN_TOKEN", "").strip():
        raise RuntimeError("Set TABPFN_TOKEN to run TabPFN cloud inference.")
    if not model_path:
        raise ValueError("Specify a TabPFN model path to identify the checkpoint used for this run.")

    from tabpfn_client import TabPFNClassifier

    return TabPFNClassifier(model_path=model_path, random_state=RANDOM_STATE)


def comparison_rows(tuned):
    result = tuned.iloc[0]
    return pd.DataFrame([
        {
            "Model": "TabPFN", "Strategy": "Unweighted",
            "Validation F1": result["Val F1 at tau=0.5"],
            "Test F1": result["Test F1 (tau=0.5)"],
            "Test Average Precision": result["Test Average Precision"],
            "Threshold": 0.5,
        },
        {
            "Model": "TabPFN", "Strategy": "Threshold tuning",
            "Validation F1": result["Val F1 at tau*"],
            "Test F1": result["Test F1 (tau*)"],
            "Test Average Precision": result["Test Average Precision"],
            "Threshold": result["Optimal Threshold (Val)"],
        },
    ])


def main():
    parser = run_parser("Run the TabPFN cloud benchmark")
    parser.add_argument("--model-path", default=os.environ.get("TABPFN_MODEL_PATH"))
    args = parser.parse_args()
    model = make_classifier(args.model_path)

    X_train, X_val, X_test, y_train, y_val, y_test, _ = load_and_split_data(run_dir=args.run_dir)
    output_dir = args.run_dir / "tabpfn"
    output_dir.mkdir(parents=True, exist_ok=True)

    model.fit(X_train, y_train)
    tuned, _ = tune_decision_thresholds(
        {"TabPFN (Unweighted)": model}, X_val, y_val, X_test, y_test, output_dir=output_dir
    )
    datasets = generate_smote_datasets(X_train, y_train)
    metrics, smote_summary = train_and_evaluate_smote_models(
        datasets, X_val, y_val, X_test, y_test,
        model_factory=lambda: {"TabPFN": make_classifier(args.model_path)},
        include_train=False,
    )

    tuned.to_csv(output_dir / "task_a_tabpfn_threshold_tuning.csv", index=False)
    metrics.to_csv(output_dir / "task_b_tabpfn_smote_metrics.csv", index=False)
    pd.concat([comparison_rows(tuned), smote_summary], ignore_index=True).to_csv(
        output_dir / "strategy_metrics.csv", index=False
    )
    (output_dir / "model.json").write_text(
        json.dumps({"model_path": args.model_path, "tabpfn_client": version("tabpfn-client")}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
