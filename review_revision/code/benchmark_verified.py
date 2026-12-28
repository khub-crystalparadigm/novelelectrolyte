"""Run the replacement benchmark when the complete descriptor matrix and energy labels are supplied."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

from imblearn.over_sampling import SMOTENC
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, precision_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from audit_data import REPO

sys.path.insert(0, str(REPO / "class imbalance/code"))
import smote_sensitivity_pipeline as smote
import standard_models_pipeline as standard
from tabpfn_pipeline import make_classifier


def split(data, seed, grouped):
    indices, labels = data.index, data["label"]
    if grouped:
        groups = data["Formula"].map(lambda f: Composition(f).reduced_composition.alphabetical_formula)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [indices[test] for _, test in cv.split(indices.to_numpy().reshape(-1, 1), labels, groups)]
        train = folds[0].append(folds[1:3])
        validation, test = folds[3:]
        group_sets = [set(groups.loc[frame]) for frame in (train, validation, test)]
        if any(left & right for i, left in enumerate(group_sets) for right in group_sets[i+1:]):
            raise RuntimeError("Composition groups overlap in the generated partitions.")
        return train, validation, test
    train, remainder = train_test_split(indices, test_size=0.40, stratify=labels, random_state=seed)
    validation, test = train_test_split(
        remainder, test_size=0.50, stratify=labels.loc[remainder], random_state=seed
    )
    return train, validation, test


def select_features(train, features, policy):
    """Drop constant and correlated descriptors using only training rows."""
    candidates = [column for column in features if column not in policy["exclude"]]
    numeric = train[candidates]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Training descriptors must be numeric and finite. Document an imputation policy first.")
    variable = numeric.columns[numeric.nunique() > 1]
    correlation = numeric[variable].corr().abs()
    kept = []
    for column in variable:
        if not (correlation.loc[column, kept] > 0.75).any():
            kept.append(column)
    categories = [name for name in policy["categorical"] if name in kept]
    if not categories or len(categories) == len(kept):
        raise ValueError("SMOTE-NC requires retained categorical and continuous descriptors.")
    return kept, categories


def choose_threshold(score, labels):
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    return float(max(thresholds, key=lambda cutoff: (
        f1_score(labels, score >= cutoff, zero_division=0),
        precision_score(labels, score >= cutoff, zero_division=0),
    )))


def one_run(data, feature_names, policy, seed, grouped, args):
    tag = f"{'grouped' if grouped else 'stratified'}-{seed}"
    run_dir = args.output / tag
    run_dir.mkdir(parents=True, exist_ok=False)
    subsets = split(data, seed, grouped)
    train, val, test = [data.loc[ids] for ids in subsets]
    if any(group.label.nunique() != 2 for group in (train, val, test)):
        raise ValueError(f"All partitions require both classes. Inspect {tag}.")
    features, categorical = select_features(train, feature_names, policy)
    x_train, x_val, x_test = [group[features] for group in (train, val, test)]
    if not all(np.isfinite(frame.to_numpy(dtype=float)).all() for frame in (x_val, x_test)):
        raise ValueError("Validation and test descriptors must be numeric and finite.")
    manifest = pd.concat([pd.DataFrame({"mv_id": ids, "split": label}) for ids, label in
                          zip(subsets, ("train", "validation", "test"))])
    manifest.to_csv(run_dir / "split_manifest.csv", index=False)
    (run_dir / "features.json").write_text(
        json.dumps({"selected": features, "categorical": categorical, "seed": seed,
                    "grouped": grouped, "tabpfn_model": args.model_path}, indent=2), encoding="utf-8"
    )
    standard.RANDOM_STATE = smote.RANDOM_STATE = seed
    saved = []
    chosen = {}

    def evaluate(model_name, model, method, probabilities, threshold):
        validation_f1 = f1_score(val.label, probabilities >= threshold, zero_division=0)
        saved.append({"Model": model_name, "Strategy": method, "Threshold": threshold,
                      "Validation F1": validation_f1})
        if model_name not in chosen or validation_f1 > chosen[model_name][2]:
            chosen[model_name] = model, threshold, validation_f1, method

    models = standard.build_and_train_models(x_train, train.label)
    tabpfn = make_classifier(args.model_path).set_params(random_state=seed)
    models["TabPFN (Unweighted)"] = tabpfn.fit(x_train, train.label)
    for name, model in models.items():
        model_name, variant = name.removesuffix(")").rsplit(" (", 1)
        scores = model.predict_proba(x_val)[:, 1]
        evaluate(model_name, model, variant, scores, 0.5)
        if variant == "Weighted" or model_name == "TabPFN":
            label = "Weighting + threshold tuning" if variant == "Weighted" else "Threshold tuning"
            evaluate(model_name, model, label, scores, choose_threshold(scores, val.label))

    for ratio, strategy in smote.SMOTE_RATIOS.items():
        resampler = SMOTENC(categorical_features=categorical, sampling_strategy=strategy, random_state=seed)
        x_resampled, y_resampled = resampler.fit_resample(x_train, train.label)
        models = smote.get_base_models()
        models["TabPFN"] = make_classifier(args.model_path).set_params(random_state=seed)
        for name, model in models.items():
            model.fit(x_resampled, y_resampled)
            evaluate(name, model, f"SMOTE-NC {ratio}", model.predict_proba(x_val)[:, 1], 0.5)

    final = []
    test_predictions = pd.DataFrame({"mv_id": test.index, "label": test.label.to_numpy()})
    for name, (model, threshold, validation_f1, method) in chosen.items():
        probabilities = model.predict_proba(x_test)[:, 1]
        test_predictions[name] = probabilities
        metrics = standard.compute_metrics(test.label, probabilities >= threshold, probabilities)
        final.append({"Mode": "grouped" if grouped else "stratified", "Seed": seed, "Model": name,
                      "Strategy": method, "Threshold": threshold, "Validation F1": validation_f1, **metrics})
    pd.DataFrame(saved).to_csv(run_dir / "validation_scores.csv", index=False)
    pd.DataFrame(final).to_csv(run_dir / "selected_test_metrics.csv", index=False)
    test_predictions.to_csv(run_dir / "selected_test_predictions.csv", index=False)

    if args.importance_repeats and seed == 42 and not grouped:
        best_model, cutoff, *_ = chosen["TabPFN"]
        def f1_at_cutoff(estimator, features, labels):
            return f1_score(labels, estimator.predict_proba(features)[:, 1] >= cutoff, zero_division=0)
        importance = permutation_importance(best_model, x_val, val.label, scoring=f1_at_cutoff,
                                            n_repeats=args.importance_repeats, random_state=seed)
        ranked = pd.DataFrame({"Descriptor": features, "Mean validation F1 drop": importance.importances_mean,
                               "Repeat SD": importance.importances_std}).sort_values(
            "Mean validation F1 drop", ascending=False
        )
        ranked.to_csv(run_dir / "tabpfn_importance.csv", index=False)
        plot = ranked.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.4, 5), layout="constrained")
        ax.barh(plot.Descriptor, plot["Mean validation F1 drop"], xerr=plot["Repeat SD"], capsize=3)
        ax.set_xlabel("TabPFN validation F1 decrease after permutation")
        fig.savefig(run_dir / "figure7_tabpfn_importance.png", dpi=350)
        plt.close(fig)
    return final


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--barriers", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True, help="JSON containing explicit exclude and categorical lists")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", default=os.environ.get("TABPFN_MODEL_PATH"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3, 4])
    parser.add_argument("--importance-repeats", type=int, default=0)
    parser.add_argument("--grouped", action="store_true", help="Also run a composition-grouped split at seed 42")
    args = parser.parse_args()
    features = pd.read_csv(args.descriptors, dtype={"mv_id": str}).set_index("mv_id")
    barriers = pd.read_csv(args.barriers, dtype={"mv_id": str}).set_index("mv_id")
    if not features.index.is_unique or not barriers.index.is_unique or set(features.index) != set(barriers.index):
        parser.error("Require exactly one independently computed barrier for every descriptor row.")
    if "E_3D" not in barriers or not np.isfinite(barriers.E_3D).all():
        parser.error("Provide finite, verified 3D pathway barriers in column E_3D. Legacy distance tables are incompatible.")
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    feature_names = features.columns.drop(["Formula"]).to_list()
    require_exclusion = {"label", "estimated_barrier", "min_distance", "sigma_300K", "sigma_800K", "sigma_1200K", "E_3D"}
    if (require_exclusion & set(feature_names)) - set(policy["exclude"]):
        parser.error("Explicitly exclude all preexisting labels and named screening outputs in the policy.")
    make_classifier(args.model_path)
    data = features.assign(label=(barriers.E_3D < 0.40).astype(int))
    scores = []
    for seed in dict.fromkeys(args.seeds):
        scores.extend(one_run(data, feature_names, policy, seed, False, args))
    if args.grouped:
        scores.extend(one_run(data, feature_names, policy, 42, True, args))
    results = pd.DataFrame(scores)
    results.to_csv(args.output / "selected_strategies.csv", index=False)
    seeds = results[(results.Mode == "stratified") & results.Seed.between(0, 4)]
    if not seeds.empty:
        seeds.groupby("Model")[["F1", "Precision", "Recall", "PR-AUC"]].agg(["count", "mean", "std"]).to_csv(
            args.output / "seeds_0_4_summary.csv"
        )
    (args.output / "versions.json").write_text(json.dumps({
        name: version(name) for name in ("tabpfn-client", "scikit-learn", "xgboost", "imbalanced-learn")
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
