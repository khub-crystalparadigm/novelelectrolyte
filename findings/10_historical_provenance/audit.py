"""Replay the archived conventional classifiers and audit shortlist provenance."""

import ast
import contextlib
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
REPO = ROOT if (ROOT / "datasets").is_dir() else ROOT / "git/novelelectrolyte"
IMBALANCE = REPO / 'class imbalance'
SEED = 42


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matches_initial_commit(path):
    git_path = path.relative_to(REPO).as_posix()
    archived = subprocess.check_output(['git', '-C', str(REPO), 'show', f'68d6041:{git_path}'])
    return path.read_bytes().replace(b'\r\n', b'\n') == archived.replace(b'\r\n', b'\n')


def metrics(target, probabilities, threshold):
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    return {
        'accuracy': accuracy_score(target, predicted),
        'precision': precision_score(target, predicted, zero_division=0),
        'recall': recall_score(target, predicted, zero_division=0),
        'f1': f1_score(target, predicted, zero_division=0),
        'average_precision': average_precision_score(target, probabilities),
        'roc_auc': roc_auc_score(target, probabilities),
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
    }


def fit(model_name, features, labels, weighted=False):
    class_weight = 'balanced' if weighted else None
    params = {'random_state': SEED, 'n_estimators': 100}
    fit_params = {}
    match model_name:
        case 'XGBoost':
            weight = float((labels == 0).sum() / (labels == 1).sum()) if weighted else 1
            model = xgboost.XGBClassifier(
                **params, learning_rate=0.1, max_depth=5, eval_metric='logloss',
                n_jobs=4, scale_pos_weight=weight,
            )
        case 'Random Forest':
            model = RandomForestClassifier(**params, max_depth=10, n_jobs=4, class_weight=class_weight)
        case 'Gradient Boosting':
            model = GradientBoostingClassifier(**params, learning_rate=0.1, max_depth=4)
            if weighted:
                fit_params['sample_weight'] = compute_sample_weight('balanced', labels)
        case 'Logistic Regression':
            model = make_pipeline(StandardScaler(), LogisticRegression(
                random_state=SEED, max_iter=1000, class_weight=class_weight,
            ))
        case _:
            raise ValueError(model_name)
    return model.fit(features, labels, **fit_params)


def validation_threshold(target, probabilities):
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)

    def score_at(threshold):
        predicted = probabilities >= threshold
        return (f1_score(target, predicted), precision_score(target, predicted, zero_division=0))

    return max(thresholds, key=score_at)


def audit_tabpfn_fallback(validation_labels, test_labels):
    source = subprocess.check_output([
        'git', '-C', str(REPO), 'show', '68d6041:class imbalance/code/tabpfn_pipeline.py',
    ]).decode('utf-8')
    # Use only the reviewed probability generator and disable the cloud branch.
    generator = next(node for node in ast.parse(source).body
                     if isinstance(node, ast.FunctionDef) and node.name == 'get_tabpfn_predictions')
    namespace = {'np': np, 'TABPFN_INSTALLED': False, 'RANDOM_STATE': SEED}
    exec(compile(ast.Module(body=[generator], type_ignores=[]), '<historical-tabpfn>', 'exec'), namespace)
    with contextlib.redirect_stdout(io.StringIO()):
        val_prob, test_prob, live = namespace[generator.name](
            None, None, None, validation_labels, None, test_labels,
        )
    assert not live
    threshold = validation_threshold(validation_labels, val_prob)
    outcome = metrics(test_labels, test_prob, threshold)
    default = metrics(test_labels, test_prob, 0.5)
    observed = {
        'Optimal Threshold (Val)': threshold,
        'Val F1 at tau*': f1_score(validation_labels, val_prob >= threshold),
        'Test Precision (tau=0.5)': default['precision'],
        'Test Recall (tau=0.5)': default['recall'],
        'Test F1 (tau=0.5)': default['f1'],
        'Test Confusion Matrix (tau=0.5)': str([[int(default['tn']), int(default['fp'])],
                                               [int(default['fn']), int(default['tp'])]]),
        'Test Precision (tau*)': outcome['precision'], 'Test Recall (tau*)': outcome['recall'],
        'Test F1 (tau*)': outcome['f1'],
        'Test Confusion Matrix (tau*)': str([[int(outcome['tn']), int(outcome['fp'])],
                                            [int(outcome['fn']), int(outcome['tp'])]]),
        'Test ROC-AUC': outcome['roc_auc'], 'Test PR-AUC': outcome['average_precision'],
    }
    archived = pd.read_csv(IMBALANCE / 'metrics' / 'tabpfn_threshold_tuning_results.csv').iloc[0]
    checks = pd.DataFrame([
        {'metric': key, 'archived': archived[key], 'fallback': val,
         'matches': val == archived[key] if isinstance(val, str) else np.isclose(val, archived[key], atol=1e-12, rtol=0)}
        for key, val in observed.items()
    ])
    checks.to_csv(OUTPUT / 'tabpfn_fallback_check.csv', index=False)
    return {'metrics_matching_fallback': int(checks['matches'].sum()), 'total_compared': len(checks)}


def replay(training):
    cols = training.columns.drop(['mv_id', 'Formula', 'label'])
    x = training[cols]
    y = training['label']
    assert x.shape == (8006, 44) and x.notna().all().all()
    train, holdout = train_test_split(x.index, test_size=0.30, stratify=y, random_state=SEED)
    val, test = train_test_split(holdout, test_size=0.50, stratify=y.loc[holdout], random_state=SEED)
    split = pd.concat([training.loc[indices, ['mv_id', 'label']].assign(split=name)
                       for name, indices in [('train', train), ('validation', val), ('test', test)]])
    split.to_csv(OUTPUT / 'historical_split.csv', index=False)

    weighting = pd.read_csv(IMBALANCE / 'metrics' / 'class_weighting_train_val_test_full.csv')
    weighting = weighting.loc[weighting['Split'].eq('Test')].set_index('Model')
    tuned = pd.read_csv(IMBALANCE / 'metrics' / 'threshold_tuning_results.csv').set_index('Base Model')
    smote = pd.read_csv(IMBALANCE / 'metrics' / 'smote_4models_train_val_test.csv')
    smote = smote.loc[smote['Split'].eq('Test (Untouched)')].set_index(['Model', 'SMOTE Ratio'])
    augments = {}
    aug_counts = {}
    for fraction in [20, 30, 40]:
        rows = pd.read_csv(IMBALANCE / 'data' / f'train_smote_ratio{fraction}.csv')
        originals = rows.loc[~rows['is_synthetic'].astype(bool)]
        np.testing.assert_array_equal(originals['label'], y.loc[train])
        np.testing.assert_allclose(originals[cols].astype(float), x.loc[train].astype(float), rtol=1e-12)
        augments[fraction] = rows
        aug_counts[str(fraction)] = int(len(rows) - len(originals))

    records = []

    def add(model, name, strategy, threshold, reference, ref_threshold=0.5):
        val_probs = model.predict_proba(x.loc[val])[:, 1]
        test_probs = model.predict_proba(x.loc[test])[:, 1]
        score = metrics(y.loc[test], test_probs, threshold)
        records.append({
            'model': name, 'strategy': strategy, 'threshold': threshold,
            'validation_f1': f1_score(y.loc[val], val_probs >= threshold),
            **score, 'archive_threshold': ref_threshold,
            **{f'archive_{key}': value for key, value in reference.items()},
            'f1_delta': score['f1'] - reference['f1'],
        })

    def full_reference(row):
        return {
            'f1': row['F1'], 'precision': row['Precision'], 'recall': row['Recall'],
            'accuracy': row['Accuracy'], 'average_precision': row['PR-AUC'], 'roc_auc': row['ROC-AUC'],
        }

    for name in tuned.index:
        print(f'Replaying {name}', flush=True)
        unweighted = fit(name, x.loc[train], y.loc[train])
        add(unweighted, name, 'unweighted', 0.5, full_reference(weighting.loc[f'{name} (Unweighted)']))
        weighted = fit(name, x.loc[train], y.loc[train], weighted=True)
        add(weighted, name, 'weighted', 0.5, full_reference(weighting.loc[f'{name} (Weighted)']))
        val_probs = weighted.predict_proba(x.loc[val])[:, 1]
        threshold = validation_threshold(y.loc[val], val_probs)
        ref = tuned.loc[name]
        add(weighted, name, 'weighted, validation-tuned threshold', threshold, {
            'f1': ref['Test F1 (tau*)'], 'precision': ref['Test Precision (tau*)'],
            'recall': ref['Test Recall (tau*)'],
        }, ref['Optimal Threshold (Val)'])
        for fraction, rows in augments.items():
            model = fit(name, rows[cols], rows['label'])
            add(model, name, f'SMOTE-NC {fraction}%', 0.5, full_reference(smote.loc[(name, f'{fraction}%')]))

    results = pd.DataFrame(records)
    results.to_csv(OUTPUT / 'historical_replay.csv', index=False)
    return {
        'feature_count': len(cols), 'scikit_learn': sklearn.__version__, 'xgboost': xgboost.__version__,
        'split_counts': split.groupby('split')['label'].agg(['size', 'sum']).to_dict('index'),
        'synthetic_rows': aug_counts, 'exact_test_f1_reproductions': int(np.isclose(results['f1_delta'], 0).sum()),
        'total_test_f1_comparisons': len(results), 'largest_absolute_test_f1_delta': results['f1_delta'].abs().max(),
        'exact_threshold_reproductions': int(np.isclose(results['threshold'], results['archive_threshold']).sum()),
        'historical_tabpfn_threshold_table_fallback_check': audit_tabpfn_fallback(y.loc[val], y.loc[test]),
    }


def provenance(training):
    data = REPO / 'datasets'
    stage3_path = data / 'STAGE-3(8006).csv'
    train_path = REPO / 'tabpfn' / 'training_dataset.csv'
    stage3 = pd.read_csv(stage3_path).set_index('mv_id', verify_integrity=True)
    stage4_ids = set(pd.read_csv(data / 'STAGE-4(572).csv')['mv_id'])
    stage7 = pd.read_csv(data / 'STAGE-7(346).csv').set_index('mv_id', verify_integrity=True)
    archived_labels = training.set_index('mv_id', verify_integrity=True)['label']
    distance_labels = (stage3['min_distance'].rdiv(1) < 0.40).astype(int)
    pd.testing.assert_series_equal(archived_labels.sort_index(), distance_labels.sort_index(), check_names=False)
    assert set(archived_labels.loc[archived_labels.eq(1)].index) == stage4_ids

    fine = pd.read_csv(ROOT / 'findings/02_results/bvlain_shortlist_fine.csv').set_index('mv_id')
    grid = pd.read_csv(ROOT / 'findings/03_supplementary/BVSE_stage3_020A.csv').set_index('mv_id')
    transport = pd.read_csv(ROOT / 'findings/02_results/candidate_transport_checks.csv').set_index('mv_id')
    cif_ids = {path.stem for path in (data / 'top_15_cif').glob('*.cif')}
    assert cif_ids == set(transport.index) == set(fine.index)
    shortlist = stage7[['formula', 'min_distance', 'estimated_barrier']].copy()
    shortlist['historical_300K_screening_rank'] = shortlist['estimated_barrier'].rank(method='min')
    shortlist['original_shortlist'] = shortlist.index.isin(cif_ids)
    shortlist = shortlist.join(grid[['status', 'E_3D']].add_prefix('grid_020A_'))
    finite = shortlist['grid_020A_status'].eq('computed') & np.isfinite(shortlist['grid_020A_E_3D'])
    shortlist['grid_020A_3D_rank'] = shortlist.loc[finite, 'grid_020A_E_3D'].rank(method='min')
    # Record ties as a common rank. Do not pick an arbitrary member if there is a tie at 15.
    shortlist = shortlist.join(fine[['E_1D', 'E_2D', 'E_3D']].add_prefix('grid_010A_'))
    shortlist['paired_md_fit'] = transport['md_quality'].eq('RELIABLE').reindex(shortlist.index, fill_value=False)
    shortlist.sort_values('historical_300K_screening_rank').to_csv(OUTPUT / 'shortlist_provenance.csv')
    historical_ranked = set(shortlist.loc[shortlist['historical_300K_screening_rank'].le(15)].index)
    computed_ranked = set(shortlist.loc[shortlist['grid_020A_3D_rank'].le(15)].index)

    fits = pd.read_csv(ROOT / 'findings/02_results/drive_md_refits/manuscript_fit_comparison.csv')
    fits = fits.loc[fits['source'].eq('trajectory_all_origins')].set_index('mv_id', verify_integrity=True)
    accepted = transport.loc[fits.index, ['formula', 'md_sigma_S_cm', 'paper_sigma_300K_S_cm']].join(
        fits[['start_ps', 'end_ps', 'R2', 'D_cm2_s', 'sigma_mS_cm', 'matches_reported_fit']]
    ).join(fine[['E_1D', 'E_2D', 'E_3D']])
    assert len(accepted) == 6 and accepted['matches_reported_fit'].all()
    assert set(accepted.index) == set(shortlist.index[shortlist['paired_md_fit']])
    accepted.sort_values('sigma_mS_cm', ascending=False).to_csv(OUTPUT / 'accepted_md_comparison.csv')

    passed = grid['status'].eq('computed')
    barrier_labels = grid['E_3D'].lt(0.40)
    counts = pd.crosstab(archived_labels, barrier_labels.where(passed, 'failed')).to_dict()
    return {
        'archive_current_identical_to_initial_commit_after_line_ending_normalization': {
            path.relative_to(REPO).as_posix(): matches_initial_commit(path) for path in (train_path, stage3_path)
        },
        'stage3_matches_original_bvse_named_upload': sha256(stage3_path) == sha256(ROOT / 'additional data/uploads/bvse 8k.csv'),
        'archive_sha256': {'training_dataset': sha256(train_path), 'stage3': sha256(stage3_path)},
        'archive_label_matches': int(len(archived_labels)), 'archive_positive': int(archived_labels.sum()),
        'max_abs_reciprocal_error_inverse_A': (stage3['estimated_barrier'] - 1 / stage3['min_distance']).abs().max(),
        'stratified_label_counts': {str(key): val for key, val in counts.items()},
        'cif_distance_max_abs_error_A': (transport['cif_shortest_Li_Br_A'] - transport['stored_min_distance_A']).abs().max(),
        'stage7_rows': len(stage7), 'original_cif_shortlist_count': len(cif_ids),
        'original_cifs_in_15_lowest_reciprocal_ranks': len(cif_ids & historical_ranked),
        'additional_ids_in_15_lowest_reciprocal_ranks': sorted(historical_ranked - cif_ids),
        'original_cifs_outside_15_lowest_reciprocal_ranks': sorted(cif_ids - historical_ranked),
        'stage7_rankable_finite_3D_barriers': int(finite.sum()),
        'count_of_top_15_grid_ranks': len(computed_ranked),
        'original_cifs_in_15_lowest_computed_3D_ranks': sorted(cif_ids & computed_ranked),
        'shortlist_fine_3D_barriers_below_0.40_eV': int(fine['E_3D'].lt(0.40).sum()),
        'md_accepted_conductivity_range_S_per_cm': [float(accepted['md_sigma_S_cm'].min()), float(accepted['md_sigma_S_cm'].max())],
    }


if __name__ == '__main__':
    training = pd.read_csv(REPO / 'tabpfn/training_dataset.csv')
    report = {'provenance': provenance(training)}
    report['historical_replay'] = replay(training)
    (OUTPUT / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
