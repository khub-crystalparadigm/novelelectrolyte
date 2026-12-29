"""Reconstruct archived descriptor filtering and audit recorded SMOTE-NC choices."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
REPO = ROOT if (ROOT / "datasets").is_dir() else ROOT / "git/novelelectrolyte"
FULL = REPO / "review_revision/data/final_8k_169_features.csv"
HISTORICAL = REPO / "tabpfn/training_dataset.csv"
SMOTE = REPO / "class imbalance/metrics/smote_4models_train_val_test.csv"
EXCLUDED = ["Formula", "crystal_system", "estimated_barrier", "min_distance",
            "sigma_800K", "sigma_1200K", "ratio"]


def upper_triangle(correlation, names, threshold):
    # An earlier column can trigger a drop even if it is dropped itself.
    return [name for i,name in enumerate(names) if not (correlation.loc[name,names[:i]]>threshold).any()]


def greedy(correlation, names, threshold):
    kept = []
    for name in names:
        if not (correlation.loc[name, kept] > threshold).any():
            kept.append(name)
    return kept


def main():
    raw = pd.read_csv(FULL).set_index("mv_id",verify_integrity=True)
    archive = pd.read_csv(HISTORICAL).set_index("mv_id",verify_integrity=True)
    saved = list(archive.columns.drop(["Formula","label"]))
    assert len(saved) == 44 and len(raw) == 8006 and set(archive.index) == set(raw.index)
    pd.testing.assert_series_equal(raw.loc[archive.index,"Formula"],archive.Formula)
    delta = float((raw.loc[archive.index,saved].astype(float)-archive[saved].astype(float)).abs().max().max())
    assert delta <= 1e-12
    candidates = raw.drop(columns=EXCLUDED).astype(float)
    subsets = {"All 8,006 rows":archive.index}
    for holdout in (.30,.40):
        train, _ = train_test_split(archive.index, test_size=holdout, random_state=42, stratify=archive.label)
        subsets[f"Historical {1-holdout:.0%} training reconstruction"] = train
    grouped = pd.read_csv(ROOT/"findings/05_internal_bvse_benchmark/results/material_manifest.csv")
    subsets["New composition-grouped training"] = pd.Index(grouped.loc[grouped.split=="train","mv_id"])
    trials, masks, ranges = [],{},[]
    for subset, ids in subsets.items():
        x = candidates.loc[ids]
        nonconstant = [c for c in x if x[c].nunique() > 1]
        corr = x[nonconstant].corr().abs()
        source_order = list(corr.columns)
        for order_name, cols in [("source",source_order),("reverse",source_order[::-1]),("alphabetical",sorted(source_order))]:
            for method in ("Upper triangle", "Greedy survivor only"):
                for threshold in (.65,.70,.75,.80,.85,.90,.95):
                    keep = (upper_triangle if method == "Upper triangle" else greedy)(corr,cols,threshold)
                    trials.append({"row_subset":subset,"rows":len(ids),"order":order_name,
                                   "method":method,"absolute_Pearson_cutoff":threshold,"retained":len(keep),
                                   "archived_overlap":len(set(keep)&set(saved)),
                                   "extra_columns":" | ".join(c for c in keep if c not in saved),
                                   "missing_archived_columns":" | ".join(c for c in saved if c not in keep),
                                   "exact_set":set(keep)==set(saved),"exact_order":keep==saved})
        masks[subset] = upper_triangle(corr,source_order,.75)
        maxima = {name:float(corr.loc[name,source_order[:i]].max()) if i else 0.0
                  for i,name in enumerate(source_order)}
        low = max(maxima[name] for name in saved) if set(saved) <= set(maxima) else None
        high = min(maxima[name] for name in source_order if name not in saved)
        ranges.append({"row_subset":subset,"min_cutoff_inclusive":low,"max_cutoff_exclusive":high,
                       "exact_archived_list_possible_at_any_cutoff":low is not None and low<high})
        if subset=="All 8,006 rows":
            full_corr = corr
            max_earlier = maxima
            full_nonconstant = set(nonconstant)
    assert masks["All 8,006 rows"] == saved
    assert len(masks["Historical 70% training reconstruction"]) == len(masks["Historical 60% training reconstruction"]) == 46
    per_column=[]
    previous=[]
    for c in raw.columns:
        if c in EXCLUDED:
            per_column.append({"column":c,"status":"Identifier, redundant text field or target-derived output"})
        elif c not in full_nonconstant:
            per_column.append({"column":c,"status":"Zero variance"})
        else:
            peer = full_corr.loc[c,previous].idxmax() if previous else ""
            status = "Retained" if c in saved else "Pearson pruning"
            per_column.append({"column":c,"status":status,"strongest_earlier_column":peer,
                               "earlier_column_also_retained":peer in saved if peer else None,
                               "max_absolute_pearson":max_earlier[c]})
            previous.append(c)
    pd.DataFrame([{"column":"mv_id","status":"Identifier"},*per_column]).to_csv(OUT/"feature_fate_169_columns.csv",index=False)
    pd.DataFrame(trials).to_csv(OUT/"correlation_sensitivity.csv",index=False)
    pd.DataFrame(ranges).to_csv(OUT/"exact_match_cutoff_intervals.csv",index=False)
    metric = pd.read_csv(SMOTE)
    assert len(metric) == 36
    pivot = metric.pivot(index=["Model","SMOTE Ratio","Sampling Strategy"],columns="Split",values="F1").reset_index()
    pivot.to_csv(OUT/"historical_smote_f1.csv",index=False)
    winners = {split:pivot.loc[pivot.groupby("Model")[split].idxmax(),["Model","SMOTE Ratio"]].set_index("Model")["SMOTE Ratio"].to_dict()
               for split in ("Val (Untouched)","Test (Untouched)")}
    assert set(winners["Val (Untouched)"].values()) == set(winners["Test (Untouched)"].values()) == {"20%"}
    counts = []
    for share in (20,30,40):
        aug = pd.read_csv(REPO/f"class imbalance/data/train_smote_ratio{share}.csv")
        counts.append({"nominal_minority_share_pct":share,"training_rows":len(aug),
                       "positives":int(aug.label.sum()),"synthetic_rows":int(aug.is_synthetic.sum())})
    pd.DataFrame(counts).to_csv(OUT/"historical_smote_training_counts.csv",index=False)
    info = {"rows":len(raw),"source_columns_including_id":len(raw.columns)+1,
            "removed_from_candidate_matrix":1+len(EXCLUDED),
            "numeric_candidate_columns":len(candidates.columns),
            "constant_columns":len(candidates.columns)-len(full_nonconstant),
            "nonconstant_numeric_columns":len(full_nonconstant),
            "dropped_by_correlation":len(full_nonconstant)-len(saved),
            "retained_exact_original_order":len(saved),
            "max_abs_value_difference":delta,
            "largest_abs_correlation_between_two_retained":float(full_corr.loc[saved,saved].mask(np.eye(len(saved),dtype=bool)).max().max()),
            "reconstructions":{s:{"retained":len(cols),"extra":[c for c in cols if c not in saved],
                                  "missing":[c for c in saved if c not in cols]}
                               for s,cols in masks.items()},
            "trial_count":len(trials),"smote_winners":winners}
    (OUT/"audit_result.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()

