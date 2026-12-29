"""Benchmark the archived reciprocal-distance formula and binary cutoff on all Stage 3 rows."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent / "05_internal_bvse_benchmark"
OUT = HERE / "results"
sys.path.insert(0, str(BENCH_DIR))

from benchmark import (CATEGORICAL, EXCLUDE, SEED, SOURCE, conventional, evaluate, scores, sha)
import joblib
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

PARTITIONS = ("train", "validation", "test")
TARGET = "distance_proxy"


def prepare():
    x = pd.read_csv(SOURCE).set_index("mv_id", verify_integrity=True)
    original = pd.read_csv(BENCH_DIR/"results/material_manifest.csv").set_index("mv_id", verify_integrity=True)
    features = json.loads((BENCH_DIR/"results/run_metadata.json").read_text(encoding="utf8"))["features"]
    assert len(x) == 8006 and set(x.index) == set(original.index)
    assert not set(features) & EXCLUDE
    assert np.isfinite(x.min_distance).all() and (x.min_distance > 0).all()
    y = 1 / x.min_distance
    difference = float((y - x.estimated_barrier).abs().max())
    assert difference <= 1e-12
    m = pd.DataFrame({"Formula": x.Formula, "reciprocal_distance_A_inv": y,
                      TARGET: (y < .40).astype(int)})
    assert int(m[TARGET].sum()) == 572 and m[TARGET].equals(original.loc[x.index, TARGET])
    m["BVSE_status"] = original.status
    m["composition"] = x.Formula.map(lambda f: Composition(f).reduced_composition.alphabetical_formula)
    old_split = original.query("split != 'excluded'").split
    group_map = m.loc[old_split.index].assign(split=old_split).groupby("composition").split.first()
    m["split"] = m.composition.map(group_map)
    extra = m[m.split.isna()]
    if not extra.empty:
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        by_fold = ("train", "train", "train", "validation", "test")
        for i, (_, ix) in enumerate(folds.split(extra, extra[TARGET], extra.composition)):
            m.loc[extra.index[ix], "split"] = by_fold[i]
    assert m.split.notna().all() and m.groupby("composition").split.nunique().max() == 1
    assert m.loc[old_split.index, "split"].equals(old_split)
    x = x[features].astype(float)
    assert np.isfinite(x).all().all()
    frames = [m[m.split == part] for part in PARTITIONS]
    assert sum(len(f) for f in frames) == 8006
    m.to_csv(OUT/"material_manifest.csv")
    metadata = {"rows":len(m),"positive_rows":int(m[TARGET].sum()),"cutoff_A_inv":.40,
                "max_abs_difference_from_archived_reciprocal":difference,
                "earlier_partitions_preserved":len(old_split),"additional_rows":int(len(m)-len(old_split)),
                "features": features, "source_sha256":sha(SOURCE),
                "partitions":{p:{"rows":len(f),"positive":int(f[TARGET].sum())}
                              for p,f in zip(PARTITIONS,frames)}}
    (OUT/"manifest_summary.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
    print(json.dumps(metadata["partitions"]),flush=True)
    return [x.loc[f.index] for f in frames], frames


def regression_metrics(y, pred):
    return {"MAE_A_inv":mean_absolute_error(y,pred),
            "RMSE_A_inv":float(np.sqrt(mean_squared_error(y,pred))),"R2":r2_score(y,pred)}


def save_regression(model, selected, validation, test, frames, predictions):
    pred = []
    for split, frame, estimates in zip(("validation","test"),frames[1:],(validation,test)):
        data = pd.DataFrame({"mv_id":frame.index,"model":model,"split":split,
                             "reference_A_inv":frame.reciprocal_distance_A_inv.to_numpy(),
                             "predicted_A_inv":estimates})
        pred.append(data)
    predictions.extend(pd.concat(pred).to_dict("records"))
    y = frames[2].reciprocal_distance_A_inv
    return {"model":model,"strategy":selected,**regression_metrics(y,test),
            "F1_after_numeric_cutoff":f1_score(y<.40, np.asarray(test,dtype=float)<.40, zero_division=0)}


def run_regressors(x, frames):
    train,val,test = x
    train_y,val_y,_ = (f.reciprocal_distance_A_inv for f in frames)
    reg = {
        "Linear regression":{"OLS":make_pipeline(StandardScaler(),LinearRegression())},
        "Ridge regression":{f"alpha={a:g}":make_pipeline(StandardScaler(),Ridge(alpha=a)) for a in (.1,1,10,100)},
        "RandomForest":{"RF 200 trees":RandomForestRegressor(n_estimators=200,max_depth=12,n_jobs=4,random_state=SEED)},
        "GradientBoosting":{"GB 100 trees":GradientBoostingRegressor(n_estimators=100,max_depth=3,random_state=SEED)},
        "XGBoost":{"XGB 150 trees":XGBRegressor(n_estimators=150,max_depth=4,learning_rate=.08,n_jobs=4,random_state=SEED)},
    }
    summary,validation,predictions = [],[],[]
    for name,options in reg.items():
        results = []
        for variant,model in options.items():
            model.fit(train,train_y)
            v = model.predict(val)
            score = regression_metrics(val_y,v)
            validation.append({"model":name,"strategy":variant,**score})
            results.append((score["MAE_A_inv"],variant,model,v))
        _, strategy, model, v = min(results,key=lambda row:row[0])
        p = model.predict(test)
        summary.append(save_regression(name,strategy,v,p,frames,predictions))
        joblib.dump({"model":model,"features":list(train.columns)},OUT/"models"/f"reg_{name}.joblib",compress=3)
        print(name,summary[-1],flush=True)
    pd.DataFrame(summary).to_csv(OUT/"regression_test_summary.csv",index=False)
    pd.DataFrame(validation).to_csv(OUT/"regression_validation.csv",index=False)
    pd.DataFrame(predictions).to_csv(OUT/"regression_predictions.csv",index=False)


def run_tabpfn(x, frames, kind, threads):
    """Supply the entire training fold, then predict all unlabeled query rows."""
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    torch.set_num_threads(threads)
    train,val,test = x
    is_classifier = kind == "classification"
    cls = TabPFNClassifier if is_classifier else TabPFNRegressor
    checkpoint = BENCH_DIR / f"tabpfn-v2-{'classifier' if is_classifier else 'regressor'}-v2_default.ckpt"
    target = TARGET if is_classifier else "reciprocal_distance_A_inv"
    model = cls(model_path=checkpoint,n_estimators=1,device="cpu",random_state=SEED,
                fit_mode="fit_preprocessors",memory_saving_mode=True,
                inference_config={"SUBSAMPLE_SAMPLES":None})
    model.fit(train,frames[0][target])
    # V2 handles unlabeled queries independently. Batching validation and test in a
    # single call shares context attention, while only validation labels tune the threshold.
    query = pd.concat([val,test])
    print(f"TabPFN {kind}: all {len(train)} context rows, {len(query)} unlabeled queries",flush=True)
    p = model.predict_proba(query)[:,1] if is_classifier else model.predict(query)
    v, p = p[:len(val)], p[len(val):]
    if is_classifier:
        choice = evaluate(frames[1][TARGET],v,"Full training context + threshold tuning")
        threshold = choice["threshold"]
        rec = {"target":TARGET,"model":"TabPFN-v2","strategy":choice["strategy"],"threshold":threshold,
               "validation_F1":choice["F1"],**scores(frames[2][TARGET],p,threshold)}
        pd.DataFrame([rec]).to_csv(OUT/"classification_tabpfn_test.csv",index=False)
        pd.DataFrame({"mv_id":test.index,"target":TARGET,"model":"TabPFN-v2","label":frames[2][TARGET].to_numpy(),
                      "probability":p,"prediction":(p>=threshold).astype(int)}).to_csv(OUT/"classification_tabpfn_predictions.csv",index=False)
        pd.DataFrame({"mv_id":val.index,"label":frames[1][TARGET].to_numpy(),"probability":v}).to_csv(OUT/"classification_tabpfn_validation.csv",index=False)
    else:
        pred = []
        rec = save_regression("TabPFN-v2","Full training context",v,p,frames,pred)
        pd.DataFrame([rec]).to_csv(OUT/"regression_tabpfn_test.csv",index=False)
        pd.DataFrame(pred).to_csv(OUT/"regression_tabpfn_predictions.csv",index=False)
    (OUT/f"{kind}_tabpfn_run.json").write_text(json.dumps({
        "checkpoint_sha256":sha(checkpoint),"training_rows":len(train),"validation_rows":len(val),
        "test_rows":len(test),"row_subsampling":False,"local_cpu_threads":threads,"estimators":1
    },indent=2),encoding="utf8")
    print(rec,flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["conventional","classification","regression"])
    parser.add_argument("--threads",type=int,default=6)
    args = parser.parse_args()
    (OUT/"models").mkdir(parents=True,exist_ok=True)
    x,frames = prepare()
    if args.mode == "conventional":
        conventional(x,frames,output=OUT,targets=[TARGET])
        run_regressors(x,frames)
    else:
        run_tabpfn(x,frames,args.mode,args.threads)


if __name__ == "__main__":
    main()

