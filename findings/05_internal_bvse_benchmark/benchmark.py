"""Fit classifiers and compare targets on one composition-disjoint split."""
import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "deps"))

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from pymatgen.core import Composition
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = HERE.parents[1]
REPO = ROOT if (ROOT / "datasets").is_dir() else ROOT / "git/novelelectrolyte"
DATA = REPO / "review_revision/data"
SOURCE = DATA / "final_8k_169_features.csv"
BARRIERS = DATA / "BVSE_stage3_020A.csv"
OUT = HERE / "results"
SEED = 42
THRESHOLDS = np.arange(1, 100) / 100
TARGETS = ("BVSE_3D", "distance_proxy")
CATEGORICAL = ["spacegroup_num", "crystal_system_int", "is_centrosymmetric"]
EXCLUDE = {"mv_id","Formula","crystal_system","estimated_barrier","min_distance","sigma_800K",
           "sigma_1200K","ratio"}
FAMILIES = {
    "LogisticRegression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=4, random_state=SEED),
    "GradientBoosting": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=SEED),
    "XGBoost": lambda: XGBClassifier(n_estimators=150, max_depth=4, learning_rate=.08, n_jobs=4, random_state=SEED),
}


def prepare():
    x = pd.read_csv(SOURCE).set_index("mv_id", verify_integrity=True)
    b = pd.read_csv(BARRIERS).set_index("mv_id", verify_integrity=True)
    assert set(x.index) == set(b.index) and len(x) == 8006
    assert np.allclose(x.estimated_barrier * x.min_distance, 1)
    b = b.loc[x.index]
    ok = b.status.eq("computed")
    energies = b.loc[ok, ["E_1D","E_2D","E_3D"]]
    assert ok.sum() == 7211 and energies.notna().all().all() and (energies >= 0).all().all()
    assert b.loc[~ok, ["E_1D","E_2D","E_3D"]].isna().all().all()
    manifest = b[["status","E_1D","E_2D","E_3D","error"]].copy()
    manifest["formula"] = x.Formula
    manifest["distance_proxy"] = (x.estimated_barrier < .40).astype(int)
    manifest.loc[ok, "BVSE_3D"] = (b.loc[ok,"E_3D"] < .40).astype(int)
    manifest["finite_3D"] = np.isfinite(b.E_3D)
    assert manifest.BVSE_3D.sum() == 368
    manifest.loc[ok,"composition_key"] = x.loc[ok, "Formula"].map(
        lambda f: Composition(f).reduced_composition.alphabetical_formula)
    valid = manifest.loc[ok]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    strata = valid.BVSE_3D * 2 + valid.distance_proxy
    for i, (_, fold) in enumerate(splitter.split(valid, strata.astype(int), valid.composition_key)):
        manifest.loc[valid.index[fold], "split"] = ("train","train","train","validation","test")[i]
    manifest.loc[~ok, "split"] = "excluded"
    groups = manifest.loc[ok].groupby("composition_key").split.nunique()
    assert groups.max() == 1
    manifest.to_csv(OUT / "material_manifest.csv")
    frames = [manifest.query("split == @split") for split in ("train","validation","test")]
    x = x.drop(columns=list(EXCLUDE & set(x.columns))).astype(float)
    assert np.isfinite(x.loc[ok]).all().all()
    train = x.loc[frames[0].index]
    corr = train.corr().abs()
    features = [c for c in CATEGORICAL if train[c].nunique() > 1]
    for c in train.columns:
        if c not in CATEGORICAL and train[c].nunique() > 1 and not (corr.loc[c, features] > .80).any():
            features.append(c)
    metadata = {
        "seed": SEED, "features": features, "excluded_source_columns": sorted(EXCLUDE),
        "source_sha256": {p.name: sha(p) for p in (SOURCE, BARRIERS)},
        "partitions": {m.split.iloc[0]: {"size": len(m), **{f"{k}_positive": int(m[k].sum()) for k in TARGETS}}
                       for m in frames},
        "versions": {p:version(p) for p in ("scikit-learn","imbalanced-learn","xgboost","numpy","pandas","pymatgen","joblib")},
    }
    (OUT/"run_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
    return [x.loc[m.index,features] for m in frames], frames


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def scores(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(F1=f1_score(y,pred,zero_division=0), precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0), average_precision=average_precision_score(y,p),
                ROC_AUC=roc_auc_score(y,p), TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))


def evaluate(y, probabilities, strategy, tune=True):
    thresholds = np.unique(np.append(THRESHOLDS, 0.5)) if tune else [0.5]
    at = max(thresholds,key=lambda t:(f1_score(y,probabilities>=t,zero_division=0),
                                      precision_score(y,probabilities>=t,zero_division=0),-abs(t-.5)))
    return {"strategy": strategy,"threshold": float(at), **scores(y,probabilities,at)}


def conventional(x, frames, output=OUT, targets=TARGETS):
    train,val,test=x
    validation,test_results,predictions,coeffs = [],[],[],[]
    for target in targets:
        y_train,y_val,y_test=[f[target].astype(int) for f in frames]
        choices={"Unweighted":(train,y_train,None),
                 "Class weighted":(train,y_train,compute_sample_weight("balanced",y_train))}
        for fraction in (.20,.30,.40):
            sampler = SMOTENC(categorical_features=[c for c in CATEGORICAL if c in train],
                              sampling_strategy=fraction/(1-fraction),random_state=SEED)
            sm_x,sm_y=sampler.fit_resample(train,y_train)
            choices[f"SMOTE-NC {fraction:.0%}"]=(sm_x,sm_y,None)
        for name, factory in FAMILIES.items():
            candidates=[]
            for strategy,(fit_x,fit_y,weights) in choices.items():
                model=factory()
                kwargs={}
                if weights is not None:
                    kwargs={"logisticregression__sample_weight" if name=="LogisticRegression" else "sample_weight": weights}
                model.fit(fit_x,fit_y,**kwargs)
                probability=model.predict_proba(val)[:,1]
                for tune in (False,True):
                    row=evaluate(y_val,probability,strategy+(" + threshold tuning" if tune else ""),tune)
                    entry={"target":target,"model":name,**row}
                    validation.append(entry)
                    candidates.append((entry,model))
            winner, model = max(candidates,key=lambda c:(c[0]["F1"],c[0]["precision"],
                                                        c[0]["average_precision"],-abs(c[0]["threshold"]-.5)))
            p=model.predict_proba(test)[:,1]
            t=winner["threshold"]
            test_results.append({"target":target,"model":name,"strategy":winner["strategy"],"threshold":t,
                                 "validation_F1":winner["F1"],**scores(y_test,p,t)})
            predictions.extend(pd.DataFrame({"mv_id":test.index,"target":target,"model":name,
                                             "label":y_test.to_numpy(),"probability":p,"prediction":(p>=t).astype(int)}).to_dict("records"))
            path=output/"models"/f"{target}_{name}.joblib"
            joblib.dump({"model":model,"features":list(train.columns),"threshold":t,
                         "strategy":winner["strategy"],"label":target},path,compress=3)
            if name=="LogisticRegression":
                beta=model.named_steps["logisticregression"].coef_[0]
                coeffs.extend({"target":target,"feature":f,"coefficient_per_scaled_unit":v,
                               "abs_coefficient":abs(v)} for f,v in zip(train.columns,beta))
            print(target,name,winner["strategy"],f"test F1={test_results[-1]['F1']:.4f}",flush=True)
    pd.DataFrame(validation).to_csv(output/"validation_strategies.csv",index=False)
    pd.DataFrame(test_results).to_csv(output/"test_summary.csv",index=False)
    pd.DataFrame(predictions).to_csv(output/"test_predictions.csv",index=False)
    pd.DataFrame(coeffs).sort_values(["target","abs_coefficient"],ascending=[True,False]).to_csv(
        output/"logistic_coefficients.csv",index=False)


def tabpfn_run(x, frames, batch_rows):
    """Run local inference with the entire composition-disjoint training partition."""
    import torch
    from tabpfn import TabPFNClassifier
    torch.set_num_threads(4)
    checkpoint=HERE/"tabpfn-v2-classifier-v2_default.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    train,val,test=x
    target="BVSE_3D"
    labels=[f[target].astype(int) for f in frames]
    model=TabPFNClassifier(model_path=checkpoint,n_estimators=1,device="cpu",random_state=SEED,
                           fit_mode="fit_preprocessors", memory_saving_mode=True,
                           inference_config={"SUBSAMPLE_SAMPLES": None})
    model.fit(train,labels[0])
    def predict_in_batches(features):
        if not batch_rows:
            return model.predict_proba(features)[:,1]
        probabilities = []
        for start in range(0, len(features), batch_rows):
            probabilities.append(model.predict_proba(features.iloc[start:start+batch_rows])[:,1])
            print(f"Scored {min(start+batch_rows,len(features))}/{len(features)} rows",flush=True)
        return np.concatenate(probabilities)

    print(f"TabPFN context fitted with all {len(train)} training rows. Scoring validation.",flush=True)
    v=predict_in_batches(val)
    choice=evaluate(labels[1],v,"Full training context + threshold tuning")
    print("TabPFN validation scored, scoring held-out test",flush=True)
    p=predict_in_batches(test)
    t=choice["threshold"]
    name = "TabPFN-v2"
    pd.Series(train.index,name="mv_id").to_csv(OUT/"tabpfn_context_ids.csv",index=False)
    pd.DataFrame({"mv_id":val.index,"label":labels[1].to_numpy(),"probability":v}).to_csv(
        OUT/"tabpfn_validation_predictions.csv",index=False)
    pd.DataFrame({"mv_id":test.index,"target":target,"model":name,
                  "label":labels[2].to_numpy(),"probability":p,"prediction":(p>=t).astype(int)}).to_csv(
        OUT/"tabpfn_test_predictions.csv",index=False)
    result={"target":target,"model":name,"strategy":choice["strategy"],
            "threshold":t,"validation_F1":choice["F1"],**scores(labels[2],p,t)}
    pd.DataFrame([result]).to_csv(OUT/"tabpfn_test_summary.csv",index=False)
    (OUT/"tabpfn_metadata.json").write_text(json.dumps({"version":version("tabpfn"),"context_rows":len(train),
        "context_positives":int(labels[0].sum()),"device":"cpu","estimators":1,"batch_rows":batch_rows,
        "row_subsampling":False,"validation_rows":len(val),"test_rows":len(test),
        "checkpoint_sha256":sha(checkpoint),"validation":choice},indent=2),encoding="utf8")
    print(result,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabpfn",action="store_true")
    parser.add_argument("--batch-rows",type=int,default=0,help="TabPFN prediction chunk size; zero uses each partition in one call")
    args=parser.parse_args()
    if args.batch_rows < 0:
        parser.error("--batch-rows must be nonnegative")
    (OUT/"models").mkdir(parents=True,exist_ok=True)
    x,frames=prepare()
    print((OUT/"run_metadata.json").read_text(encoding="utf8"),flush=True)
    if args.tabpfn: tabpfn_run(x,frames,args.batch_rows)
    else: conventional(x,frames)


if __name__=="__main__":
    main()

