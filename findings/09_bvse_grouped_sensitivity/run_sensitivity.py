"""Compare targets with five rotating composition-grouped folds and paired TabPFN."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "05_internal_bvse_benchmark"
OUT = HERE / "results"
sys.path.insert(0, str(BASE))

from benchmark import CATEGORICAL, EXCLUDE, SEED, SOURCE, TARGETS, conventional, evaluate, scores, sha
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def data():
    full = pd.read_csv(SOURCE).set_index("mv_id", verify_integrity=True)
    manifest = pd.read_csv(BASE / "results/material_manifest.csv").set_index("mv_id", verify_integrity=True)
    assert set(full.index) == set(manifest.index)
    manifest = manifest.query("status == 'computed'").copy()
    assert len(manifest) == 7211 and manifest[list(TARGETS)].notna().all().all()
    return full.loc[manifest.index], manifest


def select_features(train):
    corr = train.corr().abs()
    levels = train.nunique()
    features = [c for c in CATEGORICAL if levels[c] > 1]
    for name in train:
        if name not in CATEGORICAL and levels[name] > 1 and not (corr.loc[name, features] > .80).any():
            features.append(name)
    assert any(c in features for c in CATEGORICAL)
    return features


def cross_validation(full, manifest):
    matrix = full.drop(columns=list(EXCLUDE & set(full.columns))).astype(float)
    assert np.isfinite(matrix).all().all()
    # The same folds serve both targets, stratified on their joint assignment.
    strata = (manifest.BVSE_3D * 2 + manifest.distance_proxy).astype(int)
    cv = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    folds = [manifest.index[pos] for _,pos in cv.split(matrix,strata,manifest.composition_key)]
    fold_map = pd.concat([pd.Series(i+1,index=ids) for i,ids in enumerate(folds)])
    assert fold_map.index.is_unique and set(fold_map.index) == set(manifest.index)
    assert manifest.assign(outer_fold=fold_map).groupby("composition_key").outer_fold.nunique().max()==1
    manifest[["composition_key",*TARGETS]].assign(outer_fold=fold_map).to_csv(OUT/"outer_fold_assignments.csv")
    all_rows, all_predictions = [], []
    for i in range(5):
        val_i = (i+1)%5
        train_ids = pd.Index([mid for j,fold in enumerate(folds) if j not in (i,val_i) for mid in fold])
        index = [train_ids,folds[val_i],folds[i]]
        frames = [manifest.loc[ids] for ids in index]
        assert all(f[list(TARGETS)].nunique().eq(2).all() for f in frames)
        group_sets = [set(f.composition_key) for f in frames]
        assert not any(group_sets[j]&group_sets[k] for j in range(3) for k in range(j+1,3))
        features = select_features(matrix.loc[train_ids])
        path = OUT/f"fold_{i+1}"
        (path/"models").mkdir(parents=True, exist_ok=True)
        part = {"features":features,"test_fold":i+1,"validation_fold":val_i+1,
                "rows":{name:len(frame) for name,frame in zip(("train","validation","test"),frames)}}
        (path/"metadata.json").write_text(json.dumps(part,indent=2),encoding="utf8")
        print(f"Fold {i+1}: {part['rows']}, {len(features)} training-selected features",flush=True)
        conventional([matrix.loc[ids,features] for ids in index],frames,output=path)
        all_rows.append(pd.read_csv(path/"test_summary.csv").assign(fold=i+1,test_rows=len(frames[2]),
                test_prevalence_BVSE=float(frames[2].BVSE_3D.mean()),
                test_prevalence_geometric=float(frames[2].distance_proxy.mean())))
        all_predictions.append(pd.read_csv(path/"test_predictions.csv").assign(fold=i+1))
    table = pd.concat(all_rows,ignore_index=True)
    predictions = pd.concat(all_predictions,ignore_index=True)
    for (target,model), group in predictions.groupby(["target","model"]):
        assert group.mv_id.is_unique and set(group.mv_id)==set(manifest.index)
        np.testing.assert_array_equal(group.label,manifest.loc[group.mv_id,target])
    table.to_csv(OUT/"fold_test_metrics.csv",index=False)
    predictions.to_csv(OUT/"out_of_fold_predictions.csv",index=False)
    metrics = ["F1","average_precision","precision","recall","ROC_AUC"]
    aggregates=table.groupby(["model","target"])[metrics].agg(["mean","std","min","max"])
    aggregates.columns = [f"{metric}_{stat}" for metric,stat in aggregates.columns]
    aggregates.reset_index().to_csv(OUT/"five_fold_summary.csv",index=False)
    wide=table.pivot(index=["model","fold"],columns="target",values=["F1","average_precision"])
    deltas=pd.DataFrame({f"{m}_old_minus_BVSE":wide[m]["distance_proxy"]-wide[m]["BVSE_3D"]
                         for m in ("F1","average_precision")}).reset_index()
    deltas.to_csv(OUT/"paired_fold_differences.csv",index=False)
    print(aggregates[["F1_mean","F1_std","average_precision_mean"]].round(3).to_string(),flush=True)


def matched_tabpfn(full, manifest, threads):
    from tabpfn import TabPFNClassifier
    import torch

    torch.set_num_threads(threads)
    old = BASE/"results"
    config=json.loads((old/"run_metadata.json").read_text(encoding="utf8"))
    current=pd.read_csv(old/"tabpfn_test_summary.csv")
    current_predictions=pd.read_csv(old/"tabpfn_test_predictions.csv").set_index("mv_id",verify_integrity=True)
    frames=[manifest.query("split == @split") for split in ("train","validation","test")]
    train,val,test=[full.loc[f.index,config["features"]].astype(float) for f in frames]
    assert list(train.index)==list(pd.read_csv(old/"tabpfn_context_ids.csv").mv_id)
    assert set(test.index)==set(current_predictions.index)
    checkpoint=BASE/"tabpfn-v2-classifier-v2_default.ckpt"
    expected=json.loads((old/"tabpfn_metadata.json").read_text(encoding="utf8"))
    assert expected["context_rows"]==len(train) and expected["checkpoint_sha256"]==sha(checkpoint)
    m=TabPFNClassifier(model_path=checkpoint,n_estimators=1,device="cpu",random_state=SEED,
                        fit_mode="fit_preprocessors",memory_saving_mode=True,
                        inference_config={"SUBSAMPLE_SAMPLES":None})
    m.fit(train,frames[0].distance_proxy.astype(int))
    print(f"TabPFN paired run: {len(train)} training, {len(val)} validation, {len(test)} test rows.",flush=True)
    probability=m.predict_proba(pd.concat([val,test]))[:,1]
    v,p=probability[:len(val)],probability[len(val):]
    choice=evaluate(frames[1].distance_proxy.astype(int),v,"Full context, validation cutoff")
    threshold=choice["threshold"]
    y=frames[2].distance_proxy.astype(int)
    record={"target":"distance_proxy","model":"TabPFN-v2","strategy":choice["strategy"],
            "threshold":threshold,"validation_F1":choice["F1"],**scores(y,p,threshold)}
    pd.concat([pd.DataFrame([record]),current],ignore_index=True).to_csv(OUT/"tabpfn_matched_target_metrics.csv",index=False)
    pd.DataFrame({"mv_id":test.index,"label":y.to_numpy(),"probability":p,
                  "prediction":(p>=threshold).astype(int)}).to_csv(OUT/"tabpfn_geometric_test_predictions.csv",index=False)
    pd.DataFrame({"mv_id":val.index,"label":frames[1].distance_proxy.to_numpy(),
                  "probability":v}).to_csv(OUT/"tabpfn_geometric_validation_predictions.csv",index=False)
    (OUT/"tabpfn_matched_metadata.json").write_text(json.dumps({
        "train":len(train),"validation":len(val),"test":len(test),"features":len(train.columns),
        "same_train_IDs_in_order":True,"same_test_IDs":True,"checkpoint_sha256":sha(checkpoint),
        "estimators":1,"local_cpu_threads":threads},indent=2),encoding="utf8")
    print(record,flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("folds","tabpfn"))
    parser.add_argument("--threads",type=int,default=6)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    full,manifest=data()
    if args.mode=="folds":
        cross_validation(full,manifest)
    else:
        matched_tabpfn(full,manifest,args.threads)


if __name__=="__main__":
    main()

