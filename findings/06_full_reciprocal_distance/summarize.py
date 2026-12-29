"""Check full-data coverage, replay model files, and produce separate task summaries."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"05_internal_bvse_benchmark"))

from benchmark import SOURCE, scores
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, precision_recall_curve, r2_score

R = HERE/"results"
FIG = HERE/"figures"
FIG.mkdir(exist_ok=True)
m = pd.read_csv(R/"material_manifest.csv").set_index("mv_id",verify_integrity=True)
counts = json.loads((R/"manifest_summary.json").read_text(encoding="utf8"))
table = pd.read_csv(SOURCE).set_index("mv_id",verify_integrity=True)
t = m.query("split == 'test'")
v = m.query("split == 'validation'")
assert len(m) == 8006 and m.distance_proxy.sum() == 572
assert m.groupby("composition").split.nunique().max() == 1
assert len(m.query("BVSE_status != 'computed'")) == 795

class_scores = pd.read_csv(R/"test_summary.csv")
class_predictions = pd.read_csv(R/"test_predictions.csv")
reg_scores = pd.read_csv(R/"regression_test_summary.csv")
reg_predictions = pd.read_csv(R/"regression_predictions.csv")
tabs = {kind: (R/f"{kind}_tabpfn_test.csv").exists() for kind in ("classification","regression")}
if tabs["classification"]:
    class_scores = pd.concat([class_scores, pd.read_csv(R/"classification_tabpfn_test.csv")],ignore_index=True)
    class_predictions = pd.concat([class_predictions,pd.read_csv(R/"classification_tabpfn_predictions.csv")],ignore_index=True)
if tabs["regression"]:
    reg_scores = pd.concat([reg_scores,pd.read_csv(R/"regression_tabpfn_test.csv")],ignore_index=True)
    reg_predictions = pd.concat([reg_predictions,pd.read_csv(R/"regression_tabpfn_predictions.csv")],ignore_index=True)
for kind, done in tabs.items():
    if done:
        saved = json.loads((R/f"{kind}_tabpfn_run.json").read_text(encoding="utf8"))
        assert saved["training_rows"]==4_806 and saved["validation_rows"]==len(v) and saved["test_rows"]==len(t)
        assert saved["row_subsampling"] is False

prior = pd.read_csv(HERE.parent/"05_internal_bvse_benchmark/results/material_manifest.csv").set_index("mv_id")
shared = prior.query("split == 'test'")
assert set(shared.index) <= set(t.index)
matched = []
for rec in class_scores.itertuples():
    p = class_predictions.query("model == @rec.model").set_index("mv_id",verify_integrity=True)
    assert set(p.index)==set(t.index)
    np.testing.assert_array_equal(p.label,t.loc[p.index,"distance_proxy"])
    np.testing.assert_allclose(rec.F1,f1_score(p.label,p.prediction))
    np.testing.assert_allclose(rec.average_precision,average_precision_score(p.label,p.probability))
    pp = p.loc[shared.index,"probability"]
    matched.append({"model":rec.model,"threshold":rec.threshold,"n_test":len(pp),
                    **scores(shared.distance_proxy,pp,rec.threshold)})
for rec in reg_scores.itertuples():
    subset=reg_predictions.query("model == @rec.model")
    for split, frame in [("validation",v),("test",t)]:
        g=subset[subset.split==split].set_index("mv_id",verify_integrity=True)
        assert set(g.index)==set(frame.index)
        np.testing.assert_allclose(g.reference_A_inv,frame.loc[g.index,"reciprocal_distance_A_inv"])
        if split=="test":
            np.testing.assert_allclose(rec.MAE_A_inv,mean_absolute_error(g.reference_A_inv,g.predicted_A_inv))
            np.testing.assert_allclose(rec.R2,r2_score(g.reference_A_inv,g.predicted_A_inv))
class_scores.sort_values("F1",ascending=False).to_csv(R/"all_classification_metrics.csv",index=False)
reg_scores.sort_values("MAE_A_inv").to_csv(R/"all_regression_metrics.csv",index=False)
pd.DataFrame(matched).to_csv(R/"classification_on_original_1442_ids.csv",index=False)
class_predictions.to_csv(R/"all_classification_test_predictions.csv",index=False)
reg_predictions.to_csv(R/"all_regression_held_out_predictions.csv",index=False)

all_rows = m[["Formula","reciprocal_distance_A_inv","distance_proxy","split","BVSE_status"]].copy()
for path in sorted((R/"models").glob("*.joblib")):
    model = joblib.load(path)
    x = table.loc[all_rows.index,model["features"]].astype(float)
    if path.stem.startswith("reg_"):
        val = model["model"].predict(x)
        name = path.stem.removeprefix("reg_")
        known = reg_predictions.query("model == @name and split == 'test'").set_index("mv_id")
        np.testing.assert_allclose(pd.Series(val,index=x.index).loc[known.index],known.predicted_A_inv,rtol=1e-7,atol=1e-8)
        all_rows[f"{name}_predicted_A_inv"]=val
    else:
        val = model["model"].predict_proba(x)[:,1]
        name = path.stem.removeprefix("distance_proxy_")
        known = class_predictions.query("model == @name").set_index("mv_id")
        np.testing.assert_allclose(pd.Series(val,index=x.index).loc[known.index],known.probability,rtol=1e-7,atol=1e-8)
        all_rows[f"{name}_positive_probability"]=val
        all_rows[f"{name}_thresholded_class"]=(val>=model["threshold"]).astype(int)
all_rows.to_csv(R/"all_8006_conventional_model_outputs.csv")

fig,ax=plt.subplots(figsize=(7.5,4.6))
for name,g in class_predictions.groupby("model"):
    pr,re,_=precision_recall_curve(g.label,g.probability)
    ax.plot(re,pr,label=name)
ax.axhline(t.distance_proxy.mean(),color="0.6",ls="--",label="Test prevalence")
ax.set(xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.02),title="Distance-defined class on the held-out set")
ax.legend(fontsize=8)
fig.tight_layout()
for ext in ("png","pdf"):
    fig.savefig(FIG/f"classification_precision_recall.{ext}",dpi=200)
plt.close(fig)

winner=reg_scores.sort_values("MAE_A_inv").iloc[0]["model"]
selected=reg_predictions.query("split == 'test' and model == @winner")
fig,ax=plt.subplots(figsize=(6,5.1))
ax.scatter(selected.reference_A_inv,selected.predicted_A_inv,s=10,alpha=.5,edgecolors="none")
lo=float(min(selected.reference_A_inv.min(),selected.predicted_A_inv.min()))
hi=float(max(selected.reference_A_inv.max(),selected.predicted_A_inv.max()))
ax.plot([lo,hi],[lo,hi],color="0.45",ls="--")
ax.set(xlabel="Calculated reciprocal distance (Å⁻¹)",ylabel="Predicted reciprocal distance (Å⁻¹)",
       title=f"{winner}: held-out numeric predictions")
fig.tight_layout()
for ext in ("png","pdf"):
    fig.savefig(FIG/f"reciprocal_distance_predicted_vs_observed.{ext}",dpi=200)
plt.close(fig)

summary = [
    "# Full reciprocal-distance benchmark",
    "",
    "Internal analysis saved in the connected research folder.",
    "",
    f"All {len(m):,} structures have a valid reciprocal-distance target, including {counts['additional_rows']} rows with failed BVSE calculations. The original field matches the direct calculation 1/min_distance to a maximum absolute difference of {counts['max_abs_difference_from_archived_reciprocal']:.3g} Å⁻¹. The original strict cutoff selects 572 structures.",
    "",
    "Each reduced composition belongs to one partition. The 7,211 earlier split assignments were preserved, and the 795 added structures were assigned by composition. The run uses the same 64 descriptors, without the reciprocal distance, minimum distance, or derived conductivity fields as inputs. The final split is 4,806 training, 1,600 validation and 1,600 held-out test structures.",
    "",
    "## Original binary class, 1/min_distance < 0.40 Å⁻¹",
    "",
    "| Model | Test F1 | Precision | Recall | Average precision |",
    "| --- | ---: | ---: | ---: | ---: |",
]
summary.extend(f"| {r.model} | {r.F1:.3f} | {r.precision:.3f} | {r.recall:.3f} | {r.average_precision:.3f} |"
               for r in class_scores.sort_values("F1",ascending=False).itertuples())
summary.extend(["","## Direct numeric target, 1/min_distance in Å⁻¹","",
                "| Model | Test MAE (Å⁻¹) | RMSE (Å⁻¹) | R² |",
                "| --- | ---: | ---: | ---: |"])
summary.extend(f"| {r.model} | {r.MAE_A_inv:.4f} | {r.RMSE_A_inv:.4f} | {r.R2:.3f} |"
               for r in reg_scores.sort_values("MAE_A_inv").itertuples())
summary.extend(["",
    "Logistic regression estimates a class probability. Linear and ridge regression are the corresponding numeric baselines. Both TabPFN tasks use one locally loaded v2 checkpoint and the complete training context.",
    "",
    "The two tasks measure recovery of a geometric quantity computed from a stored interatomic distance. They do not establish a migration energy or conductivity. Use the composition-matched 7,211-row benchmark for a controlled comparison of distance and BVSE targets. The 8,006-row extension adds coverage to the distance benchmark.",
    "",
    "See [saved results](results/) and [figures](figures/). The shared 1,442-ID report keeps a link to the previous evaluation cohort, with models trained for the enlarged dataset.",
])
if not all(tabs.values()):
    summary.append("TabPFN rows appear only after the corresponding full-context run completes.")
(HERE/"Summary.md").write_text("\n".join(summary)+"\n",encoding="utf8")
(R/"verification.json").write_text(json.dumps({"source_rows":len(m),"binary_positives":int(m.distance_proxy.sum()),
   "held_out_rows":len(t),"all_rows_conventional_scores_verified":True,"group_overlap":False,
   "classification_models":len(class_scores),"numeric_models":len(reg_scores),"tabpfn_completed":tabs},indent=2),encoding="utf8")
print((HERE/"Summary.md").read_text(encoding="utf8"))

