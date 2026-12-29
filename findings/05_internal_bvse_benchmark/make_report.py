"""Generate internal tables, figures and the highlighted Word addendum."""
from collections import Counter
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_COLOR_INDEX, WD_ALIGN_PARAGRAPH
from docx.shared import Inches,Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_curve

HERE=Path(__file__).resolve().parent
R=HERE/"results"
FIG=HERE/"figures"
FIG.mkdir(exist_ok=True)
ROOT=HERE.parents[1]
REPO = ROOT if (ROOT / "datasets").is_dir() else ROOT / "git/novelelectrolyte"
DATA = REPO / "review_revision/data"
m=pd.read_csv(R/"material_manifest.csv")
ok=m.query("status == 'computed'")
s=pd.read_csv(R/"test_summary.csv")
p=pd.read_csv(R/"test_predictions.csv")
has_tab=(R/"tabpfn_test_summary.csv").exists()
t=pd.read_csv(R/"tabpfn_test_summary.csv") if has_tab else None
tab_meta = json.loads((R/"tabpfn_metadata.json").read_text(encoding="utf8")) if has_tab else None
if has_tab:
    p=pd.concat([p,pd.read_csv(R/"tabpfn_test_predictions.csv")],ignore_index=True)
all_scores = pd.concat([s,t],ignore_index=True) if has_tab else s
all_scores.to_csv(R/"all_test_results.csv",index=False)
energy=s.query("target=='BVSE_3D'")
meta=json.loads((R/"run_metadata.json").read_text(encoding="utf8"))
for _, group in p.groupby(["target","model"]):
    assert set(group.mv_id)==set(m.query("split=='test'").mv_id) and group.mv_id.is_unique
for row in all_scores.itertuples():
    group=p[(p.target==row.target)&(p.model==row.model)]
    assert abs(f1_score(group.label,group.prediction)-row.F1)<1e-12
    assert abs(average_precision_score(group.label,group.probability)-row.average_precision)<1e-12

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
def save(fig,name):
    fig.tight_layout()
    for ext in ["png","pdf"]:
        fig.savefig(FIG/f"{name}.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)

def nice(name):
    return {"LogisticRegression":"Logistic regression","RandomForest":"Random forest",
            "GradientBoosting":"Gradient boosting","TabPFN-v2 (1,000-row context)":"TabPFN v2 (1,000 rows)"}.get(name,name)

fig,axs=plt.subplots(1,2,figsize=(10,4))
for name,g in p.query("target=='BVSE_3D'").groupby("model"):
    precision,recall,_=precision_recall_curve(g.label,g.probability)
    fpr,tpr,_=roc_curve(g.label,g.probability)
    axs[0].plot(recall,precision,label=nice(name))
    axs[1].plot(fpr,tpr,label=nice(name))
axs[0].axhline(73/1442,color="0.45",ls="--",lw=1,label="Test prevalence")
axs[1].plot([0,1],[0,1],color="0.45",ls="--",lw=1)
for ax,xlab,ylab in zip(axs,["Recall","False-positive rate"],["Precision","True-positive rate"]):
    ax.set(xlabel=xlab,ylabel=ylab,xlim=(0,1),ylim=(0,1.025)); ax.legend(fontsize=8)
save(fig,"01_bvse_precision_recall_and_roc")

fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,key,title in zip(axs,["F1","average_precision"],["Held-out F1","Held-out average precision"]):
    pivot=s.pivot(index="model",columns="target",values=key).rename(index=nice)
    pivot.rename(columns={"BVSE_3D":"3D BVSE target","distance_proxy":"Distance target"}).plot.barh(
        ax=ax,color=["#1b6c92","#e5a54f"],legend=False)
    ax.set(xlim=(0,1),title=title)
axs[1].legend(["3D BVSE target","Distance target"],loc="lower right",fontsize=8)
save(fig,"02_same_split_target_comparison")

fig,axs=plt.subplots(1,5 if has_tab else 4,figsize=(12,3))
for ax,r in zip(axs,(pd.concat([energy,t]) if has_tab else energy).itertuples()):
    a=np.array([[r.TN,r.FP],[r.FN,r.TP]])
    ax.imshow(np.log1p(a),cmap="Blues",vmin=0,vmax=np.log1p(1442))
    for i in range(2):
        for j in range(2): ax.text(j,i,a[i,j],ha="center",va="center",color="white" if a[i,j]>150 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xlabel="Prediction",title=nice(r.model).replace(" (1,000 rows)",""),ylabel="BVSE label")
save(fig,"03_bvse_confusion_matrices")

v=pd.read_csv(R/"validation_strategies.csv").query("target=='BVSE_3D'")
fig,ax=plt.subplots(figsize=(8,4))
for model,g in v[v.strategy.str.match(r"SMOTE-NC \d+%$")].groupby("model"):
    ax.plot([20,30,40],g.F1,"o-",label=nice(model))
ax.set(xlabel="SMOTE-NC minority share (%)",ylabel="Validation F1 at threshold 0.50",xticks=[20,30,40],ylim=(0,1))
ax.legend(fontsize=8)
save(fig,"04_smote_sensitivity")

coverage=[]
fig,ax=plt.subplots(figsize=(8,4))
for d,color in zip(["E_1D","E_2D","E_3D"],["#519872","#cf9743","#285987"]):
    a=ok[d]; finite=a[np.isfinite(a)]
    coverage.append([d,len(finite),int(np.isposinf(a).sum()),int((a<.40).sum()),int((a>=.40).sum())])
    ax.hist(finite,bins=np.linspace(0,5,51),histtype="step",linewidth=1.5,label=f"{d} ({len(finite):,} finite)",color=color)
ax.axvline(.4,ls="--",color="0.2",label="0.40 eV")
ax.set(xlabel="Percolation barrier (eV)",ylabel="Structures per bin")
ax.legend()
save(fig,"05_finite_barrier_distributions")
pd.DataFrame(coverage,columns=["dimension","finite","beyond_search_limit","below_0.40_eV",
                                "at_or_above_0.40_including_censored"]).to_csv(R/"barrier_dimensions.csv",index=False)

short=pd.read_csv(DATA/"bvlain_shortlist_fine.csv")
fits=pd.read_csv(DATA/"manuscript_fit_comparison.csv").query("source=='trajectory_all_origins'")
short=short.merge(m[["mv_id","formula","E_3D"]].rename(columns={"E_3D":"E_3D_coarse"}),on="mv_id")
short=short.merge(fits[["mv_id","sigma_mS_cm"]],on="mv_id",how="left")
short.to_csv(R/"shortlist_barrier_comparison.csv",index=False)
fig,ax=plt.subplots(figsize=(8,4.4))
for g in short.dropna(subset=["sigma_mS_cm"]).itertuples():
    ax.scatter(g.E_3D,g.sigma_mS_cm,color="#1b6c92")
    ax.annotate(g.formula,(g.E_3D,g.sigma_mS_cm),xytext=(6,2),textcoords="offset points",fontsize=8)
ax.set(xlabel="Fine-grid 3D barrier (eV)",ylabel="CHGNet MD conductivity at 300 K (mS/cm)",yscale="log",xlim=(.38,.60))
save(fig,"06_shortlist_bvse_vs_md")

beta=pd.read_csv(R/"logistic_coefficients.csv").query("target=='BVSE_3D'").head(12).iloc[::-1]
fig,ax=plt.subplots(figsize=(8,4.4))
ax.barh(beta.feature,beta.coefficient_per_scaled_unit,color=np.where(beta.coefficient_per_scaled_unit>0,"#1b6c92","#b36142"))
ax.axvline(0,color="black",lw=.7)
ax.set_xlabel("Logistic coefficient per scaled feature unit")
save(fig,"07_logistic_coefficients")

fail=m.query("status != 'computed'")
error_summary=Counter(fail.error.fillna("Unspecified"))
pd.DataFrame(error_summary.most_common(),columns=["error","count"]).to_csv(R/"failure_breakdown.csv",index=False)
cross=pd.crosstab(m.distance_proxy,np.where(m.status!="computed","Failed",
                       np.where(m.BVSE_3D==1,"Below 0.40 eV","At or above 0.40 eV")))
cross.to_csv(R/"distance_vs_bvse.csv")
test=m.query("split=='test'")
base_ap=float(test.BVSE_3D.mean())
direct_f1=f1_score(test.BVSE_3D,test.distance_proxy)
e=energy.sort_values("average_precision",ascending=False).iloc[0]

d=Document()
sec=d.sections[0]
sec.top_margin=sec.bottom_margin=Inches(.7)
sec.left_margin=sec.right_margin=Inches(.8)
for style in ("Normal","Title","Heading 1","Heading 2"):
    d.styles[style].font.name="Times New Roman"
d.styles["Normal"].font.size=Pt(11)
d.styles["Normal"].paragraph_format.space_after=Pt(5)
foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
foot.add_run("Internal research addendum   ")
field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),"PAGE");foot._p.append(field)
d.add_heading("Internal BVSE and classifier addendum",0)
d.add_paragraph("Materials manuscript 4789655. New results are marked in yellow.")
def highlight(text):
    d.add_paragraph().add_run(text).font.highlight_color=WD_COLOR_INDEX.YELLOW
def table(headers, records):
    w=d.add_table(rows=1,cols=len(headers));w.style="Table Grid"
    w.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for i,row in enumerate([headers,*records]):
        tr=w.rows[0] if i==0 else w.add_row()
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for c,val in zip(tr.cells,row):
            run=c.paragraphs[0].add_run(str(val));run.bold=(i==0);run.font.size=Pt(9)
            if i: run.font.highlight_color=WD_COLOR_INDEX.YELLOW
def figure(name, caption):
    d.add_picture(str(FIG/f"{name}.png"),width=Inches(6.1))
    d.paragraphs[-1].paragraph_format.keep_with_next = True
    d.add_paragraph(caption)

d.add_heading("What was run",1)
highlight("We trained logistic regression, random forest, gradient boosting and XGBoost on labels defined by a 3D BVlain barrier below 0.40 eV. We also reran all four on the original reciprocal-distance labels using the same materials, features and partitions. The published revision files and reviewer responses remain in the Final_Revision folder. This addendum records the exploratory runs in the local project.")
if has_tab:
    context_rows = tab_meta["context_rows"]
    if context_rows == meta["partitions"]["train"]["size"]:
        highlight(f"We ran TabPFN v2 locally with all {context_rows:,} training rows. It used one ensemble member, its original pretrained weights, and the same complete validation and test partitions as the conventional models.")
    else:
        highlight(f"The completed TabPFN v2 sensitivity run used a stratified {context_rows:,}-row context drawn from the training partition. It scored the same complete validation and test partitions as the conventional models.")
else:
    highlight("TabPFN has no completed score in this addendum. Its offline run has a separate execution record.")
d.add_heading("Barrier coverage and target definitions",1)
highlight("Of 8,006 structures, 7,211 returned a search result and 795 failed. BVlain reports infinity when the percolation search finds no pathway within the configured energy limit. At a 5 eV search limit those results fall outside the below-0.40 eV class. They are separated from finite barriers in the table. Rows that failed the calculation were excluded from training and scoring.")
table(["Barrier","Finite","Beyond limit","Below 0.40 eV","Other completed"],coverage)
table(["Original distance selection","Below 0.40 eV","At or above 0.40 eV","Failed"],
      [[("Selected" if i else "Outside selection"),r["Below 0.40 eV"],r["At or above 0.40 eV"],r["Failed"]] for i,r in cross.iterrows()])
figure("05_finite_barrier_distributions","Figure A1. Finite barriers from the 0.20 Å calculations. Censored searches and failures are counted in the tables.")
d.add_heading("Training and evaluation",1)
highlight(f"The seed-42 split grouped rows by reduced composition. It allocated 4,327 rows to training, 1,442 to validation and 1,442 to test. The test set contains 73 BVSE positives and 110 distance positives. We used {len(meta['features'])} descriptors after removing constants and pruning correlations above 0.80 in the training partition. Direct target fields, reciprocal distance, distance and archived conductivity outputs were excluded.")
highlight("For each conventional model and target we fitted unweighted, weighted and three SMOTE-NC variants. We compared the default threshold with a threshold chosen from validation F1. Only the validation-selected configuration for each model was evaluated on the test set. Average precision and F1 are shown separately because the classes are rare.")
d.add_heading("Test-set model summary",1)
table(["Target","Model","Threshold","Precision","Recall","F1","Avg. precision","ROC AUC"],
      [[r.target,nice(r.model),f"{r.threshold:.2f}",*[f"{getattr(r,k):.3f}" for k in ("precision","recall","F1","average_precision","ROC_AUC")]]
       for r in all_scores.itertuples()])
table(["Target","Model","Validation-selected strategy"],[[r.target,nice(r.model),r.strategy] for r in s.itertuples()])
highlight(f"Among the conventional fits for 3D BVSE, {nice(e.model)} had the highest observed test average precision ({e.average_precision:.3f}). The test prevalence baseline for average precision is {base_ap:.3f}. Applying the original distance rule directly as a BVSE classifier on the same held-out materials gives F1 = {direct_f1:.3f}. These are results from one composition-disjoint split and measure agreement with the BVlain classification.")
if has_tab and tab_meta["context_rows"] == meta["partitions"]["train"]["size"]:
    row = t.iloc[0]
    highlight(f"With the full training context, TabPFN reached test F1 of {row.F1:.3f} and average precision of {row.average_precision:.3f}. It found {row.TP} of the 73 positive test structures and flagged {row.FP} negatives. On this split TabPFN had higher average precision than random forest, while random forest had slightly higher F1 at its validation-selected threshold.")
figure("01_bvse_precision_recall_and_roc","Figure A2. Held-out curves for the 3D BVSE target.")
figure("02_same_split_target_comparison","Figure A3. Conventional models with the same split and descriptors. The two targets define different positives.")
figure("03_bvse_confusion_matrices","Figure A4. Test confusion matrices at thresholds chosen using validation performance.")
figure("04_smote_sensitivity","Figure A5. Validation F1 at the default threshold for the three oversampling ratios.")
d.add_heading("Logistic regression and shortlisted structures",1)
figure("07_logistic_coefficients","Figure A6. The largest absolute coefficients in the selected 3D BVSE logistic model. Correlated features and model scaling affect their values.")
highlight("The fine-grid shortlist calculations use the 0.10 Å grid. The comparison with MD uses the six previously accepted structure-specific fits. This analysis addresses transport ordering among those six structures. The classifier addresses the dataset-wide BVlain threshold target.")
table(["Material ID","1D (eV)","2D (eV)","3D (eV)","Coarse 3D (eV)","MD (mS/cm)"],
      [[r.mv_id,f"{r.E_1D:.4f}",f"{r.E_2D:.4f}",f"{r.E_3D:.4f}",f"{r.E_3D_coarse:.4f}",
        f"{r.sigma_mS_cm:.4f}" if pd.notna(r.sigma_mS_cm) else "—"] for r in short.itertuples()])
figure("06_shortlist_bvse_vs_md","Figure A7. Fine-grid 3D barriers and MD conductivities on a log conductivity scale for the six accepted fits.")
d.add_heading("Evidence and scope",1)
d.add_paragraph("The results folder contains the material and split manifest, validation strategy scores, test predictions, fitted models and input hashes. The figures folder contains PNG and PDF exports. The barrier classifications depend on the BVlain settings and oxidation assignments. The 795 omitted failures may differ systematically in chemistry. Independent MD reproducibility and experimental transport are outside this benchmark.")
if (R/"all_8006_conventional_predictions.csv").exists():
    highlight("The conventional models also generated predictions for all 8,006 original structures. The separate prediction table identifies training, validation, test and failed-calculation rows. The 795 rows without BVSE outcomes retain blank reference labels. Model predictions for those rows are screening estimates and contribute no held-out performance evidence.")
d.add_paragraph("The models use the same descriptor matrix. Where that matrix encodes a category numerically, the logistic coefficient depends on that encoding and does not represent a physical effect. BVlain infinity handling was checked against the version 0.25.1 implementation of percolation_barriers.")
if has_tab:
    d.add_paragraph("The TabPFN weights came from the Prior Labs TabPFN v2 classifier repository. The model and data stayed on the local machine during inference.")
d.add_heading("Suggested wording for an internal manuscript draft",1)
highlight(f"In a separate analysis, we fitted classifiers to a binary target defined by a 3D BVlain barrier below 0.40 eV. Each reduced composition was assigned to only one data partition. On the 1,442 held-out structures, {nice(e.model)} achieved an average precision of {e.average_precision:.3f} and F1 of {e.F1:.3f} at its validation-selected threshold. The model predicts agreement with the BVlain cutoff under these calculation settings. The original distance-label results and the CHGNet conductivity estimates address separate questions.")
d.save(HERE/"Internal_BVSE_Model_Benchmark_Highlighted.docx")
print("Saved Word addendum and figures",flush=True)

