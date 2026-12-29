"""Assemble checked model comparisons and rank sensitivity notes."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

HERE = Path(__file__).resolve().parent
R = HERE/"results"
FIG = HERE/"figures"
FIG.mkdir(exist_ok=True)
folds = pd.read_csv(R/"fold_test_metrics.csv")
delta = pd.read_csv(R/"paired_fold_differences.csv")
tail = pd.read_csv(R/"leave_one_material_out.csv")
stats = pd.read_csv(R/"window_and_scale_correlations.csv")
base = HERE.parent/"05_internal_bvse_benchmark/results"
tab=pd.read_csv(R/"tabpfn_matched_target_metrics.csv").set_index("target")
ids=pd.read_csv(R/"tabpfn_geometric_test_predictions.csv").set_index("mv_id", verify_integrity=True)
new_ids=pd.read_csv(base/"tabpfn_test_predictions.csv").set_index("mv_id", verify_integrity=True)
manifest=pd.read_csv(base/"material_manifest.csv").set_index("mv_id",verify_integrity=True)
assert len(ids)==1442 and set(ids.index)==set(new_ids.index)
np.testing.assert_array_equal(ids.label,manifest.loc[ids.index,"distance_proxy"])
np.testing.assert_allclose(f1_score(ids.label,ids.prediction),tab.loc["distance_proxy","F1"])
np.testing.assert_allclose(average_precision_score(ids.label,ids.probability),tab.loc["distance_proxy","average_precision"])

def nice(model):
    return {"LogisticRegression":"Logistic regression","RandomForest":"Random forest",
            "GradientBoosting":"Gradient boosting"}.get(model,model)

lines=["# How sensitive is the BVSE benchmark to the split?","",
       "The conventional benchmarks use five rotating, composition-grouped folds on the same 7,211 structures. "
       "Each outer fold serves as test once. In each rotation we select features only on three training folds and "
       "choose the class-balancing strategy and decision threshold on the separate validation fold. The model families "
       "and candidate strategies are the same for both targets. Each material has one held-out prediction per target and model.",
       "",
       "| Conventional model | Old distance F1, mean ± SD | BVSE F1, mean ± SD | Old average precision | BVSE average precision | Old F1 higher, folds |",
       "| --- | ---: | ---: | ---: | ---: | ---: |"]
for model,g in folds.groupby("model"):
    old=g.query("target=='distance_proxy'"); new=g.query("target=='BVSE_3D'")
    wins=int((delta.query("model==@model").F1_old_minus_BVSE>0).sum())
    lines.append(f"| {nice(model)} | {old.F1.mean():.3f} ± {old.F1.std():.3f} | {new.F1.mean():.3f} ± {new.F1.std():.3f} | "
                 f"{old.average_precision.mean():.3f} | {new.average_precision.mean():.3f} | {wins}/5 |")

lines+=["",
    "Fold standard deviations describe split-to-split variation. The folds share training structures across rotations, "
    "so these standard deviations are not confidence intervals for the difference.",
    "",
    "## TabPFN on the exact same split",
    "",
    "Both runs use the same pretrained checkpoint, 64 descriptors, all 4,327 training rows, 1,442 validation rows and "
    "1,442 test rows. Each uses its own validation-selected threshold.",
    "",
    "| Target | Threshold | F1 | Precision | Recall | Average precision |",
    "| --- | ---: | ---: | ---: | ---: | ---: |"]
for key,label in [("distance_proxy","Original geometric label"),("BVSE_3D","Calculated 3D barrier label")]:
    r=tab.loc[key]
    lines.append(f"| {label} | {r.threshold:.2f} | {r.F1:.3f} | {r.precision:.3f} | {r.recall:.3f} | {r.average_precision:.3f} |")
lines+=["",
    "This paired TabPFN check uses one split. The five-fold robustness result applies to the four conventional models.",
    "",
    "## What we can say about BVSE and MD",
    "",
    "The model checks predict a binary BVSE cutoff across thousands of structures. The MD comparison asks whether the "
    "fine-grid barrier orders conductivity for six accepted trajectories. The two evaluations have different outcomes "
    "and sample sizes, so their numerical scores are not comparable.",
    "",
    "At fixed temperature, a lower migration barrier can favor faster motion when other properties are comparable. "
    "A static percolation barrier does not include the full finite-temperature dynamics. Conductivity also depends "
    "on the population of mobile ions and how their motion contributes to transport. The six materials provide "
    "limited information about an association.",
    "",
    "| Fine-grid 3D barrier vs MD conductivity | Coefficient | Exact p |",
    "| --- | ---: | ---: |"]
g=stats.query("window=='manuscript_fit' and dimension=='E_3D' and MD_quantity=='sigma_mS_cm'")
for scale,label in [("raw","Pearson on raw conductivity"),("log10","Pearson on log₁₀ conductivity"),("rank","Spearman on conductivity ranks")]:
    row=g.query("scale==@scale").iloc[0]
    lines.append(f"| {label} | {row.r_or_rho:.3f} | {row.exact_p:.3f} |")
case=tail.query("dimension=='E_3D' and scale=='raw'").r_or_rho
lines+=["",
    f"With one structure removed at a time, the raw Pearson coefficient ranges from {case.min():+.3f} to "
    f"{case.max():+.3f}. These checks retain the six-material result as the primary comparison. They provide "
    "little evidence that the calculated barriers reliably order the MD conductivities.",
    "",
    "Methods context: [BVSE pathway screening](https://pmc.ncbi.nlm.nih.gov/articles/PMC7242435/) and "
    "[sampling uncertainty in molecular dynamics](https://www.nature.com/articles/s41524-018-0074-y).",
    "",
    "[Fold-wise metrics](results/fold_test_metrics.csv) · [Paired differences](results/paired_fold_differences.csv) · "
    "[TabPFN matched results](results/tabpfn_matched_target_metrics.csv) · "
    "[Window and transform checks](results/window_and_scale_correlations.csv) · "
    "[Leave-one-out coefficients](results/leave_one_material_out.csv)"]
(HERE/"Summary.md").write_text("\n".join(lines)+"\n",encoding="utf8")

fig,axes=plt.subplots(1,2,figsize=(11,4.0))
for ax,metric,title in zip(axes,("F1","average_precision"),("Held-out F1","Held-out average precision")):
    for i,(name,g) in enumerate(folds.groupby("model")):
        a=g.query("target=='distance_proxy'").sort_values("fold")[metric].to_numpy()
        b=g.query("target=='BVSE_3D'").sort_values("fold")[metric].to_numpy()
        for u,v in zip(a,b):
            ax.plot([v,u],[i-.09,i+.09],c=".78",linewidth=.7)
        ax.scatter(b,np.full(len(b),i-.09),label="BVSE" if i==0 else None,color="#196989",s=23)
        ax.scatter(a,np.full(len(a),i+.09),label="Geometric" if i==0 else None,color="#bd7127",s=23)
    ax.set(yticks=range(folds.model.nunique()),yticklabels=[nice(model) for model in sorted(folds.model.unique())],
           xlim=(0,1.02),xlabel=title,title="Same structures within each fold")
    ax.legend(loc="lower left",fontsize=8)
fig.tight_layout()
for ext in ("png","pdf"):
    fig.savefig(FIG/f"paired_grouped_fold_metrics.{ext}",dpi=190)
plt.close(fig)
print("\n".join(lines),flush=True)

