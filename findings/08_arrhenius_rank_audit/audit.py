"""Trace distance labels, regenerate energy labels, and enumerate exact six-row permutations."""
from itertools import permutations
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RESULTS = ROOT/"findings/02_results"
REPO = ROOT if (ROOT / "datasets").is_dir() else ROOT / "git/novelelectrolyte"
RUN = ROOT/"findings/05_internal_bvse_benchmark/results"


def read(path, **kwargs):
    return pd.read_csv(path, **kwargs).set_index("mv_id",verify_integrity=True)


def normalized(values, ranked=False):
    x = rankdata(values, method="average") if ranked else np.asarray(values,dtype=float)
    x = x - x.mean()
    assert np.linalg.norm(x)>0
    return x / np.linalg.norm(x)


def build_labels():
    data=read(REPO/"review_revision/data/final_8k_169_features.csv")
    archived=read(REPO/"tabpfn/training_dataset.csv")
    barriers=read(RESULTS/"bvse_results_retry.csv").loc[data.index]
    assert len(data)==8006 and set(data.index)==set(archived.index)
    inverse=1/data.min_distance
    np.testing.assert_allclose(inverse,data.estimated_barrier,rtol=0,atol=1e-12)
    old=(inverse<.4).astype(int)
    pd.testing.assert_series_equal(old,archived.loc[data.index,"label"],check_names=False)
    complete=barriers.status.eq("computed")
    assert complete.sum()==7211 and barriers.loc[complete,"E_3D"].notna().all()
    assert barriers.loc[~complete,"E_3D"].isna().all()
    label=(barriers.E_3D[complete]<.4).astype(int)
    existing=read(RUN/"material_manifest.csv").loc[data.index]
    np.testing.assert_array_equal(existing.loc[complete,"BVSE_3D"],label)
    assert existing.loc[~complete,"BVSE_3D"].isna().all()
    comparison=pd.DataFrame({"formula":data.Formula,"min_distance_A":data.min_distance,
        "reciprocal_distance_A_inv":inverse,"original_label":old,
        "BVSE_status":barriers.status,"E_1D_eV":barriers.E_1D,"E_2D_eV":barriers.E_2D,"E_3D_eV":barriers.E_3D,
        "BVSE_training_label":label,"model_split":existing.split})
    comparison.to_csv(OUT/"stage3_label_audit.csv")
    features=json.loads((RUN/"run_metadata.json").read_text(encoding="utf8"))["features"]
    table=data.loc[complete,["Formula",*features]].copy()
    assert not ({"min_distance","estimated_barrier","sigma_800K","sigma_1200K","ratio","E_3D"} & set(table.columns))
    table["label"]=label
    table.to_csv(OUT/"training_dataset_BVSE_3D.csv")
    existing.loc[complete,["split","composition_key"]].to_csv(OUT/"bvse_split_manifest.csv")
    return {"original_positive":int(old.sum()),"original_negative":int((old==0).sum()),
            "BVSE_positive":int(label.sum()),"BVSE_negative":int((label==0).sum()),
            "BVSE_unlabeled":int((~complete).sum()),"matches_existing_model_labels":True,
            "geometric_max_abs_discrepancy_A_inv":float((inverse-data.estimated_barrier).abs().max()),
            "BVSE_data_sha256_note":"Joined the prior 0.20 angstrom grid calculation by material ID."}


def all_permutations():
    shortlist = read(RESULTS/"candidate_transport_checks.csv")
    fine = read(RESULTS/"bvlain_shortlist_fine.csv").loc[shortlist.index]
    raw_fits = pd.read_csv(RESULTS/"drive_md_refits/manuscript_fit_comparison.csv")
    fits = raw_fits.query("source=='trajectory_all_origins'").set_index("mv_id",verify_integrity=True)
    accepted = shortlist[shortlist.md_quality=="RELIABLE"].copy()
    assert len(shortlist)==15 and len(accepted)==6 and set(fits.index)==set(accepted.index)
    assert fine.status.eq("computed").all()
    accepted["MD_refit_mS_cm"]=fits.sigma_mS_cm
    accepted=accepted.join(fine[["E_1D","E_2D","E_3D"]])
    delta = (shortlist.stored_min_distance_A-shortlist.cif_shortest_Li_Br_A).abs()
    assert delta.max() < 1e-12
    fields = ["formula","stored_min_distance_A","cif_shortest_Li_Br_A","stored_inverse_distance",
              "paper_sigma_300K_S_cm","md_sigma_S_cm","MD_refit_mS_cm","E_1D","E_2D","E_3D"]
    accepted[fields].to_csv(OUT/"six_paired_inputs.csv")
    a_checks=[]
    for temp in (300,800,1200):
        inferred=shortlist[f"effective_A_{temp}K"]
        a_checks.append({"temperature_K":temp,"min":inferred.min(),"median":inferred.median(),"max":inferred.max()})
    pd.DataFrame(a_checks).to_csv(OUT/"prefactor_inferred_from_rounded_table.csv",index=False)

    x_sets = {"Original Table 4 conductivity against archived MD":(accepted.paper_sigma_300K_S_cm,accepted.md_sigma_S_cm),
              "Original geometric quantity against re-fitted MD":(accepted.stored_inverse_distance,accepted.MD_refit_mS_cm)}
    for name in ("E_1D","E_2D","E_3D"):
        x_sets[f"Fine {name} barrier against re-fitted MD"]=(accepted[name],accepted.MD_refit_mS_cm)
    idx = np.asarray(list(permutations(range(6))),dtype=int)
    material = accepted.index.to_numpy()
    null = pd.DataFrame(material[idx],columns=[f"md_id_at_position_{i+1}" for i in range(6)])
    null.insert(0,"permutation",np.arange(1,len(null)+1))
    summary=[]
    for name,(x,y) in x_sets.items():
        for method in ("Spearman","Pearson (raw MD)","Pearson (log10 MD)"):
            ranks=method=="Spearman"
            yn=normalized(np.log10(y) if method=="Pearson (log10 MD)" else y, ranked=ranks)
            xn=normalized(x,ranked=ranks)
            r=float(xn@yn)
            permutation_values=yn[idx]@xn
            tail=int(np.count_nonzero(np.abs(permutation_values)>=abs(r)-1e-12))
            null[f"{name} | {method}"]=permutation_values
            summary.append({"comparison":name,"method":method,"n":len(x),"coefficient":r,
                            "two_sided_count":tail,"permutations":len(idx),"exact_p":tail/len(idx)})
    pd.DataFrame(summary).to_csv(OUT/"correlation_summary.csv",index=False)
    null.to_csv(OUT/"all_720_permutations.csv",index=False)
    old_sigma=accepted.arrhenius_legacy_sigma_300K_S_cm
    for factor in (.1,1,10,100):
        np.testing.assert_allclose(rankdata(old_sigma*factor),rankdata(old_sigma))
        np.testing.assert_allclose(normalized(old_sigma*factor),normalized(old_sigma))
    return summary, {"checked_CIFs":len(shortlist),"max_distance_error_A":float(delta.max()),"tested_common_A_scale_factors":[.1,1,10,100],
                     "paired_material_order":material.tolist()}


def main():
    l=build_labels()
    s,a=all_permutations()
    (OUT/"verification.json").write_text(json.dumps({"label_audit":l,"prefactor_and_shortlist":a},indent=2),encoding="utf8")
    print(json.dumps(l,indent=2))
    print(pd.DataFrame(s)[["comparison","method","coefficient","exact_p"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()

