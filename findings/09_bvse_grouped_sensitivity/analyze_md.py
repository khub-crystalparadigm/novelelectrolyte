"""Sensitivity of the BVSE barrier and MD relation to scale, structure and fit window."""
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]/"findings/02_results"
OUT = HERE/"results"
OUT.mkdir(exist_ok=True)
FIG = HERE/"figures"
FIG.mkdir(exist_ok=True)
barriers = pd.read_csv(R/"bvlain_shortlist_fine.csv").set_index("mv_id",verify_integrity=True)
fits=pd.read_csv(R/"drive_md_refits/fixed_window_fits.csv").query("source == 'trajectory_all_origins'")
windows=("manuscript_fit","20–720 ps","20–500 ps","100–720 ps")


def standard(values,ranked):
    a=rankdata(values,method="average") if ranked else np.asarray(values,dtype=float)
    centered=a-a.mean()
    norm=np.linalg.norm(centered)
    return centered/norm if norm>0 else None


def exact(x,y,ranked=False):
    a,b=standard(x,ranked),standard(y,ranked)
    if min(len(x),len(y))<3 or a is None or b is None:
        return np.nan,np.nan
    observed=float(a@b)
    orders=np.array(list(permutations(range(len(x)))))
    p=float((np.abs(b[orders]@a)>=abs(observed)-1e-12).mean())
    return observed,p


all_cases=[]
original=None
for window in windows:
    data=fits.loc[(fits.window==window) & (fits.R2>=.98) & fits.positive_slope].set_index("mv_id",verify_integrity=True)
    data=data.join(barriers[["E_1D","E_2D","E_3D"]],how="inner",validate="one_to_one")
    if window=="manuscript_fit":
        assert len(data)==6
        original=data
    for barrier in ("E_1D","E_2D","E_3D"):
        for target in ("sigma_mS_cm","D_cm2_s"):
            for scaling, ranked in [("raw",False),("log10",False),("rank",True)]:
                y=data[target] if scaling!="log10" else np.log10(data[target])
                r,p=exact(data[barrier],y,ranked)
                all_cases.append({"window":window,"dimension":barrier,"MD_quantity":target,
                                  "scale":scaling,"n":len(data),"r_or_rho":r,"exact_p":p,
                                  "included_ids":" ".join(data.index)})
pd.DataFrame(all_cases).to_csv(OUT/"window_and_scale_correlations.csv",index=False)
assert original is not None
rows=[]
for omitted in original.index:
    sample=original.drop(omitted)
    for dim in ("E_1D","E_2D","E_3D"):
        for scale,ranked in [("raw",False),("log10",False),("rank",True)]:
            y=sample.sigma_mS_cm if scale!="log10" else np.log10(sample.sigma_mS_cm)
            r,p=exact(sample[dim],y,ranked)
            rows.append({"omitted_material":omitted,"dimension":dim,"scale":scale,"n":len(sample),
                         "r_or_rho":r,"exact_p":p})
pd.DataFrame(rows).to_csv(OUT/"leave_one_material_out.csv",index=False)

fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax in axes:
    ax.scatter(original.E_3D,original.sigma_mS_cm,color="#2c6885",s=32)
    ax.set_xlabel("Fine-grid 3D BVSE barrier (eV)")
    ax.set_ylabel("MD conductivity at 300 K (mS/cm)")
ax=axes[1]
ax.set_yscale("log")
axes[0].set_title("Raw conductivity")
ax.set_title("Log conductivity")
fig.tight_layout()
for ext in ("png","pdf"):
    fig.savefig(FIG/f"bvse_3d_md_conductivity.{ext}",dpi=180)
plt.close(fig)
print(pd.DataFrame(all_cases).query("dimension=='E_3D' and MD_quantity=='sigma_mS_cm'").drop(columns=["included_ids"]).round(4).to_string(index=False))
print(pd.DataFrame(rows).query("dimension=='E_3D'").groupby("scale").r_or_rho.agg(["min","max"]).round(4).to_string())

