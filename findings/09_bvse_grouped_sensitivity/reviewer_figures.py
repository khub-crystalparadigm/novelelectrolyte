"""Regenerate the requested manuscript figure layouts from the saved numerical records."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/"figures"
OUT.mkdir(exist_ok=True)
REPO = ROOT if (ROOT / "datasets").is_dir() else ROOT / "git/novelelectrolyte"
REFITS=ROOT/"findings/02_results/drive_md_refits"

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.labelsize":10,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "xtick.labelsize":9,"ytick.labelsize":9})

def save(fig,name):
    for extension in ("png","pdf"):
        fig.savefig(OUT/f"{name}.{extension}",dpi=360,facecolor="white")
    plt.close(fig)

features=pd.read_csv(REPO/"tabpfn/training_dataset.csv").drop(columns=["mv_id","Formula","label"])
fig,ax=plt.subplots(figsize=(4.85,4.35),layout="constrained")
im=ax.imshow(features.corr(),cmap="RdBu_r",vmin=-1,vmax=1)
tick=[0,7,15,23,31,39,43]
ax.set(xticks=tick,yticks=tick,xticklabels=[i+1 for i in tick],yticklabels=[i+1 for i in tick],
       xlabel="Descriptor index",ylabel="Descriptor index")
fig.colorbar(im,ax=ax,label="Pearson r",shrink=.83,ticks=[-1,-.5,0,.5,1])
save(fig,"Figure_3_descriptor_correlations")

source=pd.read_csv(REPO/"class imbalance/metrics/smote_4models_train_val_test.csv")
source=source.query("Split == 'Test (Untouched)'")
fig,ax=plt.subplots(figsize=(5.2,3.2),layout="constrained")
opts=[("#226a8c","o","-"),("#aa6336","s","--"),("#527b44","^","-."),("#6a4b91","D",":")]
for (label,g),(color,marker,pattern) in zip(source.groupby("Model"),opts):
    x=g["SMOTE Ratio"].str.rstrip("%").astype(int)
    ax.plot(x,g.F1,color=color,ls=pattern,marker=marker,label=label,lw=1.6)
ax.set(xlabel="Training minority-class share (%)",ylabel="Archived test F1",
       xticks=[20,30,40],ylim=(.79,.94))
ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax.legend(loc="upper center",ncol=2,frameon=False,fontsize=8)
ax.grid(axis="y",alpha=.18)
save(fig,"Figure_6_SMOTE_sensitivity")

msd=pd.read_csv(REFITS/"mv-24017966_trajectory_msd.csv")
fits=pd.read_csv(REFITS/"fixed_window_fits.csv").query("source=='trajectory_all_origins' and mv_id=='mv-24017966'").set_index("window")
fig,axes=plt.subplots(2,1,figsize=(5.15,4.55),sharex=True,layout="constrained")
for ax,window,symbol,color in zip(axes,["20–500 ps","100–720 ps"],["(a)","(b)"],["#176386","#aa5829"]):
    row=fits.loc[window]
    inside=msd.lag_ps.between(row.start_ps,row.end_ps)
    t=msd.loc[inside,"lag_ps"].to_numpy()
    y=msd.loc[inside,"Li_MSD_A2"].to_numpy()
    slope, intercept=np.polyfit(t,y,1)
    np.testing.assert_allclose([slope,intercept],[row.slope_A2_ps,row.intercept_A2],rtol=1e-9)
    assert len(t)==int(row.n_lags)
    ax.axvspan(row.start_ps,row.end_ps,color=color,alpha=.10)
    ax.plot(msd.lag_ps,msd.Li_MSD_A2,color="#4a4a4a",lw=1.3,label="Recovered MSD")
    ax.plot(t,slope*t+intercept,ls="--",color=color,lw=2,label="Linear fit")
    ax.text(.025,.93,f"{symbol}  {window}",weight="bold",transform=ax.transAxes,va="top")
    ax.text(.97,.08,f"R² = {row.R2:.5f}\nσ = {row.sigma_mS_cm:.4f} mS/cm",ha="right",
            transform=ax.transAxes,va="bottom",fontsize=9.2,color="#172530")
    ax.set(ylabel="Li MSD (Å²)",xlim=(0,1200),ylim=(0,48),yticks=(0,15,30,45))
axes[0].legend(loc="upper center",bbox_to_anchor=(.72,1.01),frameon=False,fontsize=8)
axes[-1].set_xlabel("Lag time (ps)")
save(fig,"Figure_8_LiCaTbBr6_two_MSD_fits")
print("Regenerated Figures 3, 6 and 8 from saved project data.")

