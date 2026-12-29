"""Regenerate figures whose numerical inputs are present in the checkout."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from pymatgen.core import Composition

from audit_data import DATASETS, REPO, RESULTS

OUT = RESULTS / "figures"
OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=350, facecolor="white")
    plt.close(fig)


def main():
    stages = [pd.read_csv(file) for file in sorted(DATASETS.glob("STAGE-*.csv"))[2:]]
    stage3 = stages[0].copy()
    rows = ["Stability, mechanics and band gap", "Distance screening", "Elemental screening",
            "Metallic probability", "Electrochemical screening"]
    fig, ax = plt.subplots(figsize=(3.6, 5.2), layout="constrained")
    ax.set_axis_off()
    for y, (label, stage) in enumerate(zip(rows, stages)):
        ax.text(0.5, 0.92 - 0.205*y, f"{label}\n{len(stage):,} structures",
                ha="center", va="center", weight="medium", transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=0.6", "fc": "#eaf1f7", "ec": "#427398"})
        if y < len(rows) - 1:
            ax.annotate("", (0.5, 0.79 - 0.205*y), (0.5, 0.84 - 0.205*y),
                        xycoords="axes fraction", arrowprops={"arrowstyle": "->", "color": "#427398"})
    save(fig, "figure1_screening")

    anions = {"Br": "Bromides", "Cl": "Chlorides", "F": "Fluorides", "O": "Oxides", "S": "Sulfides"}
    groups = list(anions.values()) + ["Others"]

    def group(formula):
        matches = {e.symbol for e in Composition(formula).elements} & anions.keys()
        return anions[matches.pop()] if len(matches) == 1 else "Others"

    stage3["Group"] = stage3.Formula.map(group)
    selected = stage3.min_distance > 2.5
    for j, name in enumerate(groups):
        fig, ax = plt.subplots(figsize=(1.59, 1.55), layout="constrained")
        members = stage3["Group"] == name
        k, g = "Bulk Modulus K (GPa)", "Shear Modulus G (GPa)"
        ax.scatter(stage3.loc[members & ~selected, k], stage3.loc[members & ~selected, g],
                   s=8, color="#436c8c", alpha=0.40, linewidths=0)
        ax.scatter(stage3.loc[members & selected, k], stage3.loc[members & selected, g],
                   s=13, color="#bb5128", alpha=0.75, linewidths=0)
        xx = np.array([0, stage3.loc[members, k].max() + 5])
        ax.plot(xx, 0.7*xx, "--", color="#647482", linewidth=0.9)
        ax.axhline(8.4, ls=":", color="#555555", linewidth=0.9)
        ax.set_ylim(bottom=0, top=stage3.loc[members, g].max() * 1.1)
        ax.set_xlabel("K (GPa)", fontsize=8)
        ax.set_ylabel("G (GPa)", fontsize=8)
        ax.tick_params(labelsize=8, pad=2)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        save(fig, f"figure2a_{j+1}")

    fig, ax = plt.subplots(figsize=(6.3, 3.5), layout="constrained")
    gap = "Band Gap E_g (eV)"
    series = [stage3.loc[stage3["Group"] == name, gap] for name in groups]
    ax.boxplot(series, tick_labels=groups, showfliers=False)
    for j, name in enumerate(groups, 1):
        filtered = stage3.loc[(stage3["Group"] == name) & selected, gap]
        ax.scatter(np.full(len(filtered), j), filtered, color="#bb5128", s=10, alpha=0.35)
    ax.axhline(3, ls="--", color="#647482", linewidth=1)
    ax.set_ylabel("Band gap (eV)", fontsize=11)
    ax.tick_params(labelsize=11)
    save(fig, "figure2b_gap")

    features = pd.read_csv(REPO / "tabpfn/training_dataset.csv").drop(columns=["mv_id", "Formula", "label"])
    pd.DataFrame({"Index": np.arange(1, len(features.columns) + 1), "Feature": features.columns}).to_csv(
        RESULTS / "figure3_descriptor_key.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(5, 4.7), layout="constrained")
    image = ax.imshow(features.corr(), cmap="RdBu_r", vmin=-1, vmax=1)
    ticks = [0, 4, 9, 14, 19, 24, 29, 34, 39, 43]
    ax.set_xticks(ticks, [str(t+1) for t in ticks])
    ax.set_yticks(ticks, [str(t+1) for t in ticks])
    ax.set(xlabel="Descriptor index", ylabel="Descriptor index")
    fig.colorbar(image, ax=ax, label="Pearson r", shrink=0.80)
    save(fig, "figure3_correlation")

    fig, ax = plt.subplots(figsize=(5.9, 3.4), layout="constrained")
    ax.hist(stage3.estimated_barrier, bins=44, color="#3a6689", edgecolor="white")
    ax.axvline(0.4, color="#bb5128", ls="--", label="Archived selection threshold")
    ax.set(xlabel="Reciprocal distance (Å⁻¹)", ylabel="Structure count")
    ax.legend(frameon=False)
    save(fig, "figure4_proxy")

    cells = np.array([[1476, 11], [10, 105]])
    fig, ax = plt.subplots(figsize=(4.3, 3.6), layout="constrained")
    ax.imshow(cells, cmap="Blues", vmin=0, vmax=1600)
    labels = ["Distance ≤ 2.5 Å", "Distance > 2.5 Å"]
    ax.set_xticks([0, 1], labels, rotation=10)
    ax.set_yticks([0, 1], labels)
    for (i, j), val in np.ndenumerate(cells):
        ax.text(j, i, str(val), ha="center", va="center", color="white" if val > 1000 else "#132c40")
    ax.set(xlabel="Predicted label", ylabel="Recorded label")
    save(fig, "figure5_confusion")

    archive = pd.read_csv(REPO / "class imbalance/metrics/smote_4models_train_val_test.csv")
    test = archive[archive["Split"] == "Test (Untouched)"]
    fig, ax = plt.subplots(figsize=(6, 3.7), layout="constrained")
    for (label, values), marker in zip(test.groupby("Model"), ["o", "^", "s", "D"]):
        ax.plot(values["SMOTE Ratio"], values["F1"], marker=marker, label=label, linewidth=1.6)
    ax.set(xlabel="Target minority share in training data", ylabel="Archived test F1")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.margins(y=0.24)
    save(fig, "figure6_archived_smote")


if __name__ == "__main__":
    main()
