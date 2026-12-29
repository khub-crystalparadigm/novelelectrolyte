"""Recompute the manuscript's numerical checks from the supplied inputs."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from pymatgen.core import Composition, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.constants import Boltzmann, elementary_charge, physical_constants
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT if (ROOT / "datasets").is_dir() else ROOT / "git/novelelectrolyte"
RESULTS = ROOT / "findings/02_results"
DATASETS = REPO / "datasets"
K_EV = physical_constants["Boltzmann constant in eV/K"][0]
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁻−", "01234567890123456789--")


def number(value):
    return float(value.translate(SUBSCRIPTS).replace("×10", "e").replace(" ", ""))


def main():
    RESULTS.mkdir(exist_ok=True, parents=True)
    doc = Document(ROOT / "materials-4789655-revision (1).docx")
    stage_files = sorted(DATASETS.glob("STAGE-*.csv"))
    data = {int(path.name[6]): pd.read_csv(path) for path in stage_files[2:]}
    stage3, stage7 = data[3], data[7]
    checks = []
    for stage, frame in data.items():
        products = frame["estimated_barrier"] * frame["min_distance"]
        checks.append({
            "stage": stage, "n": len(frame),
            "max_abs_product_error": float((products - 1).abs().max()),
            "label_distance_disagreements": int(
                ((frame.estimated_barrier < 0.40) != (frame.min_distance > 2.5)).sum()
            ),
        })
    pd.DataFrame(checks).to_csv(RESULTS / "reciprocal_distance_check.csv", index=False)

    md = pd.read_csv(REPO / "MD results/md_results.csv")
    md["mv_id"] = md.Material.str.split("_").str[0]
    md = md.set_index("mv_id")
    stage7 = stage7.set_index("mv_id")
    rows = []
    for row in doc.tables[-2].rows[1:]:
        values = [cell.text.strip() for cell in row.cells]
        if len(values) < 6 or not values[0].startswith("mv-"):
            continue
        mv_id = values[0].replace(" ", "")
        structure = Structure.from_file(DATASETS / "top_15_cif" / f"{mv_id}.cif")
        distances = structure.distance_matrix
        li = [i for i, site in enumerate(structure) if site.specie.symbol == "Li"]
        br = [i for i, site in enumerate(structure) if site.specie.symbol == "Br"]
        sym = SpacegroupAnalyzer(structure, symprec=0.01, angle_tolerance=5.0)
        sym_tight = SpacegroupAnalyzer(structure, symprec=0.001, angle_tolerance=5.0)
        entry, mol_dyn = stage7.loc[mv_id], md.loc[mv_id]
        expansion = math.prod(map(int, mol_dyn.Material.rsplit("_", 1)[1].split("x")))
        volume_cm3 = structure.volume * expansion * 1e-24
        conductivity = (
            mol_dyn.Li * elementary_charge**2 * mol_dyn.D_cm2_s
            / (volume_cm3 * Boltzmann * 300)
        )
        row_check = {
            "mv_id": mv_id, "formula": values[1],
            "space_group": sym.get_space_group_symbol(),
            "space_group_number": sym.get_space_group_number(),
            "space_group_at_0.001_A": sym_tight.get_space_group_symbol(),
            "stored_min_distance_A": entry.min_distance,
            "cif_shortest_Li_Br_A": float(distances[np.ix_(li, br)].min()),
            "stored_inverse_distance": entry.estimated_barrier,
            "supercell_volume_A3": volume_cm3 * 1e24,
            "n_li": mol_dyn.Li, "frames": mol_dyn.Frames,
            "fit_start_ps": mol_dyn.Fit_start_ps, "fit_end_ps": mol_dyn.Fit_end_ps,
            "r2": mol_dyn.R2, "d_cm2_s": mol_dyn.D_cm2_s,
            "md_quality": mol_dyn.Quality, "md_sigma_S_cm": mol_dyn.Sigma_S_cm,
            "recalculated_md_sigma_S_cm": conductivity,
            "relative_md_sigma_error_pct": 100 * (conductivity / mol_dyn.Sigma_S_cm - 1),
        }
        for temp, value in zip((300, 800, 1200), values[3:6]):
            sigma = number(value)
            row_check[f"paper_sigma_{temp}K_S_cm"] = sigma
            row_check[f"effective_A_{temp}K"] = sigma * temp * np.exp(entry.estimated_barrier / (K_EV * temp))
            row_check[f"arrhenius_legacy_sigma_{temp}K_S_cm"] = 1e4 / temp * np.exp(-entry.estimated_barrier / (K_EV * temp))
        row_check["log10_md_over_legacy_300K"] = np.log10(
            mol_dyn.Sigma_S_cm / row_check["paper_sigma_300K_S_cm"]
        )
        rows.append(row_check)
    shortlist = pd.DataFrame(rows)
    shortlist.to_csv(RESULTS / "candidate_transport_checks.csv", index=False)
    accepted = shortlist[shortlist.md_quality == "RELIABLE"]
    x = rankdata(accepted["paper_sigma_300K_S_cm"])
    y = rankdata(accepted["md_sigma_S_cm"])
    observed = np.corrcoef(x, y)[0, 1]
    null = [np.corrcoef(x, permuted)[0, 1] for permuted in itertools.permutations(y)]
    p = float(np.mean(np.abs(null) >= abs(observed) - 1e-12))

    features = pd.read_csv(REPO / "tabpfn/training_dataset.csv")
    compositions = features.Formula.map(lambda formula: Composition(formula).reduced_composition.alphabetical_formula)
    train, remainder = train_test_split(features.index, test_size=0.40, stratify=features.label, random_state=42)
    val, test = train_test_split(remainder, test_size=0.5, stratify=features.loc[remainder, "label"], random_state=42)
    joins = stage3.merge(features[["mv_id", "label"]], on="mv_id", validate="one_to_one")
    result = {
        "checks_stage_3_to_7": checks,
        "labels_checked": len(joins),
        "positive_labels": int(joins.label.sum()),
        "label_disagreements": int(((joins.estimated_barrier < 0.40) != joins.label).sum()),
        "stage_4_exact_positive_set": set(data[4].mv_id) == set(joins.loc[joins.label == 1, "mv_id"]),
        "literal_formula_count": int(features.Formula.nunique()),
        "canonical_composition_count": int(compositions.nunique()),
        "test_rows_with_train_composition": int(compositions.loc[test].isin(compositions.loc[train]).sum()),
        "split_counts": {key: [len(group), int(features.loc[group, "label"].sum())]
                         for key, group in zip(("train", "validation", "test"), (train, val, test))},
        "distinct_Vred": int(stage7.Vred.nunique()),
        "distinct_Vox": int(stage7.Vox.nunique()),
        "shortlist_count": len(shortlist),
        "distance_cif_max_abs_difference_A": float(
            (shortlist.cif_shortest_Li_Br_A - shortlist.stored_min_distance_A).abs().max()
        ),
        "rho_legacy_conductivity_vs_md": observed,
        "p_two_sided_exact": p,
        "permutations": len(null),
        "n_reliable": len(accepted),
        "max_accepted_sigma_error_pct": float(accepted.relative_md_sigma_error_pct.abs().max()),
    }
    (RESULTS / "audit_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
