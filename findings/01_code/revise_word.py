"""Build highlighted manuscript and reviewer-response drafts from the original Word files."""

from copy import deepcopy
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph
from PIL import Image
import pandas as pd

from audit_data import ROOT, RESULTS, REPO

OUT = ROOT / "findings/04_deliverables"
PLOTS = RESULTS / "figures"
AUDIT = ROOT / "findings/00_audit"
LOG = []


def record(location, old, new, reason, source):
    LOG.append(dict(location=location, old=old, new=new, reason=reason, source=source))


def content(p):
    return "".join(n.text or "" for n in p._p.xpath(".//w:t|.//m:t"))


def mark(run):
    run.font.highlight_color = WD_COLOR_INDEX.YELLOW


def props(p):
    return next((deepcopy(r._r.rPr) for r in p.runs if r.text.strip() and r._r.rPr is not None), None)


def rewrite(p, new, location, reason, source, upright=False):
    """For changed prose, retain the paragraph properties and highlight lexical replacements."""
    old = p.text
    if old == new and not upright:
        return
    run_props = props(p)
    p.clear()
    tokens = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)
    before, after = tokens.findall(old), tokens.findall(new)
    matcher = SequenceMatcher(a=before, b=after, autojunk=False)
    for tag, _, _, j, k in matcher.get_opcodes():
        if j == k:
            continue
        run = p.add_run("".join(after[j:k]))
        if run_props is not None:
            run._r.insert(0, deepcopy(run_props))
        if upright:
            run.italic = False
        if tag != "equal":
            mark(run)
    record(location, old, new, reason, source)


def patch_run(p, old, new, location, reason, source):
    """Preserve run-level formatting when editing a span next to fields or math."""
    runs = [run for run in p.runs if run.text]
    joined = "".join(run.text for run in runs)
    if joined.count(old) != 1:
        raise ValueError(f"{location}: unexpected count of {old!r}: {joined.count(old)}")
    start = joined.index(old)
    stop = start + len(old)
    offset = 0
    changed = None
    for run in runs:
        end = offset + len(run.text)
        if start < end and stop > offset:
            left = run.text[:max(0, start-offset)]
            right = run.text[max(0, stop-offset):]
            if changed is None:
                run.text = left
                changed = p.add_run(new)
                if run._r.rPr is not None:
                    changed._r.insert(0, deepcopy(run._r.rPr))
                run._r.addnext(changed._r)
                mark(changed)
                if right:
                    tail = p.add_run(right)
                    if run._r.rPr is not None:
                        tail._r.insert(0, deepcopy(run._r.rPr))
                    changed._r.addnext(tail._r)
            else:
                run.text = right
        offset = end
    record(location, old, new, reason, source)


def append(p, new, location, reason, source):
    pprops = props(p)
    run = p.add_run(new)
    if pprops is not None:
        run._r.insert(0, pprops)
    mark(run)
    record(location, "", new, reason, source)


def insert_after(p, text="", style=None):
    element = OxmlElement("w:p")
    p._p.addnext(element)
    para = Paragraph(element, p._parent)
    if style is not None:
        para.style = style
    if text:
        mark(para.add_run(text))
    return para


def change_style(p, name, location):
    old = p.style.name
    p.style = name
    if old != name:
        record(location, old, name, "Heading hierarchy", "MDPI template")


def swap_image(doc, p, filename, width_inches=None):
    drawing = p._p.xpath(".//w:drawing")[0]
    blip = next(drawing.iter(qn("a:blip")))
    old_ref = blip.get(qn("r:embed"))
    file = PLOTS / filename
    rid, _ = doc.part.get_or_add_image(str(file))
    blip.set(qn("r:embed"), rid)
    extent = next(drawing.iter(qn("wp:extent")))
    width = int(extent.get("cx")) if width_inches is None else round(width_inches * 914400)
    with Image.open(file) as img:
        height = round(width * img.height / img.width)
    inner_exts = [item for item in drawing.iter(qn("a:ext")) if item.getparent().tag == qn("a:xfrm")]
    for ext in [extent, *inner_exts]:
        ext.set("cx", str(width))
        ext.set("cy", str(height))
    for crop in drawing.iter(qn("a:srcRect")):
        crop.attrib.clear()
    record(p.style.name, old_ref, file.name, "Regenerated from saved data", file.relative_to(ROOT).as_posix())


def table_edit(table, row, col, new, loc, source, reason="Value or label reconciliation"):
    cell = table.cell(row, col)
    rewrite(cell.paragraphs[0], new, f"{loc}, row {row + 1}, column {col + 1}", reason, source)
    for paragraph in cell.paragraphs[1:]:
        if paragraph.text:
            rewrite(paragraph, "", loc, reason, source)


def manuscript():
    doc = Document(ROOT / "materials-4789655-revision (1).docx")
    for old_highlight in doc._element.xpath(".//w:highlight"):
        old_highlight.getparent().remove(old_highlight)
    p = doc.paragraphs
    old_abstract = p[9].text
    q = "02_results/audit_summary.json and reciprocal_distance_check.csv"
    archive = "class imbalance/metrics detailed archived CSVs"
    md = "MD results/md_results.csv and 02_results/candidate_transport_checks.csv"
    refits = "02_results/drive_md_refits/fixed_window_fits.csv and manuscript_fit_comparison.csv"
    figure = "Original manuscript figures and 02_results/figures"
    codes = "repository scripts at 68d6041 and 94da03b"
    specs = {
        1: ("Multistage Screening and Molecular Dynamics Assessment of Lithium Solid-State Electrolytes", "Title", q),
        9: ("We assessed a multistage screening workflow for lithium solid-state electrolytes. The supplied initial database export contains 896,068 unique material entries. The available records contain 8,006 structures after stability, mechanical, and band gap filters. A distance-based selection retained 572 structures, and subsequent filters retained 346. The recorded screening quantity is the reciprocal of an interatomic distance. [PENDING: complete the full-dataset BVSE calculations and rerun the classifier analysis, including TabPFN and feature importance.] Charge-informed graph neural network molecular dynamics (CHGNet MD) at 300 K was reported for 15 shortlisted bromide structures. Six lithium mean-squared displacement fits met the adopted linearity threshold of R² ≥ 0.98. LiCaTbBr₆ gave the highest predicted Nernst–Einstein conductivity, 13.2 mS cm⁻¹, among those trajectories. The fit windows varied by structure, and the available summaries establish fit linearity only. [PENDING: trajectory-based uncertainty and independent simulations.]", "Abstract", f"{q}; {md}; initial_material_database_export.csv"),
        12: ("Solid-state batteries replace liquid electrolytes with solid electrolytes and are being investigated for safer, higher-energy storage [1,2,3,4,5]. Challenges include lithium plating and dendrite formation [6], which motivate materials discovery and the use of computational screening [7]. Established examples of lithium solid electrolytes include Li₁₀GeP₂S₁₂ (LGPS) and Li₇La₃Zr₂O₁₂ (LLZO) [8,9,10].", "§1", "References 1–10, including Kamaya et al."),
        15: ("Class imbalance can make it harder to identify structures in the minority class. Comparing class weighting, oversampling and threshold tuning helps assess performance for that class. Feature rankings describe associations with the target labels. Claims about experimental transport require independent evidence.", "§1", q),
        16: ("This study combines screening of Matterverse structures [15], classifier comparisons, and targeted molecular dynamics. The archived workflow retained 8,006 structures after initial screening, 572 after a reciprocal-distance cutoff, and 346 after further chemical and electrochemical filters. The classifier labels and the shortlist were based on the recorded distance criterion. [PENDING: regenerate the classifier labels and shortlist from explicit BVSE barriers for the full set.]", "§1", q),
        18: ("A sequence of stability, mechanical, electronic and chemical filters defines the archived screening pool.", "§1 contribution", q),
        19: ("The archived classifier experiments compare class weighting, decision-threshold tuning, and SMOTE-NC for the recorded distance-based labels.", "§1 contribution", archive),
        20: ("[PENDING: reproduce feature selection on training data and verify permutation importance on a fitted TabPFN model.]", "§1 contribution", codes),
        21: ("CHGNet MD at 300 K characterizes lithium self-diffusion in 15 shortlisted structures. The analysis reports the linearity of each mean-squared displacement (MSD) fit.", "§1 contribution", md),
        22: ("mv-24017966 (LiCaTbBr₆) gave the highest conductivity predicted by CHGNet molecular dynamics among the 15 simulated structures and is a candidate for further checks.", "§1 contribution", md),
        30: ("The archived classifier experiments compare imbalance-handling methods for a distance-defined label. The MD simulations provide conditional transport predictions for the selected structures.", "§2.1", q),
        35: ("Tree ensembles such as Random Forest, Gradient Boosting and XGBoost [20], and linear models such as logistic regression, are used for tabular classification. Class imbalance can affect performance on the minority class.", "§2.3", codes),
        36: ("TabPFN (Tabular Prior-Data Fitted Network) is a pretrained classifier for tabular data [21]. The archived experiments also used XGBoost, Gradient Boosting, Random Forest and Logistic Regression.", "§2.3", codes),
        37: ("The SPSE platform uses hierarchical ion-transport calculations for high-throughput screening [18]. Other studies have used ab initio MD to assess selected inorganic electrolytes [22].", "§2.4", "References 18 and 22"),
        38: ("Marcolongo and Marzari examined how ion-motion correlations can cause Nernst–Einstein estimates based on self-diffusion to differ from collective ionic conductivity [23].", "§2.4", "Reference 23"),
        40: ("The following sections describe the archived dataset and distance-based selection, then distinguish the separate 0.20 Å BVlain run, the 0.10 Å shortlisted-structure calculations, and the molecular dynamics analysis.", "§3", q),
        42: ("The workflow used Matterverse structural and material descriptors [15]. The exported initial spreadsheet contains 896,068 unique material entries. The repository README reports 896,069, a one-entry discrepancy with the supplied export. The Stage 1–7 CSVs provide the available downstream filtering records. The data include formation energy, phase stability, band gap, bulk modulus (K), shear modulus (G), and metallic probability.", "§3.1", "initial_material_database_export.csv and repository README"),
        45: ("Figure 1. Structure counts in the available Stage 3–7 records. The initial entries and early-stage counts require source records.", "Figure 1", q),
        47: ("The retained structures and the filters used after Stage 3 are summarized in Figure 1 and Table 1.", "§3.1", q),
        50: ("Phase stability was screened using the signed M3GNet energy above the Materials Project reference hull, Eₕᵤₗₗ < 30 meV atom⁻¹ [11,14]. Negative values indicate predicted energies below that reference hull. This criterion alone cannot establish synthesizability.", "§3.2", "Stage 3 and references 11 and 14"),
        52: ("Mechanical screening retained structures with shear modulus G > 8.4 GPa and Pugh ratio G/K < 0.7. Elastic properties have been linked to lithium deposition at interfaces [25]. These filters screen mechanical properties without establishing dendrite resistance.", "§3.2", "Stage 3 and reference 25"),
        53: ("Electronic insulation was screened using a calculated band gap above 3 eV [2,26].", "§3.2", "Stage 3 and references 2 and 26"),
        54: ("Distance screening retained records with reciprocal distance below 0.40 Å⁻¹, equivalent to a stored distance greater than 2.5 Å. The archived labels reproduce this cutoff. [PENDING: compute energy barriers and reapply an energy-based criterion.]", "§3.2", q),
        55: ("The archived elemental filter retained 522 of the 572 selected structures. [PENDING: recover the exact element exclusion list and the filter implementation.]", "§3.2", "Stage 4–5 CSVs"),
        56: ("Metallic probability below 0.10 was used as an additional electronic-insulation filter.", "§3.2", "Stages 6–7"),
        57: ("The recorded electrochemical window filter required oxidation potential above 3.2 V and reduction potential below 1.5 V. [PENDING: document the voltage calculation and reference, including the origin of the discrete values in Stage 7.]", "§3.2", "Stage 7"),
        58: ("The archived filters retained 346 structures.", "§3.2", q),
        59: ("3.3. Screening quantity and Arrhenius calculations", "§3.3 heading", q),
        60: ("Bond valence site energy (BVSE) calculations map lithium migration pathways on an energy landscape [19]. The supplied 8,006-row screening field estimated_barrier equals the reciprocal of min_distance at numerical precision. For all 15 shortlisted CIFs, min_distance matches the shortest periodic Li–Br separation, so this field has units of Å⁻¹. We separately calculated 1D, 2D and 3D percolation barriers for the 15 shortlisted CIFs with BVlain 0.25.1, Li⁺, a 10 Å cutoff, 0.10 Å grid spacing, k = 100, f = 0.74, softBV covalent radii disabled and a 5 eV search limit (Table S4). [PENDING: complete and audit the corresponding full-dataset BVSE calculations before assigning barrier-based labels to all 8,006 materials.]", "§3.3", "bvlain_shortlist_fine.csv; reciprocal_distance_check.csv"),
        61: ("For an activation energy Eₐ, the Arrhenius model relates the ionic conductivity σ to the absolute temperature T by Equation (1).", "§3.3", "Equation (1) and candidate_transport_checks.csv"),
        69: ("The archived Table 4 values at 300, 800 and 1200 K are numerically consistent with applying Equation (1) at each temperature with a common A of 1.0 × 10⁴ S K cm⁻¹ and treating the archived reciprocal distance as Eₐ. This reconstruction does not supply an energy barrier or a physical calibration for A. For a given energy and temperature, changing A by a factor of ten multiplies or divides σ by the same factor. [PENDING: establish a justified prefactor for recalculated barriers or omit the conductivity estimates.]", "§3.3", "02_results/candidate_transport_checks.csv"),
        71: ("Figure 2a. Shear and bulk moduli by anion family in Stage 3. Orange points meet the archived distance cutoff. The horizontal and inclined lines show the shear-modulus and G/K cutoffs. Structures containing more than one of the listed anions are grouped under Others.", "Figure 2a", "Stage 3 and make_figures.py"),
        72: ("The Arrhenius equation predicts higher conductivity for a lower activation energy at fixed temperature and prefactor [27].", "§3.3", "Reference 27"),
        74: ("Figure 2b. Band gap by anion family in Stage 3. Orange points meet the archived distance cutoff. The dashed line indicates the band gap threshold.", "Figure 2b", "Stage 3 and make_figures.py"),
        77: ("The supplied model matrix contains 44 descriptors and excludes the recorded reciprocal distance and conductivity columns. The recovered input file has 8,006 records and 169 columns. The archived methods report removal of zero-variance columns and a Pearson correlation cutoff of |r| > 0.75. [PENDING: verify the original selection procedure and repeat selection on training data only after replacing the labels.]", "§3.4", f"{codes} and additional data/uploads/final_8k_169_features.csv"),
        79: ("Figure 3. Pearson correlations across the archived 44-descriptor matrix. Table S1 lists the descriptor indices. The figure describes the delivered matrix.", "Figure 3", "tabpfn/training_dataset.csv"),
        81: ("The archived positive class contains 572 of 8,006 structures (7.14%) under the distance cutoff.", "§3.5", q),
        82: ("The conventional models used inverse-frequency class weighting, with a training-set class-ratio weight in XGBoost, balanced class weights in Random Forest and Logistic Regression, and balanced sample weights in Gradient Boosting [29].", "§3.5", codes),
        83: ("The archived conventional-model study tuned thresholds from 0.05 to 0.95 in increments of 0.05 by maximizing validation F1 on the weighted models [30]. SMOTE-NC resampled training rows to nominal positive shares of 20%, 30% and 40% [31]. The original summary selected ratios using test F1. All four conventional models also had their highest archived validation F1 at 20%. [PENDING: rerun model, ratio and threshold selection using a single split and validation F1 throughout.]", "§3.5", archive),
        85: ("The archived TabPFN baseline uses the prepared 44-descriptor feature matrix and a stratified 60/20/20 split with seed 42 [21]. The conventional models and archived SMOTE-NC results use 70/15/15. The held-out samples differ across these experiments. [PENDING: rerun on a shared 60/20/20 split with verified labels and record the TabPFN checkpoint.]", "§3.6", codes),
        86: ("[PENDING: recover the permutation-importance analysis and confirm the fitted model, evaluation split, scoring metric and repeats.]", "§3.6", codes),
        87: ("3.7. Selection of structures for MD", "§3.7 heading", q),
        88: ("The archived shortlist comprises the 15 highest-distance structures among the 346 retained records. The classifiers did not select the structures. [PENDING: reassess the shortlist with full-dataset BVSE barriers.]", "§3.7", q),
        89: ("3.8. Molecular dynamics and diffusion analysis", "§3.8 heading", md),
        90: ("The reported CHGNet MD used a fixed-volume cell at 300 K, a 2 fs time step, and a Berendsen thermostat with a 100 fs coupling time [32]. The reported equilibration period was 50 ps. Each of the six recovered production trajectories contains 6,001 frames at 0.2 ps intervals, spanning 1.2 ns. The analysis used unwrapped coordinates and time-origin-averaged Li⁺ MSD. For three-dimensional self-diffusion, D is one-sixth of the fitted MSD slope. We estimated conductivity from D and the Li⁺ number density using the Nernst–Einstein relation. We reproduced the structure-specific fit windows and tested three common windows using the adopted R² ≥ 0.98 linearity criterion. [PENDING: verify the exact model checkpoint and equilibration settings and quantify uncertainty.]", "§3.8", refits),
        92: ("The results distinguish the archived screening and classifier records from the MD-derived self-diffusion estimates.", "§4", q),
        94: ("Table 1 reports the historical counts. The recorded Stage 3–7 materials form nested subsets by ID.", "§4.1", q),
        95: ("Table 1. Archived screening counts. [PENDING: reconcile the initial count and recalculate downstream counts using explicit barriers.]", "Table 1 caption", q),
        96: ("4.2. Archived screening quantity", "§4.2 heading", q),
        97: ("Of the 8,006 structures in Stage 3, 572 (7.14%) had a reciprocal distance below 0.40 Å⁻¹ (Figure 4). A separate 25-structure benchmark summary reports a 0.57 eV mean absolute difference between the archived quantity treated as an energy and the explicit three-dimensional percolation barrier. The benchmark does not validate the distance cutoff as an energy cutoff.", "§4.2", "Stage 3 and barrier/data/BVSE_consistency_check.csv"),
        99: ("Figure 4. Distribution of the reciprocal-distance screening quantity in Stage 3. The vertical line marks the archived cutoff.", "Figure 4", q),
        101: ("The saved TabPFN baseline reports validation F1 of 0.8927 and test F1 of 0.9091 on distance-defined labels (Table 2 and Figure 5). The test ROC-AUC was 0.9974. These values describe the historical baseline.", "§4.3", "Saved TabPFN notebook outputs at 68d6041"),
        102: ("Table 2. Archived TabPFN baseline results on the 60/20/20 split. [PENDING: source for the training metrics.]", "Table 2", "Saved TabPFN notebook at 68d6041"),
        105: ("Figure 5. Test confusion matrix regenerated from the saved TabPFN baseline on the distance-defined labels. The original ROC probabilities were unavailable.", "Figure 5", "Saved TabPFN notebook at 68d6041"),
        106: ("Because only 7.14% of structures meet the distance cutoff, overall accuracy can be misleading. F1 summarizes precision and recall for the positive class. Where available, test average precision is reported in Table 3.", "§4.3", archive),
        107: ("4.4. Comparison of imbalance handling strategies", "§4.4", archive),
        108: ("The archived test scores for Random Forest and Logistic Regression were highest without weighting or oversampling, at F1 values of 0.8706 and 0.8372. The weighted and threshold-tuned configuration gave the highest archived test F1 for Gradient Boosting (0.8851), above its 20% SMOTE-NC result (0.8715) and unweighted result (0.8571). XGBoost tied at 0.8889 for weighted threshold tuning and SMOTE-NC. These are descriptive test scores for the recorded distance-defined labels.", "§4.4", archive),
        109: ("Table 3. Archived test scores. Conventional models used a 70/15/15 split and TabPFN baseline used 60/20/20. [PENDING: recompute all strategies on one split with verified labels and select them on validation F1.]", "Table 3 caption", archive),
        112: ("Figure 6 shows the conventional models’ archived test F1 across SMOTE-NC ratios. A 20% share gave the highest archived validation F1 among the three ratios for all four models. The observed changes quantify performance on this split. Their cause was not tested.", "§4.4", archive),
        113: ("The archived TabPFN threshold and SMOTE-NC scores were excluded from Table 3 and Figure 6 because the supplied benchmark does not establish their prediction provenance.", "§4.4", codes),
        116: ("Figure 6. Archived test F1 versus SMOTE-NC minority share for the four conventional models. The scores show the recorded sensitivity to ratio on this historical split.", "Figure 6", archive),
        118: ("Figure 7 ranks mode Mendeleev number and volume per atom first and second. Its panel title identifies XGBoost, while the earlier caption attributed it to TabPFN. We therefore describe it as archived XGBoost output and make no TabPFN feature-importance claim.", "§4.5", "Original Figure 7 and response to Reviewer 1.2"),
        120: ("Figure 7. Archived permutation-importance panel labeled XGBoost. The available panel does not verify a TabPFN feature ranking.", "Figure 7", "Original Figure 7"),
        121: ("4.6. Shortlisted solid-state electrolyte structures", "§4.6", q),
        122: ("The archived shortlist comprises 15 bromide structures and 13 distinct compositions. LiCaPrBr₆ and LiCaSmBr₆ each have a P4₂nm and a P6₃22 structure. The space groups in Tables 4 and 5 were derived from the supplied CIFs at a 0.01 Å symmetry tolerance.", "§4.6", "02_results/candidate_transport_checks.csv"),
        123: ("Table 4. Archived shortlist ranked by reciprocal distance. Asterisks mark legacy Arrhenius outputs, retained to document the archived calculation.", "Table 4 caption", q),
        126: ("The three σ* columns reproduce the archived arithmetic discussed in §3.3. Their input was the reciprocal distance, so the values cannot establish physical conductivities. ΔEₕᵤₗₗ is the signed M3GNet energy relative to the Materials Project hull.", "Table 4 note", "02_results/candidate_transport_checks.csv"),
        127: ("The presence of bromides in this shortlist reflects the archived selection. The dataset-wide prevalence of bromides under a genuine energy-barrier criterion remains unverified.", "§4.6", q),
        128: ("The reported molecular dynamics estimates are summarized in Table 5. Conductivities use lithium self-diffusion with the Nernst–Einstein relation.", "§4.7", md),
        129: ("Six of the 15 fits met the R² ≥ 0.98 criterion in structure-specific intervals. Reanalysis reproduced all six archived diffusivities, conductivities and R² values at the reported precision (Table S2). Figure S1 shows the regenerated MSD curves. Only LiCaTbBr₆, LiCaHoBr₆ and LiCaSmBr₆ passed the linearity cutoff in all three common windows (Table S3). Independent trajectories are needed to assess reproducibility.", "§4.7", refits),
        130: ("Table 5. Archived 300 K Arrhenius outputs (σ*) and CHGNet MD conductivity predictions. Fit-quality labels are the recorded categories based on the MSD fits.", "Table 5 caption", md),
        132: ("The 20–720 ps reference fit for mv-24017966 (Figure 8) gives 13.1668 mS cm⁻¹ at 300 K (R² = 0.99957). Fits over 20–500 ps and 100–720 ps give 13.1686 and 13.2070 mS cm⁻¹, changes of +0.014% and +0.305%, respectively. Fewer time origins contribute at long lags. Two nonoverlapping trajectory blocks fitted over 20–500 ps give 10.70 and 11.61 mS cm⁻¹. This block comparison describes within-run variation. Independent production runs are needed to estimate between-run uncertainty.", "§4.7", f"{refits} and two_block_diagnostics.csv"),
        134: ("Figure 8. Reconstructed time-origin-averaged lithium MSD for mv-24017966. The shaded interval marks the 20–720 ps reference fit. The CHGNet MD prediction is 13.2 mS cm⁻¹ at 300 K.", "Figure 8", refits),
        136: ("5.1. Scope of the screening comparison", "§5.1", q),
        137: ("BVSE calculations can map lithium pathways and estimate percolation barriers at lower cost than many dynamical methods [33]. Guo et al. reported underestimated lithium activation energies in benchmark calculations with a universal machine-learning potential [14]. The archived 8,006-material screen used reciprocal distance. A 0.20 Å BVlain rerun computed barriers for 7,211 records and failed for 795 because of unsupported BVSE species parameters or unavailable charge assignments. We therefore do not treat the full set as completely barrier-labeled. The 15 shortlisted CIFs also have separate 0.10 Å-grid 1D, 2D and 3D results.", "§5.1", f"{q}; bvse_results_retry.csv; bvlain_shortlist_fine.csv; Guo et al. [14]"),
        141: ("The observed feature rankings cannot be attributed to TabPFN until the original analysis or a reproducible replacement is available. A model trained on the historical labels describes the selection rule based on distance. Experimental conductivity and diffusion mechanisms are outside that target.", "§5.3", q),
        142: ("5.4. MD assessment and comparison with prior work", "§5.4", md),
        143: ("For the six accepted MD fits, the Spearman correlations between the 0.10 Å-grid BVlain percolation barriers and CHGNet MD conductivities are −0.30 for E₁ᴅ (exact two-sided permutation p = 0.60), −0.30 for E₂ᴅ (p = 0.60), and −0.17 for E₃ᴅ (p = 0.75; n = 6). These results do not show that BVSE ranking predicts the MD conductivities in this six-material subset. The earlier −0.43 correlation used reciprocal-distance screening values. The Nernst–Einstein estimate from self-diffusion omits cross-correlations between ions. The highest reported MD prediction, 13.2 mS cm⁻¹ for LiCaTbBr₆, comes from a single trajectory.", "§5.4", "bvlain_shortlist_fine.csv and 02_results/drive_md_refits/manuscript_fit_comparison.csv"),
        145: ("The archived screening retained 346 structures using the reciprocal-distance selection followed by further filters. The archived conventional-model table records unweighted test F1 of 0.8706 for Random Forest and 0.8372 for Logistic Regression. [PENDING: verify the full-dataset energy barriers, classifier comparisons and descriptor ranking before drawing conclusions about transport screening.]", "§6", f"{q}; {archive}"),
        146: ("Six of the 15 CHGNet MD trajectories met the selected linear-fit criterion. LiCaTbBr₆ gave the highest predicted conductivity in that set, 13.2 mS cm⁻¹ at 300 K, and varied by less than 0.31% across the three tested windows. In this six-material subset, the Spearman correlation between the calculated 3D BVSE barriers and predicted MD conductivities was −0.17 (exact two-sided permutation p = 0.75). This small subset does not show a positive BVSE-to-MD rank relationship. [PENDING: quantify between-run uncertainty and assess reproducibility with independent simulations.]", "§6", f"{refits}; bvlain_shortlist_fine.csv"),
        151: ("Competing Interests. The authors declare no financial or non-financial competing interests.", "Back matter", "Original declaration"),
        152: ("Data and Code Availability. The GitHub repository https://github.com/khub-crystalparadigm/novelelectrolyte contains the downstream screening data, the shortlisted CIFs, classification code and archived metrics, and the MD summary. The review branch contains the manuscript, reviewer responses, scripts, 8,006-row BVSE output with computed and failed status, failure summary, CIF manifest, shortlist barriers and recovered MD fit data in review_revision/.", "Back matter", "Repository and revision-workspace inventory"),
    }
    pending_rewrites = {
        9: [
            ("[PENDING: complete the full-dataset BVSE calculations and rerun the classifier analysis, including TabPFN and feature importance.]", "A 0.20 Å BVlain run computed barriers for 7,211 of 8,006 records; 795 failed for unsupported BVSE parameters or unavailable charge assignments, so complete energy-based labels are unavailable."),
            ("[PENDING: trajectory-based uncertainty and independent simulations.]", "The conductivities are single-trajectory estimates; between-run uncertainty is not measured."),
        ],
        16: [("[PENDING: regenerate the classifier labels and shortlist from explicit BVSE barriers for the full set.]", "Because 795 BVSE calculations failed, the archived classifier metrics and shortlist are described as distance-based rather than complete energy-label results.")],
        20: [("[PENDING: reproduce feature selection on training data and verify permutation importance on a fitted TabPFN model.]", "The archived code begins from a prepared 44-descriptor matrix, while Figure 7 is labeled XGBoost; the revision makes no TabPFN feature-importance claim.")],
        54: [("[PENDING: compute energy barriers and reapply an energy-based criterion.]", "These archived labels are distance-based and are not interpreted as migration-barrier labels.")],
        55: [("[PENDING: recover the exact element exclusion list and the filter implementation.]", "The source implementation was not recovered, so the retained count is reported as archived and the exact filter cannot be reproduced.")],
        57: [("[PENDING: document the voltage calculation and reference, including the origin of the discrete values in Stage 7.]", "The voltage calculation and reference could not be reconstructed; these are reported as archived filter inputs, not independently reproduced values.")],
        60: [("[PENDING: complete and audit the corresponding full-dataset BVSE calculations before assigning barrier-based labels to all 8,006 materials.]", "A 0.20 Å full-set calculation produced barriers for 7,211 records; 795 failed, primarily because BVlain lacks required species parameters or no standard charge assignment was available. Failed rows have no barrier labels, so this is not a complete full-set BVSE screen.")],
        69: [("[PENDING: establish a justified prefactor for recalculated barriers or omit the conductivity estimates.]", "No physical derivation for A was found; the reconstructed values document archived arithmetic only and are not interpreted as conductivity estimates.")],
        77: [("[PENDING: verify the original selection procedure and repeat selection on training data only after replacing the labels.]", "The archived code begins with a prepared matrix, so the feature-selection split cannot be verified; the revision makes no claim that selection used training data only.")],
        83: [("[PENDING: rerun model, ratio and threshold selection using a single split and validation F1 throughout.]", "Because archived SMOTE-NC ratio selection used test F1, these scores are historical results rather than an unbiased model-selection comparison.")],
        85: [("[PENDING: rerun on a shared 60/20/20 split with verified labels and record the TabPFN checkpoint.]", "The different splits and distance-based labels prevent a direct model-winner comparison; no common-split benchmark is claimed.")],
        86: [("[PENDING: recover the permutation-importance analysis and confirm the fitted model, evaluation split, scoring metric and repeats.]", "Original prediction and permutation-analysis files were not recovered; Figure 7 is identified only as archived XGBoost output.")],
        88: [("[PENDING: reassess the shortlist with full-dataset BVSE barriers.]", "This is the archived distance-based shortlist; the incomplete full-set rerun is not used to claim an energy-based ranking.")],
        90: [("[PENDING: verify the exact model checkpoint and equilibration settings and quantify uncertainty.]", "Recovered files establish the trajectory and fit-window data; independent runs and between-run uncertainty are unavailable, so only within-trajectory sensitivity is reported.")],
        95: [("[PENDING: reconcile the initial count and recalculate downstream counts using explicit barriers.]", "These are archived counts from the distance-based workflow; the incomplete BVSE rerun does not support replacement energy-based counts.")],
        102: [("[PENDING: source for the training metrics.]", "Training metrics are retained as reported in the archived notebook; raw predictions for independent reproduction were not recovered.")],
        109: [("[PENDING: recompute all strategies on one split with verified labels and select them on validation F1.]", "The table reports historical distance-label results on different archived splits and is not a common-split energy-label benchmark.")],
        145: [("[PENDING: verify the full-dataset energy barriers, classifier comparisons and descriptor ranking before drawing conclusions about transport screening.]", "The 7,211 computed barriers and 795 failures do not establish a complete energy-based screening or classifier result; conclusions are limited to the archived distance screen and the explicit shortlist.")],
        146: [("[PENDING: quantify between-run uncertainty and assess reproducibility with independent simulations.]", "Within-trajectory block comparison is descriptive; between-run uncertainty and independent-run reproducibility were not measured.")],
        152: [("[PENDING: deposit the verified barriers, scripts and supporting data with the final revision.]", "The review branch now contains the revised manuscript, reviewer response, scripts, 8,006-row BVSE table with computed and failed status, retry output, CIF manifest, fine-grid shortlist results and recovered MD data under review_revision/.")],
    }
    for idx, replacements in pending_rewrites.items():
        text, location, source = specs[idx]
        for marker, replacement in replacements:
            if marker not in text:
                raise ValueError(f"Missing draft note for paragraph {idx}: {marker}")
            text = text.replace(marker, replacement)
        specs[idx] = (text, location, source)
    for idx, (new, location, source) in specs.items():
        rewrite(p[idx], new, location, "Scientific audit and reviewer revision", source, upright=idx in (35, 36, 122, 126, 127))
    change_style(p[36], "MDPI_3.1_text", "§2.3")
    change_style(p[97], "MDPI_3.1_text", "§4.2")
    change_style(p[127], "MDPI_3.1_text", "§4.6")
    change_style(p[135], "MDPI_2.1_heading1", "§5")
    insert_after(p[36], "2.4. MD assessment of screened candidates", "MDPI_2.2_heading2")
    insert_after(p[127], "4.7. Molecular dynamics assessment", "MDPI_2.2_heading2")
    for idx, old, new in ((43, "[25]", "[24]"), (76, "[29]", "[28]")):
        patch_run(p[idx], old, new, "Methods citations", "Matched reference list", "Manuscript bibliography")
    for idx in (114,):
        if not p[idx].text.strip() and not p[idx]._p.xpath(".//w:drawing"):
            p[idx]._p.getparent().remove(p[idx]._p)
            record("Before Figure 6", "Empty heading", "", "Remove empty heading", "Original document")

    # Correct the sign in the native Word equation without replacing the fraction object.
    math = p[62]._p.xpath(".//m:oMath")[0]
    for node in math.iter(qn("m:t")):
        if node.text == "_E":
            node.text = "E"
            numerator = next(math.iter(qn("m:num")))
            native_run = deepcopy(node.getparent())
            native_run.find(qn("m:t")).text = "−"
            wpr = native_run.find(qn("w:rPr"))
            hi = OxmlElement("w:highlight")
            hi.set(qn("w:val"), "yellow")
            wpr.append(hi)
            numerator.insert(0, native_run)
            record("Equation (1)", "_", "−", "Correct the Arrhenius exponent sign", "Numerical reconstruction")
    comparison = (
        "Patent application CN112397779A reports a measured room-temperature conductivity of "
        "0.30 mS cm⁻¹ for Li₂CaBr₄ (Table 2, Example 17) [34]. Our 300 K CHGNet MD estimate for "
        "Cmmm Li₂CaBr₄ (mv-31101918) is 6.59 mS cm⁻¹, approximately 22 times the measured value. "
        "This estimate uses the 500–1200 ps fit. Each of the three common windows falls below the "
        "adopted R² threshold for this structure (Table S3). The patent gives no crystal-phase assignment "
        "for Example 17, so the two values can be compared at the composition level and phase equivalence "
        "remains undetermined."
    )
    comparison_p = insert_after(p[143], comparison, "MDPI_3.1_text")
    record("§5.4", "", comparison, "R2.4", f"CN112397779A [34], Table 2, Example 17, and {refits}")
    guo = (
        "In a separate computational study, Guo et al. report an M3GNet-based estimate of 418.8 mS cm⁻¹ at "
        "300 K for Li₂CaBr₄ (mv-20014595) in their Table 1 [14]. Our simulations add structure-specific "
        "CHGNet predictions for rare-earth bromides, including LiCaTbBr₆, whose conductivity changes by "
        "less than 0.31% across the tested fit windows. The two LiCaSmBr₆ structures (P4₂nm and P6₃22) "
        "yield different MSD-fit outcomes. A quantitative comparison of "
        "polymorph conductivities would require converged diffusion estimates for both phases."
    )
    insert_after(comparison_p, guo, "MDPI_3.1_text")
    record("§5.4", "", guo, "R2.6", "Guo et al. [14], Table 1 and CIF checks")
    patent = (
        "Shao, G.; Wang, Z.; Huang, Y.; Yu, Y.; Zhang, X.; Xu, H. Halogen fast ion conductor. "
        "Chinese Patent Application CN112397779A, 23 February 2021. "
        "https://patents.google.com/patent/CN112397779A/en."
    )
    ref = insert_after(p[187], patent)
    ref._p.insert(0, deepcopy(p[187]._p.pPr))
    record("Reference 34", "", patent, "Cite the primary experimental comparison", "CN112397779A")

    table1, table2, table3, t4, t5 = doc.tables[2:]
    for row, col, value in [(1, 2, "896,068"), (2, 3, "888,062"), (3, 0, "Distance screening"), (3, 1, "Reciprocal distance < 0.40 Å⁻¹"),
                            (5, 0, "Prior reporting check"), (5, 1, "Review in progress"),
                            (5, 2, "—"), (5, 3, "—")]:
        table_edit(table1, row, col, value, "Table 1", q)
    for row in range(1, 6):
        table_edit(table2, row, 1, "—", "Table 2", "Training metrics absent from archived notebook")
    entries = [(0, 3, "Tuned F1 (test)"), (0, 5, "Highest archived test F1"),
               (0, 6, "Test avg. precision†"), (1, 3, "—"), (1, 4, "—"),
               (1, 5, "—"), (1, 6, "—"), (2, 5, "Weighted + tuned / SMOTE-NC (tie)"),
               (3, 4, "0.8715"), (3, 5, "Weighted + tuned"), (4, 1, "0.8706"),
               (4, 5, "Unweighted"), (4, 6, "0.9731"), (5, 5, "Unweighted"), (5, 6, "0.9301")]
    for row, col, value in entries:
        table_edit(table3, row, col, value, "Table 3", archive)
    insert_after(p[110], "† Average precision corresponds to the displayed strategy. For the XGBoost tie, 0.9601 is for weighting plus threshold tuning and the archived SMOTE-NC average precision is 0.9703. Dashes indicate unavailable verified values.", "MDPI_3.1_text")
    record("Table 3 note", "", "Average precision and unavailable values", "Metric provenance", archive)

    for table, title in ((t4, "Table 4"), (t5, "Table 5")):
        table_edit(table, 0, 1, "Formula\n(space group)", title, "CIF symmetry audit")
        space = pd.read_csv(RESULTS / "candidate_transport_checks.csv").set_index("mv_id")["space_group"]
        for row in range(1, len(table.rows)):
            mv_id = table.cell(row, 0).text.replace(" ", "").strip()
            group = {"P4_2nm": "P4₂nm", "P6_322": "P6₃22", "Pa-3": "Pa−3"}.get(space[mv_id], space[mv_id])
            append(table.cell(row, 1).paragraphs[-1], f"\n{group}", f"{title} {mv_id}", "Add CIF-derived space group", "candidate_transport_checks.csv")
    table_edit(t4, 0, 2, "1/d\n(Å⁻¹)", "Table 4", q)
    for col, label in enumerate(("σ*₃₀₀K", "σ*₈₀₀K", "σ*₁₂₀₀K"), 3):
        table_edit(t4, 0, col, label, "Table 4", q)
    table_edit(t5, 0, 2, "σ* (300 K)", "Table 5", q)
    table_edit(t5, 0, 5, "log₁₀(σ*/σMD)", "Table 5", q)
    for table in (table1, table2, table3, t4, t5):
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell in table.rows[0].cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
        for row in table.rows:
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for idx in (95, 102, 109, 123, 130):
        p[idx].paragraph_format.keep_with_next = True
    for idx in (44, 73, 78, 98, 104, 115, 119, 133):
        p[idx].paragraph_format.keep_with_next = True
    widths = [0.89, 0.72, 0.40, 0.48, 0.41, 0.40, 0.26, 0.52, 0.44, 0.41, 0.36, 0.36]
    for column, width in zip(t4.columns, widths):
        column.width = Inches(width)
    for row in t4.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width)
            tc_pr = cell._tc.get_or_add_tcPr()
            margins = tc_pr.first_child_found_in("w:tcMar")
            if margins is None:
                margins = OxmlElement("w:tcMar")
                tc_pr.append(margins)
            for side in ("left", "right"):
                element = margins.find(qn(f"w:{side}"))
                if element is None:
                    element = OxmlElement(f"w:{side}")
                    margins.append(element)
                element.set(qn("w:w"), "42")
                element.set(qn("w:type"), "dxa")
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(8.5)
    record("Tables 1–5 and Figures 1–8", "", "Repeated table headers, intact rows and linked captions",
           "Keep data and captions readable across page breaks", "Word page-render check")
    for rel_id, rel in list(doc.part.rels.items()):
        if rel.is_external and "razorpay.com" in rel.target_ref:
            doc.part.drop_rel(rel_id)
            if rel_id in doc.part.rels:
                del doc.part.rels[rel_id]
            record("Table 4 header", "Unrelated external hyperlink", "", "Remove link and field", "Original Word relationships")

    for idx, asset, width in [(44, "figure1_screening.png", 3.0), (73, "figure2b_gap.png", 5.0),
                              (78, "figure3_correlation.png", 4.4), (98, "figure4_proxy.png", 5.0),
                              (104, "figure5_confusion.png", 3.7), (115, "figure6_archived_smote.png", 5.0),
                              (133, RESULTS / "drive_md_refits/mv-24017966_MSD_regenerated.png", 5.0)]:
        if p[idx]._p.xpath(".//w:drawing"):
            swap_image(doc, p[idx], asset, width)
    for cell, asset in zip((cell for row in doc.tables[1].rows for cell in row.cells
                            if cell._tc.xpath(".//w:drawing")), [f"figure2a_{j}.png" for j in range(1, 7)]):
        para = next(x for x in cell.paragraphs if x._p.xpath(".//w:drawing"))
        swap_image(doc, para, asset)
    for drawing in p[104]._p.xpath(".//w:drawing")[1:]:
        drawing.getparent().remove(drawing)
        record("Figure 5", "Archived ROC panel", "", "Numerical ROC probabilities unavailable", "Archived TabPFN notebook")

    draft = OUT / "Manuscript_DRAFT_not_for_submission.docx"
    doc.save(draft)
    count = lambda s: len(re.findall(r"\S+", s))
    return count(old_abstract), count(specs[9][0])


def reviewer_response(abstract_counts):
    doc = Document(ROOT / "Response to Reviewer's comments.docx")
    p = doc.paragraphs
    replies = [
        ("R1.1", 4, "The archived CSVs confirm the discrepancies. Random Forest’s unweighted F1 is 0.8706, correcting 0.8406, and exceeds weighting (0.8495) and 20% SMOTE-NC (0.8478). Logistic Regression’s unweighted F1 is 0.8372, above SMOTE-NC (0.8324). Gradient Boosting’s SMOTE-NC score is 0.8715, correcting 0.8736. It exceeds the unweighted score of 0.8571 and falls below weighting plus threshold tuning (0.8851). We corrected §4.4, Table 3, Figure 6 and §6. These are corrected archived comparisons, not results from a new shared-split run. The revised text reads, “The archived test scores for Random Forest and Logistic Regression were highest without weighting or oversampling, at F1 values of 0.8706 and 0.8372.”"),
        ("R1.2", 6, "We removed the unsupported density and band gap claims. The archived Figure 7 ranks mode Mendeleev number and volume per atom first and second. Its title identifies XGBoost, while the earlier caption identified TabPFN. We now label it as archived XGBoost output and make no TabPFN feature-importance claim. The Abstract, §§3.7 and 5.3, and Conclusions no longer attribute the ranking to TabPFN."),
        ("R1.3", 7, "We recovered the input file of 8,006 records and 169 columns. The archived code starts with the prepared 44-descriptor matrix, so the original feature-selection procedure cannot be established from the available code. The historical SMOTE-NC runs resampled training rows but selected ratios using test F1, not validation F1. The recorded validation F1 favors 20% for all four conventional models. We state these limits and do not claim the original feature selection was training-only."),
        ("R1.4", 8, "Reconstruction gives a common assumed A of approximately 1.0 × 10⁴ S K cm⁻¹ and reproduces the archived 300, 800 and 1200 K columns. Applying a tenfold higher or lower A changes conductivity tenfold in the same direction. No physical calibration for A was documented, and the archived input is reciprocal distance rather than an energy barrier. We state in §3.3 that this reconstruction is not a physical conductivity estimate and supplies no barrier or calibration for A."),
        ("R1.5", 9, "We recovered the six trajectories, regenerated the lithium MSD curves (Figure S1) and reproduced the original diffusivities, conductivities and R² values (Table S2). We applied the same three windows to all six trajectories and report the results in Table S3. Three structures meet the adopted linearity cutoff across all three windows. We report within-trajectory block variability for LiCaTbBr₆ in §4.7. R² and the two-block diagnostic do not establish convergence or between-run uncertainty."),
        ("R1.6", 10, "We corrected LGPS to Li₁₀GeP₂S₁₂ and aligned the pymatgen, Matminer and CHGNet citations to references [24], [28] and [32]. We checked in-text citation numbering against the bibliography; first use now proceeds from [1] through [34]. We also corrected related-work citations, merged headings, model names and typographical errors. The edits are indexed in the change log."),
        ("R2.1", 14, "We revised the claim throughout. The Introduction reads, “mv-24017966 (LiCaTbBr₆) gave the highest conductivity predicted by CHGNet molecular dynamics among the 15 simulated structures and is a candidate for further checks.” §§4.7 and 5.4, Figure 8 and the Conclusions refer to the value as a prediction from one trajectory."),
        ("R2.2", 15, "We refitted the MSD reconstructed from the recovered mv-24017966 trajectory. At 300 K the 20–720 ps fit gives 13.1668 mS cm⁻¹ (R² = 0.99957). The 20–500 ps fit gives 13.1686 mS cm⁻¹ (R² = 0.99951), a +0.014% change. The 100–720 ps fit gives 13.2070 mS cm⁻¹ (R² = 0.99948), a +0.305% change. We updated §4.7, Figure 8 and Table S3. These comparisons assess fit-window sensitivity within the recovered run."),
        ("R2.3", 16, "The Arrhenius reconstruction used a common assumed prefactor A = 1.0 × 10⁴ S K cm⁻¹; it was not independently calibrated. We clarified that the archived screening input is reciprocal distance, so those reconstructed values are not physical BVSE-based conductivity estimates. The original −0.43 correlation likewise used that reciprocal-distance proxy. We recalculated the rank comparison using explicit BVlain percolation barriers from the 0.10 Å-grid calculations for all 15 shortlisted structures. For the six accepted MD fits, the E₁ᴅ, E₂ᴅ and E₃ᴅ Spearman correlations with MD conductivity are −0.30 (exact two-sided permutation p = 0.60), −0.30 (p = 0.60) and −0.17 (p = 0.75), respectively. We revised §5.4 to report these comparisons and state that they do not show support for BVSE ranking by MD in this six-material subset. The self-diffusion Nernst–Einstein estimate omits ion cross-correlations."),
        ("R2.4", 17, "We added the comparison in §5.4. Table 2, Example 17 of Chinese patent application CN112397779A [34] reports 0.30 mS cm⁻¹ measured at room temperature for Li₂CaBr₄. Our 300 K CHGNet MD estimate for Cmmm Li₂CaBr₄ (mv-31101918) is 6.59 mS cm⁻¹, approximately 22 times the measured value. This estimate uses the 500–1200 ps MSD fit, and none of the three common windows passes the adopted R² threshold for this structure. The patent provides no crystal-phase assignment for Example 17. The compositions match and the phase equivalence cannot be established."),
        ("R2.5", 18, "We reconciled Table 3 and the Conclusions with the detailed archives. See R1.1 for the corrected values and Figure 6. The Random Forest comparator is the archived unweighted F1 of 0.8706."),
        ("R2.6", 19, "The corresponding lists are now Tables 4 and 5. LiCaPrBr₆ (mv-24017948 and mv-24114771) and LiCaSmBr₆ (mv-24017957 and mv-24114780) each occur in P4₂nm and P6₃22 forms. Guo et al. report 130 candidate materials using a universal machine-learning interatomic potential and a tree-based model [14]. Our contribution is complementary: CHGNet-MD predictions for the shortlisted rare-earth bromide structures and their structure-specific MSD outcomes, including different fit outcomes for the two LiCaSmBr₆ polymorphs. We do not claim these compositions or structures are first reported by us. A quantitative polymorph conductivity comparison would require converged diffusion estimates for both structures."),
        ("R2.7", 20, f"We shortened the Abstract from {abstract_counts[0]} to {abstract_counts[1]} words, counted as whitespace-delimited tokens including draft markers. It now describes the distance-based selection and distinguishes the reported MD prediction from the analyses still required."),
        ("R2.8", 21, "We regenerated Figures 1–6 using available numeric inputs and rebuilt Figure 8 from the recovered trajectory. Figure 5 gives the reconstructed confusion matrix, Figure 6 shows the four conventional models with traceable scores, and Figure S1 provides the additional MSD curves. We rendered the revised manuscript at page size and checked figure labels for legibility. Figure 7 is identified as archived XGBoost output and is not presented as verified TabPFN output."),
    ]
    for reviewer in (p[3], p[13]):
        insert_after(reviewer, "Thank you for the detailed review and for identifying issues in the methods and results.", "Normal")
    for label, idx, text in replies:
        anchor = p[5] if idx == 4 else p[idx]
        para = insert_after(anchor, style="Normal")
        if idx != 4:
            para.add_run("Response: ").bold = True
        para.add_run(f"{label}  ")
        for part in re.split(r"(\[PENDING:.*?\])", text):
            run = para.add_run(part)
            if part.startswith("[PENDING:"):
                mark(run)
    insert_after(p[0], "Draft location references point to the current revised manuscript and may change if the final layout changes.", "Normal")
    doc.save(OUT / "Response_to_Reviewers.docx")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    abstract_counts = manuscript()
    reviewer_response(abstract_counts)
    (AUDIT / "word_edit_log.json").write_text(
        json.dumps({"abstract_words_old_new": abstract_counts, "changes": LOG}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
