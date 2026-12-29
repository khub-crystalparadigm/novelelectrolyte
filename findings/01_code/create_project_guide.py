from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "findings" / "04_deliverables" / "Research_Workflow_and_Reviewer_Revision_Guide.docx"


def cell_text(cell, value, bold=False, size=8.5, color=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(str(value))
    r.bold = bold
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def make_table(doc, headers, rows, size=8.5):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for j, h in enumerate(headers):
        cell_text(t.rows[0].cells[j], h, True, size, "FFFFFF")
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "24476B")
        t.rows[0].cells[j]._tc.get_or_add_tcPr().append(shd)
    trpr = t.rows[0]._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    trpr.append(repeat)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, value in enumerate(row):
            cell_text(cells[j], value, False, size)
            if i % 2:
                shd = OxmlElement("w:shd")
                shd.set(qn("w:fill"), "F1F5F8")
                cells[j]._tc.get_or_add_tcPr().append(shd)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return t


def labelled(doc, label, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    p.add_run(label).bold = True
    p.add_run(text)


doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(.7)
sec.bottom_margin = Inches(.7)
sec.left_margin = Inches(.78)
sec.right_margin = Inches(.78)
for name in ("Normal", "Body Text", "List Bullet", "List Number"):
    st = doc.styles[name]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10.5)
    st.paragraph_format.line_spacing = 1.08
    st.paragraph_format.space_after = Pt(5)
for name, size in (("Title", 21), ("Heading 1", 15), ("Heading 2", 11.5)):
    st = doc.styles[name]
    st.font.name = "Times New Roman"
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = RGBColor(31, 62, 92)
    st.paragraph_format.keep_with_next = True
footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer.add_run("Research workflow and reviewer revision guide  |  ").font.size = Pt(9)
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
footer._p.append(field)

p = doc.add_paragraph(style="Title")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Research Workflow and Reviewer Revision Guide")
p = doc.add_paragraph("Dataset, screening, machine learning, BVSE, MD and reviewer response")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph("Prepared from the connected project files and current review branch")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_heading("Executive summary", level=1)
doc.add_paragraph(
    "The project contains two related but distinct analyses. The original 8,006-material classifier and shortlist used a reciprocal-distance proxy, 1/min_distance; this is not a BVSE migration barrier. In response to review, a separate BVlain calculation produced 1D, 2D and 3D barriers for 7,211 of the 8,006 structures. The remaining 795 failed and have no barrier labels. Fine-grid BVlain calculations were also made for the 15 previously shortlisted CIFs. The historical classifier was not retrained on this partial BVSE set."
)
doc.add_paragraph(
    "The 15 candidates came from the archived 346-record pool, not from an ML classifier or a new full-dataset BVSE ranking. CIF checks, shortlist BVlain calculations and CHGNet molecular dynamics were then used to assess these materials. Six recovered MD trajectories were refit. The available evidence does not establish independent-run uncertainty or a complete BVSE-ranked dataset."
)
make_table(doc, ["Question", "Current evidence-based answer"], [
    ("Was the old ML trained on BVSE?", "No. It learned labels based on reciprocal distance. Its metrics are proxy-label results."),
    ("Did BVlain calculate migration barriers?", "Yes, for 7,211 structures at 0.20 Å, and for all 15 shortlisted structures at 0.10 Å. 795 full-set calculations failed."),
    ("Do BVSE results confirm the old ranking?", "No. The six-fit BVSE-to-MD rank correlations are weak and not statistically significant."),
    ("Was a replacement ML model trained?", "No. There is no complete energy-labeled set, and no new BVSE-label classifier result is claimed."),
    ("Where is the current package?", "In review_revision/ on the GitHub review branch, with the manuscript, response, supplement, code, available data and run package."),
])

doc.add_heading("1. Dataset source and screening funnel", level=1)
doc.add_paragraph(
    "The workflow began from a Matterverse export of inorganic materials and calculated descriptors. The supplied export has 896,068 unique IDs. The old repository README says 896,069, a one-entry discrepancy. The connected project stores the original spreadsheet export at additional data/reference/initial_material_database_export.csv. The Git checkout links to the shared spreadsheet. Later-stage files and the 8,006-row model input are present. The local Stage 1 and Stage 2 CSVs are incomplete, so their counts are available but their exact filter implementations cannot be reconstructed from local rows."
)
make_table(doc, ["Stage", "Retained", "Removed from prior stage", "% retained", "Filter / evidence"], [
    ("Initial export", "896,068", "—", "—", "Matterverse export; README discrepancy is 1 record."),
    ("Stage 1", "71,740", "824,328", "8.01%", "Archived count. Full source rows and exact recipe are not locally available."),
    ("Stage 2", "38,510", "33,230", "53.68%", "Archived count. Exact early-stage operations are not recoverable."),
    ("Stage 3", "8,006", "30,504", "20.79%", "Stability, mechanical and band-gap screen. Manuscript reports E_hull < 30 meV/atom, G > 8.4 GPa, G/K < 0.7, and band gap > 3 eV."),
    ("Stage 4", "572", "7,434", "7.14%", "Reciprocal-distance proxy < 0.40 Å⁻¹; equivalent to stored distance > 2.5 Å."),
    ("Stage 5", "522", "50", "91.26%", "Element filter. Archive describes radioactive/non-redox exclusions; exact element list and implementation were not recovered."),
    ("Stage 6", "507", "15", "97.13%", "Metal probability < 0.10."),
    ("Stage 7", "346", "161", "68.24%", "Recorded electrochemical limits: oxidation > 3.2 V and reduction < 1.5 V. Voltage calculation/reference could not be reconstructed."),
    ("Shortlist", "15", "331 from Stage 7", "4.34%", "Archived distance-selected candidates for follow-up; not a new full-dataset BVSE ranking."),
], size=8)
doc.add_paragraph(
    "Stage counts are historical pipeline counts, not a new end-to-end reproduction from the raw export. The available records audit the Stage 3–7 IDs and show that the 8,006 distance labels match the stored criterion. The starting export is available locally. The missing early filter implementations limit reconstruction."
)
doc.add_paragraph("Overall, 346/896,068 (0.0386%) remained after Stage 7, and 15/896,068 (0.00167%) were shortlisted for the reported candidate follow-up.")

doc.add_heading("2. Feature matrix and exact model inputs", level=1)
doc.add_paragraph(
    "The prepared full feature file is described as 169 columns. The actual archived tabpfn/training_dataset.csv contains 47 columns: material ID, formula, 44 descriptors and the label. Those 44 descriptors are the classifier inputs. The model input excludes estimated_barrier, min_distance and the archived conductivity columns. The target label is separate from the 44 inputs."
)
doc.add_paragraph(
    "The feature workflow reports Matminer/MAGPIE compositional summaries and structural descriptors. The archived methods report zero-variance removal and a Pearson correlation cutoff |r| > 0.75. The original selection code was not recovered; the available model code begins with a prepared matrix. Therefore, the feature-selection order and whether it used training data only cannot be verified."
)
feature_rows = [
    ("1", "nsites", "Basic / thermodynamic"),
    ("2", "E_hull-m (eV/atom)", "Basic / thermodynamic"),
    ("3", "Form. Energy E_f (eV/atom)", "Basic / thermodynamic"),
    ("4", "Band Gap E_g (eV)", "Basic / thermodynamic"),
    ("5", "Bulk Modulus K (GPa)", "Basic / thermodynamic"),
    ("6", "Metal Prob.", "Basic / thermodynamic"),
    ("7", "density", "Basic / thermodynamic"),
    ("8", "vpa", "Basic / thermodynamic"),
    ("9", "packing fraction", "Basic / thermodynamic"),
    ("10", "spacegroup_num", "Crystal structure"),
    ("11", "is_centrosymmetric", "Crystal structure"),
    ("12", "mean absolute deviation in relative bond length", "Geometry"),
    ("13", "max relative bond length", "Geometry"),
    ("14", "minimum neighbor distance variation", "Geometry"),
    ("15", "maximum neighbor distance variation", "Geometry"),
    ("16", "avg_dev neighbor distance variation", "Geometry"),
    ("17", "MagpieData minimum Number", "MAGPIE"),
    ("18", "MagpieData maximum Number", "MAGPIE"),
    ("19", "MagpieData maximum MendeleevNumber", "MAGPIE"),
    ("20", "MagpieData mode MendeleevNumber", "MAGPIE"),
    ("21", "MagpieData maximum MeltingT", "MAGPIE"),
    ("22", "MagpieData maximum CovalentRadius", "MAGPIE"),
    ("23", "MagpieData minimum Electronegativity", "MAGPIE"),
    ("24", "MagpieData maximum Electronegativity", "MAGPIE"),
    ("25", "MagpieData minimum NsValence", "MAGPIE"),
    ("26", "MagpieData maximum NdValence", "MAGPIE"),
    ("27", "MagpieData mean NdValence", "MAGPIE"),
    ("28", "MagpieData maximum NValence", "MAGPIE"),
    ("29", "MagpieData avg_dev NValence", "MAGPIE"),
    ("30", "MagpieData mode NsUnfilled", "MAGPIE"),
    ("31", "MagpieData maximum NpUnfilled", "MAGPIE"),
    ("32", "MagpieData avg_dev NpUnfilled", "MAGPIE"),
    ("33", "MagpieData mode NpUnfilled", "MAGPIE"),
    ("34", "MagpieData maximum NdUnfilled", "MAGPIE"),
    ("35", "MagpieData maximum NfUnfilled", "MAGPIE"),
    ("36", "MagpieData minimum NUnfilled", "MAGPIE"),
    ("37", "MagpieData maximum NUnfilled", "MAGPIE"),
    ("38", "MagpieData mean NUnfilled", "MAGPIE"),
    ("39", "MagpieData maximum GSbandgap", "MAGPIE"),
    ("40", "MagpieData maximum GSmagmom", "MAGPIE"),
    ("41", "MagpieData avg_dev SpaceGroupNumber", "MAGPIE"),
    ("42", "minimum CN_VoronoiNN", "Coordination"),
    ("43", "maximum CN_VoronoiNN", "Coordination"),
    ("44", "mean CN_VoronoiNN", "Coordination"),
]
make_table(doc, ["No.", "Exact feature name", "Family"], feature_rows, size=8)

doc.add_heading("3. Classifier target, models and outputs", level=1)
doc.add_paragraph(
    "The positive class is 572/8,006 (7.14%); the negative class is 7,434/8,006 (92.86%). The historical label was derived from the reciprocal-distance quantity and a 0.40 Å⁻¹ threshold. It was once described as a low-barrier or fast-conductor label, but it is not measured activation energy and is not a BVSE result. For the 15 CIFs, min_distance matched the shortest periodic Li–Br separation. That distance check does not make the reciprocal distance a migration barrier."
)
make_table(doc, ["Model", "Recorded input settings", "Outputs"], [
    ("TabPFN", "44 descriptors; archived baseline used 60/20/20 split, seed 42. Cloud model path/token required; checkpoint is not bundled.", "Probability and proxy class; historical baseline metrics. No verified feature-importance rerun."),
    ("XGBoost", "44 descriptors; 100 estimators, learning rate 0.1, max depth 5, seed 42. Weighted version uses negative/positive training ratio.", "Probability, class label, precision, recall, F1, ROC-AUC and average precision."),
    ("Random Forest", "44 descriptors; 100 trees, max depth 10, seed 42; weighted version uses balanced class weights.", "Same binary classification outputs and metrics."),
    ("Gradient Boosting", "44 descriptors; 100 estimators, learning rate 0.1, depth 4, seed 42; balanced sample weights for weighted version.", "Same binary classification outputs and metrics."),
    ("Logistic Regression", "44 descriptors; standard scaling, max_iter 1,000, seed 42; weighted version uses balanced class weights.", "Same binary classification outputs and metrics."),
], size=8)
doc.add_paragraph(
    "The conventional historical results used a 70/15/15 split; the archived TabPFN baseline used 60/20/20. The held-out samples differ, so the results are not a common-split model ranking. The revised manuscript reconciles the archived scores but does not claim a new BVSE-label classifier run."
)

doc.add_heading("4. Precision and class balancing", level=1)
doc.add_paragraph("Precision = TP/(TP+FP). It asks: of the structures predicted positive, how many are positive according to the chosen label? Recall = TP/(TP+FN). F1 is the harmonic mean of precision and recall. Average precision summarizes the precision–recall curve over thresholds; it is not precision at a single threshold.")
doc.add_paragraph("Example: the archived TabPFN baseline table reports test precision 90.52%, recall 91.30% and F1 90.91%. These percentages describe the reciprocal-distance proxy class on that historical split, not prediction of true BVSE barriers.")
for s in [
    "Class weighting changes the training loss so minority errors have greater influence. XGBoost uses scale_pos_weight; Random Forest and Logistic Regression use balanced class weights; Gradient Boosting receives balanced sample weights. Recall can rise while precision falls because the model predicts more positives.",
    "Threshold tuning changes the probability cutoff used to make a class decision. The archived conventional workflow scanned 0.05–0.95 in 0.05 steps and selected weighted-model thresholds using validation F1. This changes the decision rule, not the physical meaning of the label.",
    "SMOTE-NC creates synthetic minority examples for mixed continuous/categorical data. It was applied to training rows at nominal positive shares 20%, 30% and 40%. Categorical fields included spacegroup_num, is_centrosymmetric and selected MAGPIE mode/unfilled features. The historical summary selected ratios using test F1, so those values are descriptive and can be optimistic.",
]:
    doc.add_paragraph(s, style="List Bullet")
doc.add_paragraph("No method named “modency” appears in the project files. Since the question mentions class balancing, this guide explains SMOTE-NC, the balancing method that is documented. If “modency” means another method, it is not present in this package.")

doc.add_heading("5. Historical classifier scores", level=1)
make_table(doc, ["Model", "Unweighted F1", "Weighted F1", "Threshold-tuned F1", "SMOTE-NC F1", "Scope"], [
    ("TabPFN", "0.9091", "N/A", "Not retained in comparison", "Not retained in comparison", "Proxy-label baseline; separate 60/20/20 split."),
    ("XGBoost", "0.8864", "0.8632", "0.8889", "0.8889", "Proxy-label archive metrics."),
    ("Gradient Boosting", "0.8571", "0.8556", "0.8851", "0.8715", "Proxy-label archive metrics."),
    ("Random Forest", "0.8706", "0.8495", "0.8353", "0.8478", "Proxy-label archive metrics."),
    ("Logistic Regression", "0.8372", "0.7830", "0.8315", "0.8324", "Proxy-label archive metrics."),
], size=8)
doc.add_paragraph("The old scores were not replaced by new BVSE-model scores. Their table values were reconciled from archived outputs and relabeled as proxy-label results. No shared-split retraining on the 7,211 successful BVSE records has been performed.")

doc.add_heading("6. Candidate shortlist and physical analyses", level=1)
doc.add_paragraph("The 15 CIFs were shortlisted from the archived 346-record pool using the stored distance criterion. The classifiers did not select these 15. The list represents 13 distinct compositions; LiCaPrBr₆ and LiCaSmBr₆ each occur in two polymorphs.")
make_table(doc, ["Material ID", "Composition", "Space group"], [
    ("mv-31101918", "Li₂CaBr₄", "Cmmm"), ("mv-24017948", "LiCaPrBr₆", "P4₂nm"),
    ("mv-24017951", "LiCaNdBr₆", "P4₂nm"), ("mv-28939943", "Cs₂LiNdBr₆", "Pa−3"),
    ("mv-24017957", "LiCaSmBr₆", "P4₂nm"), ("mv-24017966", "LiCaTbBr₆", "P4₂nm"),
    ("mv-28935965", "Rb₂LiDyBr₆", "Pa−3"), ("mv-28939940", "Cs₂LiPrBr₆", "Pa−3"),
    ("mv-24114771", "LiCaPrBr₆", "P6₃22"), ("mv-24115773", "SrLiNdBr₆", "P6₃22"),
    ("mv-24116349", "BaLiHoBr₆", "P6₃22"), ("mv-24114780", "LiCaSmBr₆", "P6₃22"),
    ("mv-24115779", "SrLiSmBr₆", "P6₃22"), ("mv-24017969", "LiCaDyBr₆", "P4₂nm"),
    ("mv-24017972", "LiCaHoBr₆", "P4₂nm"),
], size=8)
doc.add_paragraph("Candidate analysis included CIF formula/site/symmetry checks, BVlain percolation barriers, and CHGNet MD. Only six original MSD trajectories were recovered and refit. Do not say the classifier ran only on the final 15; it was an 8,006-row proxy-label classification experiment.")

doc.add_heading("7. BVSE, 1D/2D/3D and the naming issue", level=1)
doc.add_paragraph("The original manuscript is titled “Multistage BVSE–Machine Learning Screening and Molecular Dynamics Validation for Solid-State Electrolyte Discovery.” Its abstract attributes 572 selections to barriers below 0.40 eV and calls the 15 shortlisted structures the lowest-barrier candidates. The archived labels instead follow a reciprocal-distance rule. The current draft is titled “Multistage Screening and Molecular Dynamics Assessment of Lithium Solid-State Electrolytes.” This title describes both the original selection and the scope of the single-trajectory MD estimates.")
doc.add_paragraph("In BVlain, 1D, 2D and 3D describe the dimensionality/connectivity of percolating lithium migration pathways on the energy landscape. The outputs are barriers in eV for each pathway dimensionality. They are not the number of model features or classes. The old reciprocal-distance label had no pathway dimensionality.")
doc.add_paragraph("Full-set BVlain settings: version 0.25.1, Li⁺, 10 Å cutoff, k=100, f=0.74, softBV covalent radii disabled, 5 eV search limit. At 0.20 Å, 7,211 rows computed 1D/2D/3D barriers. After retry, 795 remained failed: 693 missing Pm parameters, 40 missing H parameters, 56 without a standard charge-balanced oxidation assignment, and 6 other element/charge lookup errors. No barrier labels were assigned to failures. The 15 shortlisted CIFs have separate 0.10 Å results.")
doc.add_paragraph("For six accepted MD fits, the 0.10 Å BVlain barriers have Spearman correlations with MD conductivity of −0.30 for 1D (p=0.60), −0.30 for 2D (p=0.60), and −0.17 for 3D (p=0.75). These results do not support a positive BVSE-to-MD rank relationship in this small subset. The earlier −0.43 used reciprocal distance, not BVSE barriers.")

doc.add_paragraph("Matching the original selections by material ID gives a direct comparison. Of the 572 structures selected at 1/d < 0.40 Å⁻¹, 551 have a completed 0.20 Å-grid BVlain result. Only 33 of those have E₃ᴅ < 0.40 eV. The other 518 have E₃ᴅ ≥ 0.40 eV, and 21 selected structures lack a result. Another 335 structures outside the original selection meet this 3D barrier criterion. This comparison evaluates the screening rule. Classifier precision in Table 2 concerns a different question.")
doc.add_paragraph("Reviewer 2 compared the six conductivity ranks printed in the original table and reported ρ = −0.43. Both quantities in that comparison were presented as conductivities, so agreement would imply a positive association. The revision compares explicit barriers with MD conductivity, for which lower barrier would instead suggest higher conductivity. With six fits the observed association is weak. Neither reviewer identifies 1/d as the source of the original labels, requests a complete BVSE rerun, or alleges fabrication. The label audit and added BVlain calculations are corrections initiated by the authors during revision.")

doc.add_heading("8. Molecular dynamics parameters and outputs", level=1)
doc.add_paragraph("Reported CHGNet MD used a fixed-volume cell at 300 K, a 2 fs time step, Berendsen thermostat with 100 fs coupling, and a reported 50 ps equilibration. Six recovered production trajectories each contain 6,001 frames at 0.2 ps intervals (1.2 ns). Analysis used unwrapped coordinates and time-origin-averaged lithium MSD. The 3D self-diffusion coefficient is fitted MSD slope divided by six. Conductivity is estimated by Nernst–Einstein using Li⁺ number density; it omits cross-correlations between ions.")
doc.add_paragraph("Six of 15 structure-specific MSD fits met R²≥0.98. Three structures passed this cutoff in all three common windows. LiCaTbBr₆ gives 13.1668 mS cm⁻¹ for 20–720 ps, 13.1686 for 20–500 ps (+0.014%), and 13.2070 for 100–720 ps (+0.305%). Two nonoverlapping 20–500 ps blocks gave 10.70 and 11.61 mS cm⁻¹. This is descriptive within-run variation, not independent-run uncertainty.")
doc.add_paragraph("For Li₂CaBr₄, the CHGNet MD estimate is 6.59 mS cm⁻¹ versus 0.30 mS cm⁻¹ in the cited patent, about 22 times higher. The patent does not specify the phase, and this candidate fails the R² cutoff in all three common windows. This is a composition-level comparison, not phase-matched validation.")

doc.add_heading("9. Reviewer comments: request, issue, revision and present claim", level=1)
review_rows = [
    ("R1.1", "Reconcile classifier/class-imbalance scores.", "Conflicting archived values and figures; labels were distance-based.", "Corrected Table 3/captions; kept historical scope explicit.", "Proxy-label metrics, not BVSE prediction scores."),
    ("R1.2", "Support feature-importance and density/band-gap claims.", "Figure 7 title said XGBoost, old caption said TabPFN; source analysis unavailable.", "Removed unsupported claims; identify Figure 7 as archived XGBoost.", "No verified TabPFN feature-importance result."),
    ("R1.3", "Explain feature selection and oversampling leakage.", "Prepared 44-feature matrix only; provenance missing; SMOTE ratio used test F1.", "Disclosed both limitations; no training-only provenance claim.", "Historical tuning is descriptive and potentially optimistic."),
    ("R1.4", "Justify Arrhenius prefactor and extrapolation.", "Proxy was treated as activation energy; A lacked physical calibration.", "Report common assumed A≈1.0×10⁴ S K cm⁻¹ and remove physical interpretation.", "Archived σ* values are arithmetic reconstructions, not validated conductivity."),
    ("R1.5", "Show six MSD fits and assess windows/uncertainty.", "Fit intervals varied; only single trajectories available.", "Reproduced windows, added three common windows and a two-block check.", "Within-run sensitivity only; no independent-run uncertainty."),
    ("R1.6", "Fix formula, citations and typos.", "LGPS formula and citation mappings were wrong/inconsistent.", "Corrected formula and references; checked first-use numbering 1–34.", "Edits are logged in the draft change record."),
    ("R2.1", "Do not call LiCaTbBr₆ validated.", "13.2 mS cm⁻¹ came from one CHGNet MD trajectory.", "Rephrased as the highest prediction among 15 simulated structures.", "Computational prediction and candidate for further checks."),
    ("R2.2", "Refit LiCaTbBr₆ with two alternate windows.", "R² alone did not test window sensitivity.", "Report 20–720, 20–500 and 100–720 ps values.", "13.1668, 13.1686, 13.2070 mS cm⁻¹; +0.014%, +0.305%."),
    ("R2.3", "Give A and qualify BVSE/MD correlation.", "Earlier ρ=−0.43 used distance proxy, not BVSE.", "Replace with explicit 0.10 Å 1D/2D/3D BVlain comparisons for six fits.", "ρ=−0.30, −0.30, −0.17; p=.60, .60, .75."),
    ("R2.4", "Compare Li₂CaBr₄ with 0.30 mS cm⁻¹ measurement and discuss phase.", "No phase assignment in patent; candidate common-window fits weak.", "Add ~22× comparison and both caveats.", "Composition-level comparison; phase equivalence unknown."),
    ("R2.5", "Correct model table and conclusions.", "Table/Figure values conflicted with detailed archive.", "Reconciled values and captions.", "All remain proxy-label scores."),
    ("R2.6", "Identify duplicate compositions and contribution vs Guo et al.", "15 entries represent 13 formulas; Pr and Sm polymorph pairs.", "Name the pairs; describe complementary CHGNet-MD results, not first discovery.", "Polymorph conductivity comparison needs converged fits."),
    ("R2.7", "Shorten abstract.", "Original abstract was 239 words.", "Reduced to 152 words.", "Separates proxy screen, partial BVSE and MD prediction."),
    ("R2.8", "Improve figure legibility.", "Small text and inconsistent Figure 7 attribution.", "Regenerated Figures 1–6, 8 and S1; rendered at page size.", "Figure 7 remains clearly labeled archived XGBoost."),
]
make_table(doc, ["Comment", "Reviewer asked", "Issue found", "Revision", "What we say now"], review_rows, size=7.5)

doc.add_heading("10. What was wrong and why the revision is not a hidden method swap", level=1)
make_table(doc, ["Earlier problem", "Correction", "Meaning"], [
    ("Reciprocal distance described as BVSE/activation barrier.", "State 1/min_distance in Å⁻¹; distinguish later BVlain results.", "Old classifier and shortlist are proxy-based."),
    ("Proxy put into Arrhenius equation as Eₐ.", "Document assumed A and arithmetic; withdraw physical interpretation.", "Legacy conductivity columns are not validated transport results."),
    ("ML scores implied physical transport prediction.", "Label as archived classification of proxy labels.", "No BVSE model precision or physical feature importance is claimed."),
    ("Inconsistent model values/splits and Figure 7 source.", "Reconcile scores, distinguish splits, identify XGBoost panel.", "No common-split winner claim; no TabPFN importance claim."),
    ("SMOTE ratios selected using test F1; feature selection provenance missing.", "Disclose these limitations.", "Historical scores are descriptive."),
    ("LiCaTbBr₆ called validated/converged.", "Call it single-trajectory prediction; add window refits.", "Window stability does not replace independent runs."),
    ("BVSE rerun had failures; manuscript status stale.", "Report 7,211 successes/795 failures and update status text.", "No complete full-set barrier labels."),
    ("Initial-count table arithmetic mismatch.", "Correct 896,068 initial records and 888,062 removed before 8,006 remain.", "Table now agrees with supplied export count."),
], size=8)
doc.add_paragraph("The coherent account is: original distance-based screening and proxy-label ML; reviewer-triggered explicit BVlain follow-up; reanalysis of existing MD trajectories from the archived shortlist; and revised claims that distinguish these stages. The new calculations are not silently substituted for the original labels.")

doc.add_heading("11. What is in the project kit", level=1)
make_table(doc, ["Folder", "Contents and limits"], [
    ("findings/04_deliverables/", "Manuscript, point-by-point response, supplement, change log, comment map and this guide."),
    ("findings/02_results/ and findings/03_supplementary/", "Full BVSE table/status, retry/failure summary, CIF manifest, fine-grid shortlist data, transport checks, six MSD files/plots and fit tables."),
    ("findings/01_code/", "BVlain runner, CHGNet runner/smoke code, MSD refit, audit, document builder and verifier."),
    ("git/novelelectrolyte/review_revision/", "Organized branch copy of manuscript, response, supplement, audit, code, data and BVSE run package."),
    ("class imbalance/ and tabpfn/", "Conventional ML code, class-balancing code, TabPFN pipeline/notebook and prepared 44-descriptor training input. The external checkpoint/token are not included."),
    ("Initial raw export", "Stored in additional data/reference/initial_material_database_export.csv in the connected project. The Git dataset README links the shared spreadsheet."),
], size=8)
doc.add_paragraph("The review branch currently contains the revision package. The TabPFN code is present, but no cloud checkpoint or valid external token is bundled, and the revision does not claim a new TabPFN run. The BVSE run package contains its runner, structures and current table; the 795 failures remain documented.")

doc.add_heading("12. Suggested wording for the paper and reviewer response", level=1)
doc.add_paragraph(
    "“The original classifier was trained on archived reciprocal-distance proxy labels, not on BVSE barriers. We have corrected the manuscript to make this distinction explicit. Separately, we ran BVlain on the 8,006 Stage 3 structures at 0.20 Å: 7,211 produced 1D, 2D and 3D barriers and 795 failed because of unsupported parameters or oxidation-state assignments. We report fine-grid results for the 15 archived shortlist structures and compare their barriers with six accepted MD fits. The resulting correlations do not show a positive BVSE-to-MD rank relationship in this subset. We did not train a replacement classifier on the incomplete BVSE table, and we do not present historical proxy-label scores as barrier prediction performance.”"
)

doc.add_heading("Project records consulted", level=1)
for source in [
    "Current revised manuscript, Response_to_Reviewers.docx, Supplementary_Information.docx and Reviewer_Comment_Map.md.",
    "Stage 1–7 data files, tabpfn/training_dataset.csv, class imbalance code and TabPFN notebook.",
    "BVSE_stage3_020A.csv, BVSE_stage3_failure_summary.csv, bvlain_shortlist_fine.csv, stage3_cif_manifest.csv, candidate_transport_checks.csv, audit_summary.json and drive_md_refits/*.csv.",
    "Initial export link recorded in datasets/README.md: https://docs.google.com/spreadsheets/d/1twHcNdqzp9Y6izD97jlPyzK0T0b6Gt5vJCULKoWGcUg/edit?usp=drive_link.",
    "BVlain implementation: https://github.com/dembart/BVlain. Project review branch: https://github.com/khub-crystalparadigm/novelelectrolyte/tree/review.",
]:
    doc.add_paragraph(source, style="List Bullet")

doc.core_properties.title = "Research Workflow and Reviewer Revision Guide"
doc.core_properties.subject = "Dataset, features, filters, machine learning, BVSE, MD and reviewer response"
doc.core_properties.author = "Research project working document"
OUT.parent.mkdir(parents=True, exist_ok=True)
try:
    doc.save(OUT)
except PermissionError:
    OUT = OUT.with_stem(OUT.stem + "_Updated")
    doc.save(OUT)
print(OUT)
