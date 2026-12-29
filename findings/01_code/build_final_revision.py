"""Build the final Word set from the checked-in review drafts and numerical records."""
from pathlib import Path
from itertools import permutations
from copy import deepcopy
import json
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

REV = Path(__file__).resolve().parents[1]
DATA = REV / "data"
BASE = REV / "manuscript"
OUT = REV / "final"
OUT.mkdir(exist_ok=True)
stage = pd.read_csv(REV.parent / "datasets/STAGE-3(8006).csv")
bar = pd.read_csv(DATA / "BVSE_stage3_020A.csv")
assert len(stage) == len(bar) == 8006 and set(stage.mv_id) == set(bar.mv_id)
rows = stage.merge(bar, on="mv_id", validate="one_to_one")
assert np.allclose(rows.estimated_barrier * rows.min_distance, 1, rtol=0, atol=1e-14)
selected = rows.estimated_barrier < .40
computed = rows.status.eq("computed")
assert rows.loc[computed, "E_3D"].notna().all() and rows.loc[~computed, "E_3D"].isna().all()
cross = []
for label, mask in [("Selected", selected), ("Outside selection", ~selected)]:
    cross.append([label, int((mask & computed & (rows.E_3D < .40)).sum()),
                  int((mask & computed & (rows.E_3D >= .40)).sum()), int((mask & ~computed).sum()), int(mask.sum())])
assert cross == [["Selected",33,518,21,572],["Outside selection",335,6325,774,7434]]
fits = pd.read_csv(DATA / "manuscript_fit_comparison.csv").query("source == 'trajectory_all_origins'")
pairs = fits.merge(pd.read_csv(DATA / "bvlain_shortlist_fine.csv"), on="mv_id", validate="one_to_one")
assert len(pairs) == 6
rank_results = []
y = pairs.sigma_mS_cm.rank().values
for key in ("E_1D", "E_2D", "E_3D"):
    x = pairs[key].rank().values
    rho = np.corrcoef(x, y)[0,1]
    p = sum(abs(np.corrcoef(x, perm)[0,1]) >= abs(rho)-1e-12 for perm in permutations(y)) / 720
    rank_results.append([key,float(rho),p])
assert [(round(r,2),p) for _,r,p in rank_results] == [(-.30,.60),(-.30,.60),(-.17,.75)]

def yellow(p, value):
    assert not p._p.xpath(".//w:drawing|.//m:oMath|.//w:fldChar")
    fmt = next((deepcopy(r._r.rPr) for r in p.runs if r._r.rPr is not None and r.text.strip()), None)
    p.clear()
    run = p.add_run(value)
    if fmt is not None:
        run._r.insert(0,fmt)
    run.font.highlight_color = WD_COLOR_INDEX.YELLOW

m = Document(BASE / "Manuscript_DRAFT_not_for_submission.docx")
abstract = ("We screened a Matterverse export of 896,068 structures for lithium solid-state electrolytes. Stability, mechanical and electronic filters retained 8,006 structures. A reciprocal-distance cutoff selected 572, and subsequent filters retained 346. Five classifiers were evaluated against the distance-defined labels. In a separate bond valence site energy calculation, 7,211 structures yielded migration barriers. Of the 572 selected by distance, 33 had a three-dimensional barrier below 0.40 eV, 518 had a barrier at or above the cutoff, and 21 lacked a result. We assessed lithium transport in 15 shortlisted bromide structures using CHGNet molecular dynamics at 300 K. Six trajectories met the adopted mean-squared displacement linearity criterion. LiCaTbBr₆ gave the highest predicted conductivity, 13.2 mS cm⁻¹. Two alternative fit windows changed that estimate by at most 0.31% within the same trajectory. Its reproducibility across independent runs remains unknown.")
edits = {
1:m.paragraphs[1].text, 9:abstract,
16:"We screened Matterverse structures [15] and used the resulting distance labels to compare five classifiers. We then asked two physical questions. How often did structures selected by distance also have a low calculated BVSE barrier? What lithium transport did molecular dynamics predict for the 15 structures selected for simulation?",
20:"We examined which descriptors contributed to the archived XGBoost classification and compared its feature ranking with the claims made for the screening dataset.",
41:"We describe the original selection rule first, then the BVSE calculations used to assess it and the molecular dynamics analysis of the shortlisted structures.",
46:"Figure 1. Numbers of structures retained at Stages 3–7. The complete initial export contains 896,068 unique material IDs. Row-level records for the first two intermediate stages were unavailable.",
77:"We used Matminer [28] to describe composition, crystal symmetry, bond geometry and coordination. The input file contains 169 columns, including the material identifier, formula and derived screening fields.",
98:"The distance criterion selected 572 of 8,006 structures (Figure 4). We matched each material ID to its separate 0.20 Å-grid BVlain result. Among the 572 selected structures, 33 had a three-dimensional percolation barrier below 0.40 eV, 518 had a barrier at or above 0.40 eV, and 21 calculations failed. A further 335 structures outside the distance selection fell below the energy cutoff (Table S6). The classifiers therefore measure how well the descriptors reproduce the original geometric criterion.",
103:"Table 2. Performance of the saved TabPFN baseline on the stratified 60/20/20 split. Dashes denote unavailable training metrics. Test precision was 90.52% for the distance-defined positive class.",
141:"The shortlist allows the two criteria to be compared on the same structures. Cmmm Li₂CaBr₄ had the lowest fine-grid 3D barrier (0.3906 eV, Table S4). LiCaTbBr₆ had a higher 3D barrier (0.5273 eV) and gave the highest MD conductivity among the six accepted fits (Table S2). The two methods therefore prioritize different structures in this subset.",
142:"5.3. Interpretation of the classifier features",
145:"For the six accepted MD fits, Table S7 pairs each conductivity with its fine-grid BVSE barriers. Lower barriers would generally be expected to accompany higher conductivity. Spearman’s ρ was −0.30 for both the 1D and 2D barriers (exact two-sided p = 0.60) and −0.17 for the 3D barrier (p = 0.75). With six structures, these data give little evidence for a consistent ordering. The earlier ρ = −0.43 compared two conductivity columns, one derived from reciprocal distance and an assumed prefactor. That comparison addressed a different question. The MD estimates use lithium self-diffusion and omit correlations between different ions.",
149:"The distance screen and subsequent filters retained 346 materials. The historical classifier scores describe the distance-defined labels. Random Forest and Logistic Regression reached their highest archived test F1 without weighting or oversampling (0.8706 and 0.8372). The separate BVSE calculation identified 368 structures with a 3D barrier below 0.40 eV among 7,211 completed calculations. Only 33 of these structures belonged to the original distance selection.",
150:"Six of the 15 shortlisted structures met the adopted MSD fit criterion. LiCaTbBr₆ gave a predicted 300 K conductivity of 13.2 mS cm⁻¹, with changes below 0.31% across three fit windows on one trajectory. The six-material comparison gave little evidence that the 3D BVSE barrier orders the MD conductivities (ρ = −0.17, p = 0.75). Independent simulations and phase-specific measurements would establish how reproducible these candidate predictions are.",
156:"Data and Code Availability. The review branch at https://github.com/khub-crystalparadigm/novelelectrolyte/tree/review contains the historical classifier inputs and metrics, structure manifest, BVSE results with calculation status, and recovered MSD data. The supplementary information gives the paired values and fit intervals used for the comparisons."
}
for i,t in edits.items():
    yellow(m.paragraphs[i],t)
for p in m.paragraphs:
    if p.text.strip()=='.':
        for r in p.runs:
            if r.text.strip()=='.' and not r._r.xpath(".//w:drawing"): r.text=''
t=m.tables[2]
for i,j,value in [(1,2,'896,068'),(2,3,'888,062'),(4,1,'Elemental exclusions, metallic probability and electrochemical window'),(5,0,'Shortlist for MD'),(5,1,'15 largest stored minimum distances among the 346 retained'),(5,2,'15'),(5,3,'331')]:
    yellow(t.cell(i,j).paragraphs[0],value)
m.save(OUT / "Manuscript_Highlighted.docx")
for hi in m._element.xpath(".//w:highlight"):
    hi.getparent().remove(hi)
m.save(OUT / "Manuscript_Clean.docx")

def tab(d, headers, data):
    t=d.add_table(rows=1,cols=len(headers))
    t.style="Table Grid"
    for i,row in enumerate([headers,*data]):
        cells=(t.rows[0] if i==0 else t.add_row()).cells
        for cell,value in zip(cells,row):
            r=cell.paragraphs[0].add_run(str(value))
            r.font.size=Pt(10)
            r.bold=i==0
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

s=Document(BASE / "Supplementary_Information.docx")
s.add_page_break()
s.add_heading("Table S6. Distance selection and 3D BVSE barrier at 0.20 Å grid spacing",2)
s.add_paragraph("Rows use the original selection, 1/d < 0.40 Å⁻¹. Columns use the separately calculated 3D barrier in eV. We joined the two tables by unique material ID and kept failed calculations as a separate outcome.")
tab(s,["Original distance screen","Below 0.40 eV","At or above 0.40 eV","Failed","Total"],cross+[["Total",368,6843,795,8006]])
s.add_paragraph("Sources: datasets/STAGE-3(8006).csv and review_revision/data/BVSE_stage3_020A.csv. The two cutoffs have different units.")
s.add_heading("Table S7. Paired values used for the six-material rank comparison",2)
tab(s,["Material ID","1D (eV)","2D (eV)","3D (eV)","MD σ (mS/cm)"],[[r.mv_id,*[f"{v:.4f}" for v in (r.E_1D,r.E_2D,r.E_3D,r.sigma_mS_cm)]] for r in pairs.itertuples()])
s.add_paragraph("We used the 0.10 Å shortlist calculation (Table S4) and the original structure-specific MSD fits (Table S2). Ties received average ranks. For each barrier we permuted the six conductivity ranks in all 720 possible orders and counted absolute correlations at least as large as the observed value. For 1D, 2D and 3D, respectively, ρ was −0.30, −0.30 and −0.17. The corresponding two-sided p values were 0.60, 0.60 and 0.75.")
s.save(OUT / "Supplementary_Information.docx")

draft=Document(BASE/"Response_to_Reviewers.docx")
letter=Document()
letter.styles["Normal"].font.name="Times New Roman"
letter.styles["Normal"].font.size=Pt(11)
letter.add_heading("Response to the reviewers",0)
letter.add_paragraph("Manuscript 4789655")
letter.add_paragraph("Dear Editor and Reviewers,")
letter.add_paragraph("Thank you for asking us to check the candidate rankings and the basis of the conductivity estimates. In tracing those values to their source, we found an error in our original title, abstract and interpretation. We described the 572 selected structures as having BVSE barriers below 0.40 eV. The stored quantity was the reciprocal of an interatomic distance in Å⁻¹. It determined the classifier labels and the shortlist. We withdraw the original interpretation of these scores as barrier predictions.")
letter.add_paragraph("We have retitled the paper “Multistage Screening and Molecular Dynamics Assessment of Lithium Solid-State Electrolytes.” We report the BVSE calculations performed during revision separately and show the material-by-material basis for the six MD comparisons in the supplement. Yellow highlighting marks the revisions in the accompanying manuscript. Each response below identifies where the corresponding change appears.")
answers=[
(6,"We checked each strategy against the detailed metric files. For Random Forest, weighting (0.8495) does exceed SMOTE-NC (0.8478), as you observed. The unweighted result was transcribed incorrectly: its test F1 is 0.8706, the highest of the four strategies. For Logistic Regression the unweighted score is 0.8372 versus 0.8324 with SMOTE-NC. For Gradient Boosting we corrected the SMOTE-NC value to 0.8715. Its highest recorded F1 was 0.8851 with weighting and threshold tuning. We report these as historical results on distance-defined labels. The saved TabPFN baseline used a different split.","§§4.3–4.4, Tables 2–3, Figure 6 and Conclusions."),
(9,"Your reading of the figure is correct. Mode Mendeleev number and volume per atom rank first and second. Density and band gap rank eleventh and thirteenth. The panel itself identifies XGBoost. We corrected the attribution and removed the density and band-gap importance claims from the abstract and conclusions. We could verify only the saved TabPFN baseline, so the revised comparison omits the previously quoted tuned TabPFN score.","§§4.3–4.5 and 5.3, Table 3 and Figure 7. Table S1 identifies the descriptors."),
(11,"The recovered training data start with 44 selected descriptors. The original feature-selection code is unavailable, so we cannot establish that selection used training rows alone. SMOTE-NC resampled training examples. The historical comparison then used test F1 to choose the ratio. All four conventional models also reached their highest recorded validation F1 at the 20% share. Using the test set during selection limits the interpretation of those scores.","§§3.4–3.6 and 4.4, Figure 6 and Table S1."),
(13,"A single assumed prefactor, A ≈ 1.0 × 10⁴ S K cm⁻¹, reproduces the 300, 800 and 1200 K columns when the archived quantity is inserted into Equation 1 at each temperature. The records provide no physical calibration for A. The input also has units of inverse length. We therefore mark these columns σ* and retain them only to explain the original arithmetic. The 300 K MD conductivities were calculated independently from lithium self-diffusion.","§3.3, Equation 1, Tables 4–5 and Table S2."),
(15,"We reconstructed the MSD curves for all six structures and reproduced the original fits. Table S2 gives each fit interval, D, conductivity and R². Table S3 applies the same three intervals to all six. Only LiCaTbBr₆, LiCaHoBr₆ and the P4₂nm LiCaSmBr₆ structure passed R² ≥ 0.98 in all three. For LiCaTbBr₆, two nonoverlapping blocks gave 10.70 and 11.61 mS/cm over 20–500 ps. These results quantify variation within a trajectory. A confidence interval for variation between independent runs remains unavailable.","§§3.8 and 4.7, Figure 8, Tables S2–S3 and Figure S1."),
(17,"We corrected the LGPS formula to Li₁₀GeP₂S₁₂. The citations for pymatgen, Matminer and CHGNet now point to references 24, 28 and 32. We also checked that the in-text references first appear in numerical order from 1 through 34.","Introduction, §§3.1, 3.4 and 3.8, and reference list."),
(23,"We agree that “strongest validated candidate” overstated the result. LiCaTbBr₆ gave the highest predicted conductivity among the six fits meeting our criterion. The 13.2 mS/cm estimate at 300 K comes from one CHGNet trajectory. We changed the title to describe an MD assessment and use prediction language throughout the results.","Title, Abstract, Introduction, §4.7, Figure 8, Conclusions and Table S2."),
(25,"The original 20–720 ps interval gave 13.1668 mS/cm (R² = 0.99957). The 20–500 ps fit gave 13.1686 mS/cm (R² = 0.99951), a 0.014% increase. The 100–720 ps fit gave 13.2070 mS/cm (R² = 0.99948), a 0.305% increase. This small difference answers the fit-window question for this trajectory.","§4.7, Figure 8 and Table S3."),
(27,"We agree with your calculation of ρ = −0.43 for the two conductivity columns as originally printed. The assumed prefactor was 1.0 × 10⁴ S K cm⁻¹. The earlier conductivity column was derived from reciprocal distance, which prevents its physical interpretation. For the follow-up we paired the explicit 0.10 Å-grid BVSE barriers with the six MD conductivities. Lower barriers would suggest higher conductivity, so the expected direction for this comparison is negative. The observed associations are weak: ρ = −0.30 for 1D and 2D (p = 0.60 each) and −0.17 for 3D (p = 0.75). We have withdrawn the claim that MD validates the original ranking. Table S6 separately shows how the original distance screen compares with the 3D energy cutoff across Stage 3.","§§3.3, 4.2 and 5.4, Tables S2 and S4–S7."),
(29,"Our 300 K estimate for Cmmm Li₂CaBr₄ is 6.59 mS/cm over 500–1200 ps. Table 2, Example 17 of CN112397779A reports 0.30 mS/cm at room temperature, about a factor of 22 lower. The patent gives the composition but no phase assignment for this example. Phase equivalence therefore remains unknown. In addition, none of the three common windows for our trajectory met the adopted linearity threshold.","§5.4, Table 5, Tables S2–S3 and reference 34."),
(31,"We corrected both the table and the conclusion. Your comparison between weighting and SMOTE-NC for Random Forest exposed a second error in the printed unweighted score. The detailed archive gives 0.8706 unweighted, 0.8495 weighted and 0.8478 with SMOTE-NC. Logistic Regression likewise performed best unweighted (0.8372). Gradient Boosting reached 0.8715 with SMOTE-NC and 0.8851 with weighting plus threshold tuning. Figure 6 shows the SMOTE-NC comparison only.","§4.4, Table 3, Figure 6 and Conclusions. See also R1.1."),
(33,"The 15 structures represent 13 compositions. LiCaPrBr₆ occurs as mv-24017948 and mv-24114771, and LiCaSmBr₆ as mv-24017957 and mv-24114780. In both pairs the first ID has P4₂nm symmetry and the second P6₃22. Our contribution alongside Guo et al. is a structure-specific CHGNet assessment. For example, only the P4₂nm Sm structure met our MSD-fit criterion. The available fits cannot establish a quantitative conductivity difference between the two polymorphs.","§§4.6–4.7 and 5.4, Tables 4–5, Table S4 and reference 14."),
(35,f"We shortened the abstract from 239 to {len(abstract.split())} words. It now states how candidates were selected, gives the outcome of the separate BVSE comparison, and identifies the leading conductivity estimate as a prediction from a single trajectory.","Abstract."),
(37,"We rebuilt Figures 1–6 and 8 from the available numerical records, revised their labels and provided the six individual MSD curves in the supplement. Figure 6 now contains the four conventional classifiers with traceable results. Figure 7 retains the archived XGBoost panel, with the two leading descriptors also named in the text.","Figures 1–8, §4.5 and Figure S1.")
]
for n,(idx,answer,location) in enumerate(answers):
    if n in (0,6):
        who=1 if n==0 else 2
        heading=letter.add_heading(f"Reviewer {who}",1)
        heading.paragraph_format.page_break_before=(who==2)
        letter.add_paragraph(draft.paragraphs[4 if n==0 else 21].text)
    code=f"R1.{n+1}" if n<6 else f"R2.{n-5}"
    letter.add_heading(code,2)
    letter.add_paragraph(draft.paragraphs[idx].text)
    p=letter.add_paragraph()
    p.add_run("Response. ").bold=True
    p.add_run(answer)
    p=letter.add_paragraph()
    p.add_run("Location. ").bold=True
    p.add_run(location)
letter.save(OUT/"Response_to_Reviewers_Final.docx")
(OUT/"Numerical_checks.json").write_text(json.dumps({"stage3_distance_by_3D_barrier":{"columns":["original selection","below 0.40 eV","at or above 0.40 eV","failed","total"],"rows":cross},"paired_material_IDs":pairs.mv_id.tolist(),"rank_correlations_exact_p":rank_results,"abstract_words":len(abstract.split())},indent=2),encoding="utf8")

