"""Assemble the companion Word reports, audit summary and numeric index."""

import csv
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
import pandas as pd

from audit_data import ROOT, RESULTS

WORK = ROOT / "findings"
OUT = WORK / "04_deliverables"
AUDIT = WORK / "00_audit"
SUPP = WORK / "03_supplementary"
DRAFT = OUT / "Manuscript_DRAFT_not_for_submission.docx"
REFITS = RESULTS / "drive_md_refits"


ISSUES = [
    ("A1", "Abstract, §§1, 3–6, Tables 1–5, Figures 1–7",
     "The stored screening field is reciprocal distance. Explicit BVSE barriers were also calculated for the 15 shortlisted CIFs.",
     "Stage 3 and 15-CIF periodic Li–Br checks. Fine-grid BVlain 0.10 Å results are in bvlain_shortlist_fine.csv.",
     "Label the archived 8,006-material screen as distance-based. Report the 15 fine-grid barriers and the 0.20 Å full-set rerun coverage, including failed rows. Do not assign energy labels to failed structures.",
     "7,211/8,006 computed; 795 failed after retry. Full-set labels remain incomplete."),
    ("A2", "Abstract, §§3.5–3.6, 4.3–4.4, Table 3, Figure 6",
     "The archived TabPFN script can build scores from true labels and writes constant SMOTE-NC and consolidated scores.",
     "Original Git commit 68d6041, benchmark source and threshold CSV. The CSV is consistent with the fallback. The saved notebook contains baseline validation and test results.",
     "Correct the historical values and describe them as archive results on distance-based labels. Make no unsupported energy-classification claim.",
     "Historical values reconciled; scope limitation stated."),
    ("A3", "Methods, Tables 2–3, Figures 5–6",
     "The original benchmark used two different partitions.",
     "The notebook test set has 1,602 rows and 115 positives. The conventional scripts and archived 70/15/15 metric rows have 1,201 and 86.",
     "State both splits and avoid direct cross-model winner claims. Use one shared 60/20/20 split for the new analysis.",
     "Confirmed. Revised description."),
    ("A4", "Table 3, Figure 6, §§4.4 and 6",
     "Multiple Table 3 and README values conflict with detailed metric CSVs.",
     "Recorded test F1 values are RF baseline 0.8706, RF SMOTE-NC 0.8478, GB SMOTE-NC 0.8715 and LR SMOTE-NC 0.8324.",
     "Correct the historical table and captions. Report the historical winner’s average precision from the same configuration.",
     "Confirmed. Values reconciled in draft."),
    ("A5", "§§3.5, 4.4, Table 3",
     "The historical comparison selected ratios and strategies on test F1.",
     "Archive SMOTE function uses test F1. Validation results favor 20% for all four conventional models.",
     "Identify historical test-score tuning as descriptive and disclose that ratios were selected using test F1.",
     "Confirmed and disclosed."),
    ("A6", "Abstract, §§3.7, 4.5, 5.3, 6, Figure 7",
     "The archived image title specifies XGBoost and its caption specified TabPFN.",
     "Figure 7 ranks mode Mendeleev number and volume per atom first and second. Error bars for density and band gap cross zero in the archived plot.",
     "Remove unsupported predictor claims and identify Figure 7 as archived XGBoost output, not verified TabPFN importance.",
     "Confirmed and labeled."),
    ("A7", "§§3.1–3.8 and Data Availability",
     "Source structures, feature generation, voltage procedure and MD artifacts are incomplete. Related compositions span partitions.",
     "The 8,006 rows include 3,572 distinct reduced compositions. In the recreated 60/20/20 split, 1,028 of 1,602 test rows share composition with training rows. Stage 7 has five Vred and eight Vox values.",
     "Use the recovered 169-column matrix for the rerun. Recover the early-stage and voltage records and assess composition-grouped splits.",
     "Full feature matrix recovered. Other original artifacts pending."),
    ("Credential", "Archived notebook",
     "The original repository history contains a credential.",
     "Presence detected in archived notebook source. It was removed in the review branch.",
     "Revoke or rotate the credential with the provider. The available environment has no replacement token.",
     "Confirmed. Revocation requires account owner."),
    ("A8", "Eq. (1), Tables 4–5",
     "The reported arithmetic is internally consistent. The legacy input is not an energy.",
     "All 45 Table 4 cells are consistent with A ≈ 10⁴ S K cm⁻¹ in the archived arithmetic. The six accepted Nernst–Einstein values agree within 0.062% using saved D, Li count and CIF volumes.",
     "Document the assumed A and arithmetic reconstruction. Withhold physical interpretation of legacy conductivity values.",
     "Reconstruction documented; 7,211 barrier rows computed, 795 failed. No complete energy-based conductivity estimate is claimed."),
    ("Funnel", "§§1, 3.1–3.2, 4.1, Table 1, Figure 1",
     "The manuscript, repository README and initial spreadsheet export differed on the starting count.",
     "The supplied spreadsheet export contains 896,068 unique IDs. The README reports 896,069. Stage 1–7 data are present in the repository.",
     "Use the verified spreadsheet count, identify the one-entry README discrepancy and retain traceable downstream counts.",
     "Initial export count verified. README discrepancy disclosed."),
    ("MD protocol", "§3.8, §4.7, Figures 8 and S1, Tables S2–S3",
     "R² measures linear fit quality. Reproducibility across production runs remains untested.",
     "Six recovered trajectories reproduce the archived fits. Three pass the cutoff in all common windows.",
     "Report regenerated curves, fixed-window fits and the descriptive two-block check. State that the results are from single trajectories.",
     "Trajectory refits and window sensitivity complete; independent-run uncertainty is not available."),
    ("MD rank", "§5.4, Abstract and Conclusions",
     "The earlier comparison used the reciprocal-distance proxy instead of calculated percolation barriers.",
     "For six accepted MD fits, the E1D and E2D Spearman correlations with conductivity are −0.30 (p = 0.60) and the E3D correlation is −0.17 (p = 0.75), using exact two-sided permutation tests. The 0.10 Å-grid BVlain results cover the 15 shortlisted structures.",
     "Report the explicit BVSE-to-MD comparisons and identify the original proxy-based correlation separately.",
     "Updated using explicit BVSE barriers."),
    ("Comparisons", "§§4.6 and 5.4, Tables 4–5",
     "The reviewer asks whether the predicted and measured Li₂CaBr₄ phases are comparable.",
     "CN112397779A, Table 2, Example 17, gives 0.30 mS cm⁻¹ measured at room temperature. The local mv-31101918 CIF is Cmmm. Guo et al., Table 1, gives a separate M3GNet estimate of 418.8 mS cm⁻¹.",
     "Compare the CHGNet and experimental values at the composition level and state the lack of a phase assignment for Example 17.",
     "Primary comparison verified. Experimental phase unreported."),
    ("Figures", "Figures 1–8",
     "Several figures had small fonts or untraceable inputs.",
     "Original ROC probabilities and feature importance output still lack traceable inputs. Six recovered trajectories supply the MSD curves.",
     "Use regenerated Figures 1–6 and 8 and Figure S1. Label Figure 7 as archived XGBoost output and check final page-size readability.",
     "Figures rendered and legibility checked; Figure 7 attribution limitation stated."),
    ("References", "In-text citations and bibliography",
     "A reference-list shift affected several Methods citations. Reference support and first-use order require final review.",
     "pymatgen, Matminer and CHGNet correspond to references 24, 28 and 32 in this copy. DOI checks are indexed in reference_metadata.csv.",
     "Apply local citation fixes, then validate each reference and final sequential numbering. Verify all publisher metadata flagged in the index.",
     "Local mismatches corrected. Full support and ordering pending."),
    ("Template", "Front matter, §2.3, §4.6, Table 4, back matter",
     "Merged heading and body paragraphs, unrelated hyperlink, malformed citation punctuation and placeholder front matter.",
     "Original Word XML and template styles. The Table 4 barrier header contained an unrelated hyperlink field.",
     "Restore separate headings, remove the field, correct wording and keep journal-managed template metadata for editorial confirmation.",
     "Document fixes applied. Front matter requires final author check."),
    ("Submission", "Whole package",
     "The scientific claims depend on unresolved inputs and the report cannot be finalized.",
     "Pending markers in the draft, insufficient raw data, and no connected similarity service.",
     "Repeat scientific and similarity checks after source recovery. Confirm the AI use disclosure, citation order and printed manuscript line references.",
     "Open. Draft for author review."),
]


def document(title, landscape=False):
    d = Document()
    s = d.sections[0]
    if landscape:
        s.orientation = WD_ORIENT.LANDSCAPE
        s.page_width, s.page_height = s.page_height, s.page_width
    s.left_margin = s.right_margin = Inches(0.85 if landscape else 0.95)
    s.top_margin = s.bottom_margin = Inches(0.74)
    normal = d.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.08
    for style in ("Title", "Heading 1", "Heading 2"):
        d.styles[style].font.name = "Times New Roman"
    for border in d.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    d.add_heading(title, 0)
    return d


def table(d, headers, items, widths=None, size=10):
    t = d.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.autofit = False
    if widths:
        for column, width in zip(t.columns, widths):
            column.width = Inches(width)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for index, values in enumerate([headers, *items]):
        row = t.rows[0] if index == 0 else t.add_row()
        for j, value in enumerate(values):
            if widths:
                row.cells[j].width = Inches(widths[j])
            p = row.cells[j].paragraphs[0]
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(3)
            if index == 0:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(str(value))
            r.bold = index == 0
            r.font.size = Pt(size)
    return t


def supplement():
    d = document("Supplementary Information")
    d.add_heading("Table S1. Descriptor indices for Figure 3", level=2)
    key = pd.read_csv(RESULTS / "figure3_descriptor_key.csv")
    half = len(key) // 2
    records = [[key.iloc[i, 0], key.iloc[i, 1], key.iloc[i+half, 0], key.iloc[i+half, 1]] for i in range(half)]
    table(d, ["Index", "Descriptor", "Index", "Descriptor"], records, [0.45, 2.85, 0.45, 2.85], 10)
    s2 = d.add_heading("Table S2. Reproduced lithium MSD fits at 300 K", level=2)
    s2.paragraph_format.page_break_before = True
    d.add_paragraph(
        "The six recovered trajectories reproduce the archived fits at the original structure-specific windows. "
        "Conductivity was obtained using the Nernst–Einstein relation with lithium self-diffusion."
    )
    data = pd.read_csv(REFITS / "manuscript_fit_comparison.csv")
    data = data[data.source == "trajectory_all_origins"].sort_values("sigma_mS_cm", ascending=False)
    rows = [(x.mv_id, f"{x.start_ps:g}–{x.end_ps:g}", f"{x.D_cm2_s:.4g}",
             f"{x.sigma_mS_cm:.4g}", f"{x.R2:.5f}") for x in data.itertuples(index=False)]
    table(d, ["Material ID", "Fit interval (ps)", "D (cm²/s)", "σ (mS/cm)", "R²"],
          rows, [1.45, 1.40, 1.25, 1.35, 0.95])

    d.add_heading("Table S3. Common-window fits at 300 K", level=2)
    d.add_paragraph(
        "Each cell gives the Nernst–Einstein conductivity (mS/cm) with the fit R² in parentheses, "
        "followed by the self-diffusion coefficient (cm²/s)."
    )
    windows = ["20–720 ps", "20–500 ps", "100–720 ps"]
    fits = pd.read_csv(REFITS / "fixed_window_fits.csv")
    fits = fits[(fits.source == "trajectory_all_origins") & fits.window.isin(windows)].copy()
    fits["cell"] = [
        f"{row.sigma_mS_cm:.4g} ({row.R2:.5f})\n{row.D_cm2_s:.4g}"
        if row.positive_slope else f"— ({row.R2:.5f})\n—"
        for row in fits.itertuples(index=False)
    ]
    cells = fits.pivot(index="mv_id", columns="window", values="cell").loc[data.mv_id, windows]
    table(d, ["Material ID", *windows], list(cells.itertuples()), [1.45, 1.65, 1.65, 1.65])
    d.add_paragraph(
        "A dash denotes a negative slope. Such fits yield neither a physical conductivity nor a self-diffusion estimate. "
        "The adopted linearity cutoff "
        "is R² ≥ 0.98. These fits assess interval sensitivity within each trajectory."
    )

    d.add_heading("Table S4. BVlain percolation barriers for the shortlisted structures", level=2)
    d.paragraphs[-1].paragraph_format.page_break_before = True
    barriers = pd.read_csv(RESULTS / "bvlain_shortlist_fine.csv")
    symmetry = pd.read_csv(RESULTS / "candidate_transport_checks.csv")[["mv_id", "space_group"]]
    barriers = barriers.merge(symmetry, on="mv_id", validate="one_to_one").sort_values("mv_id")
    rows = [(row.mv_id, row.space_group, f"{row.E_1D:.4f}", f"{row.E_2D:.4f}", f"{row.E_3D:.4f}")
            for row in barriers.itertuples(index=False)]
    table(d, ["Material ID", "Space group", "E₁ᴅ (eV)", "E₂ᴅ (eV)", "E₃ᴅ (eV)"],
          rows, [1.65, 1.2, 1.1, 1.1, 1.1], 9)
    d.add_paragraph(
        "BVlain 0.25.1 settings were Li⁺, a 10 Å cutoff, 0.10 Å grid resolution, k = 100, f = 0.74, "
        "softBV covalent radii disabled, and a 5 eV search limit. Formal oxidation states and per-material results "
        "are recorded in bvlain_shortlist_fine.csv. These calculations cover the 15 shortlisted CIFs."
    )

    d.add_heading("Table S5. Coverage of the full Stage 3 BVSE rerun", level=2)
    d.paragraphs[-1].paragraph_format.page_break_before = True
    coverage = pd.read_csv(SUPP / "BVSE_stage3_failure_summary.csv")
    coverage_rows = [(row.outcome, str(row.count), row.note) for row in coverage.itertuples(index=False)]
    table(d, ["Outcome", "Structures", "Explanation"], coverage_rows, [2.35, 0.85, 3.55], 9)
    d.add_paragraph(
        "All 8,006 Stage 3 IDs match the supplied CIF manifest. BVlain 0.25.1 was run at 0.20 Å with Li⁺, "
        "a 10 Å cutoff, k = 100, f = 0.74, softBV covalent radii disabled and a 5 eV search limit. "
        "The 795 failed rows were retried with the same settings and remained failed. The complete per-row output, "
        "including status, oxidation-state assignment and error, is supplied as BVSE_stage3_020A.csv. "
        "Failed rows have no assigned barriers and were not used to make complete dataset-wide energy labels."
    )

    figure = d.add_heading("Figure S1. Lithium MSD from the six recovered trajectories", level=2)
    figure.paragraph_format.page_break_before = True
    d.add_picture(str(REFITS / "six_recovered_MSD_curves.png"), width=Inches(6.15))
    d.add_paragraph("Shading indicates the original material-specific fit intervals reproduced in Table S2.")
    d.save(SUPP / "Supplementary_Information.docx")


def reports():
    d = document("Other Issues and Audit Status", True)
    d.add_paragraph("Scope covers the original manuscript, reviewer comments, repository artifacts, and calculations made for this revision.")
    rows = [(f"{i} · {loc}", desc, cause, fix, stage) for i, loc, desc, cause, fix, stage in ISSUES]
    table(d, ("Location", "Issue", "Evidence", "Draft action", "Status"), rows,
          [1.37, 1.86, 2.19, 2.18, 1.55])
    d.add_heading("Final reviewer pass", 1)
    d.add_paragraph("The point-by-point replies address all fourteen comments using corrected archive values, recovered trajectory analyses and explicit scope limits. The BVSE rerun computed 7,211 of 8,006 structures; 795 failed after retry because of unsupported BVSE parameters or unavailable charge assignments. The manuscript therefore makes no complete energy-label or energy-based classifier claim.")
    d.add_paragraph("The reviewer-requested MSD windows, barrier-to-MD comparison, Li₂CaBr₄ comparison, composition counts and figure readability checks are documented. Independent MD runs and a verified TabPFN feature-importance analysis are not claimed.")
    d.add_paragraph("The measured Li₂CaBr₄ source does not identify the crystal phase. An external similarity check was unavailable. Journal front matter and final author metadata still require author review before submission.")
    d.add_heading("Proposed generative AI disclosure", 1)
    d.add_paragraph("During preparation of this manuscript, the authors used OpenAI Codex to assist with code inspection, reproducibility checks and drafting revisions. The authors will independently review these checks and the resulting text and take responsibility for the final manuscript.")
    d.add_paragraph("Policy source: https://www.mdpi.com/journal/Materials/instructions")
    d.save(OUT / "Other_Issues.docx")

    data = json.loads((AUDIT / "word_edit_log.json").read_text(encoding="utf-8"))
    d = document("Manuscript Change Log", True)
    d.add_paragraph("Changed locations refer to the current draft sections, tables and figures. Long old and new paragraphs are retained verbatim in the JSON log.")

    def excerpt(text, limit=180):
        return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"

    rows = [(i, item["reason"], item["location"], excerpt(item["old"]), excerpt(item["new"]),
             item["source"]) for i, item in enumerate(data["changes"], 1)]
    table(d, ["No.", "Review or audit reason", "Location", "Original", "Revised", "Source"],
          rows, [0.4, 1.45, 1.18, 2.13, 2.13, 1.88], 9)
    d.save(OUT / "Change_Log.docx")


def numeric_index():
    # Capture textual numbers, including native equations and nested tables, without OCR.
    files = [ROOT / "materials-4789655-revision (1).docx", DRAFT,
             OUT / "Response_to_Reviewers.docx", SUPP / "Supplementary_Information.docx"]
    pattern = re.compile(r"\d+(?:[,\.]\d+)*(?:\s*[×x]\s*\d+[⁰¹²³⁴⁵⁶⁷⁸⁹⁻−]+)?|[₀₁₂₃₄₅₆₇₈₉]+")
    rows = []
    for file in files:
        doc = Document(file)
        locations = [(f"Paragraph {i+1}", "".join(n.text or "" for n in p._p.xpath(".//w:t|.//m:t")))
                     for i, p in enumerate(doc.paragraphs)]
        table_names = ("Template metadata", "Figure 2a layout", "Table 1", "Table 2", "Table 3", "Table 4", "Table 5")
        for i, t in enumerate(doc.tables):
            label = table_names[i] if "Manuscript" in file.name or file.name.startswith("materials") else f"Table S{i+1}"
            for j, row in enumerate(t.rows, 1):
                for k, cell in enumerate(row.cells, 1):
                    locations.append((f"{label}, row {j}, column {k}", cell.text))
        for location, text in locations:
            for m in pattern.finditer(text):
                source, status = "The indicated Word location", "Indexed. Check source in audit and change log."
                sources = (
                    ("Table 1", "Stages 3–7 and manuscript funnel; initial stage counts pending"),
                    ("Table 2", "Saved notebook at 68d6041; training metrics pending"),
                    ("Table 3", "Detailed weighting, tuning and SMOTE-NC metrics in the repository"),
                    ("Table 4", "Stage 7 and candidate_transport_checks.csv"),
                    ("Table 5", "MD results/md_results.csv and candidate_transport_checks.csv"),
                    ("Table S1", "figure3_descriptor_key.csv"),
                    ("Table S2", "drive_md_refits/manuscript_fit_comparison.csv"),
                    ("Table S3", "drive_md_refits/fixed_window_fits.csv"),
                )
                for prefix, ref in sources:
                    if location.startswith(prefix + ","):
                        source = ref
                        status = "Table source mapped. Inspect individual exceptions in Other_Issues."
                        break
                rows.append((file.name, location, m.group(), text[max(m.start()-42, 0):m.end()+42],
                             source, status))
    with (AUDIT / "Numeric_Traceability.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        w = csv.writer(handle)
        w.writerow(("Document", "Location", "Printed token", "Context", "Source or locator", "Verification"))
        w.writerows(rows)
    return len(rows)


def write_summary(n):
    data = json.loads((RESULTS / "audit_summary.json").read_text(encoding="utf-8"))
    result_lines = []
    for name in ("bvlain_shortlist.csv", "bvlain_shortlist_fine.csv"):
        file = RESULTS / name
        if not file.exists():
            continue
        available = pd.read_csv(file)
        computed = available[available.status == "computed"]
        passing = computed.loc[computed.E_3D < 0.4, "mv_id"].tolist()
        result_lines.append(
            f"- Grid {computed.resolution.iloc[0]:g} Å. {len(computed)}/{len(available)} structures evaluated. "
            f"3D barriers span {computed.E_3D.min():.4f}–{computed.E_3D.max():.4f} eV. "
            f"Below 0.40 eV: {', '.join(passing) if passing else 'none'}."
        )
    md_smoke = RESULTS / "chgnet_smoke/run.json"
    smoke = "The CPU environment has no CUDA device. No long production trajectory was run."
    if md_smoke.exists():
        run = json.loads(md_smoke.read_text(encoding="utf-8"))
        smoke += f" A {run['production_steps']}-step CPU smoke test used {run['checkpoint']} on {run['n_atoms']} atoms. This tested execution only."
    lines = [
        "# Audit findings",
        "",
        "## Decision before revising the main scientific conclusions",
        "",
        "The checked-in screening quantity is reciprocal distance, not a BVSE migration barrier. "
        "Confirmation and the remaining CIFs or genuine original BVSE outputs are required before adopting a new dataset-wide shortlist, labels or main conclusions. "
        "The Word deliverable is a marked draft.",
        "",
        f"The Stage 3 product residual is at most {data['checks_stage_3_to_7'][0]['max_abs_product_error']:.3g}. "
        f"All {data['labels_checked']:,} labels match the distance criterion. All 15 supplied CIF distances match the stored values to floating-point precision.",
        "",
        "## Independent BVlain shortlist calculations",
        "",
        "BVlain 0.25.1 used explicit charge-balanced oxidation states, Li⁺, a 10 Å cutoff, 100 neighbors, the default 0.74 scaling and a 5 eV search limit. "
        "The shortlist was selected before this calculation, so subset results cannot validate a full-dataset barrier threshold or establish a new ranking.",
        "",
        *result_lines,
        "",
        "## Completed checks and remaining work",
        "",
        *[f"- **{key}.** {status} {correct}" for key, _, _, _, correct, status in ISSUES],
        "",
        smoke,
        "",
        f"The numeric traceability index lists {n:,} printed tokens from Word text. The table-level checks, figures' source CSVs and Word change log accompany it. "
        "Unmatched provenance remains for electrochemical window calculation, archived model outputs, some reference support, and original simulation settings. This is not a zero-unmatched audit.",
        "",
        "## Author sources and comparison",
        "",
        "- CN112397779A, Table 2, Example 17. Li₂CaBr₄ experimental comparison. https://patents.google.com/patent/CN112397779A/en",
        "- Guo et al., Journal of Materials Chemistry A, Table 1 and Methods. https://doi.org/10.1039/D4TA00721B",
        "- He et al., statistical variances in MD. https://doi.org/10.1038/s41524-018-0074-y",
        "- BVlain implementation and parameters. https://github.com/dembart/BVlain",
        "- Materials instructions and generative AI policy. https://www.mdpi.com/journal/Materials/instructions",
        "",
    ]
    (AUDIT / "Audit_Findings.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    supplement()
    reports()
    write_summary(numeric_index())


if __name__ == "__main__":
    main()
