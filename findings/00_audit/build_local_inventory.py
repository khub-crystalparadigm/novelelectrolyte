"""Inventory files in the connected local project and check high-priority artifacts."""
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
from zipfile import ZipFile

from docx import Document
import fitz

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "findings/00_audit"
MANIFEST = AUDIT / "Local_File_Inventory.csv"
VERIFICATION = AUDIT / "Local_Save_Verification.json"
INDEX = ROOT / "LOCAL_PROJECT_INDEX.md"
FINAL = ROOT / "findings/04_deliverables/Final_Revision"
MAIN = {
    "Manuscript_Highlighted.docx": "Marked manuscript, blue editorial and yellow scientific changes",
    "Manuscript_Clean.docx": "Clean reading copy of the same manuscript",
    "Response_to_Reviewers_Final.docx": "Final response letter with all 14 original comments and replies",
    "Supplementary_Information.docx": "Tables S1–S8 and Figure S1",
}
CHECKED = {
    "findings/03_supplementary/BVSE_stage3_020A.csv": "All Stage 3 BVSE outcomes",
    "findings/02_results/bvlain_shortlist_fine.csv": "Fine-grid BVSE results for the 15 shortlist CIFs",
    "findings/02_results/drive_md_refits/fixed_window_fits.csv": "Recovered MD fits",
    "findings/08_arrhenius_rank_audit/training_dataset_BVSE_3D.csv": "BVSE inputs and labels",
    "findings/08_arrhenius_rank_audit/all_720_permutations.csv": "Exact six-material permutation results",
    "findings/05_internal_bvse_benchmark/results/all_test_results.csv": "Internal classifier comparison",
    "findings/06_full_reciprocal_distance/results/all_classification_metrics.csv": "Full original-label model comparison",
    "findings/06_full_reciprocal_distance/results/all_regression_metrics.csv": "Full reciprocal-distance numeric regression",
    "findings/07_feature_selection_audit/correlation_sensitivity.csv": "168 feature-filter configurations",
    "findings/09_bvse_grouped_sensitivity/results/five_fold_summary.csv": "Conventional grouped cross-validation",
    "findings/09_bvse_grouped_sensitivity/results/tabpfn_matched_target_metrics.csv": "Matched TabPFN comparison",
    "findings/09_bvse_grouped_sensitivity/figures/Figure_8_LiCaTbBr6_two_MSD_fits.png": "Rebuilt Figure 8",
    "findings/10_historical_provenance/historical_replay.csv": "Historical conventional classifier replay",
    "findings/10_historical_provenance/tabpfn_fallback_check.csv": "Archived TabPFN threshold output provenance",
    "findings/10_historical_provenance/shortlist_provenance.csv": "Original geometric and calculated BVSE shortlist ranking",
    "findings/04_deliverables/BVSE_Stage3_Run_Package_Updated.zip": "BVSE package with structures, scripts and saved outcomes",
    "findings/05_internal_bvse_benchmark/tabpfn-v2-classifier-v2_default.ckpt": "Local TabPFN classifier checkpoint",
    "findings/05_internal_bvse_benchmark/tabpfn-v2-regressor-v2_default.ckpt": "Local TabPFN regressor checkpoint",
}


def md_link(rel, name=None):
    return f"[{name or Path(rel).name}](<{Path(rel).as_posix()}>)"


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def row_count(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.reader(stream)
        next(table)
        return sum(1 for _ in table)


def classify(rel):
    fields = rel.parts
    if rel.name.startswith("~$"):
        return "Word lock file"
    if ".git" in fields:
        return "Git repository metadata"
    if "__pycache__" in fields or "deps" in fields:
        return "Runtime dependency or cache"
    if str(rel).startswith(str(FINAL.relative_to(ROOT)) + os.sep):
        return "Current reviewer package"
    if fields[0] == "additional data":
        return "Research source data or upload"
    if fields[0] == "git":
        return "Git checkout"
    if len(fields) > 1 and fields[0] == "findings" and fields[1][:2].isdigit():
        return fields[1]
    return "Project file"


def inspect_main():
    marked = Document(FINAL/"Manuscript_Highlighted.docx")
    clean = Document(FINAL/"Manuscript_Clean.docx")
    response = Document(FINAL/"Response_to_Reviewers_Final.docx")
    orig = Document(ROOT/"Response to Reviewer's comments.docx")
    supp = Document(FINAL/"Supplementary_Information.docx")
    plain_text = lambda doc: [node.text for node in doc._element.xpath(".//w:t|.//m:t")]
    assert plain_text(marked) == plain_text(clean)
    assert not clean._element.xpath(".//w:highlight")
    highlights = {val for node in marked._element.xpath(".//w:highlight") for val in node.attrib.values()}
    assert {"cyan","yellow"}.issubset(highlights)
    preserved = [orig.paragraphs[i].text for i in [4,6,7,8,9,10,*range(14,22)]]
    lines = [p.text for p in response.paragraphs]
    for question in preserved:
        assert lines[lines.index(question)+1].startswith("Response.")
    assert len(supp.tables)==8 and any(p.text.startswith("Table S8.") for p in supp.paragraphs)
    for i in (3,4):
        assert all(cell.text.strip() not in ("","-","—") for row in clean.tables[i].rows for cell in row.cells)
    return {"reviewer_comments":len(preserved),"supplementary_tables":len(supp.tables),
            "abstract_words":len(clean.paragraphs[9].text.split()),
            "matching_marked_and_clean_text":True,"highlight_colors":sorted(highlights),
            "complete_model_table_cells":True}


def inspect_csvs():
    checks = {
        "findings/03_supplementary/BVSE_stage3_020A.csv":8006,
        "findings/08_arrhenius_rank_audit/training_dataset_BVSE_3D.csv":7211,
        "findings/02_results/bvlain_shortlist_fine.csv":15,
        "findings/08_arrhenius_rank_audit/all_720_permutations.csv":720,
        "findings/07_feature_selection_audit/correlation_sensitivity.csv":168,
        "findings/09_bvse_grouped_sensitivity/results/fold_test_metrics.csv":40,
        "findings/09_bvse_grouped_sensitivity/results/out_of_fold_predictions.csv":7211*8,
        "findings/06_full_reciprocal_distance/results/all_8006_conventional_model_outputs.csv":8006,
        "findings/10_historical_provenance/historical_replay.csv":24,
        "findings/10_historical_provenance/tabpfn_fallback_check.csv":12,
        "findings/10_historical_provenance/shortlist_provenance.csv":346,
    }
    result = {rel:row_count(ROOT/rel) for rel in checks}
    assert result == checks
    with (ROOT/"findings/03_supplementary/BVSE_stage3_020A.csv").open(encoding="utf-8-sig",newline="") as f:
        status=Counter(row["status"] for row in csv.DictReader(f))
    assert status["computed"] == 7211 and status["failed"] == 795
    return result,dict(status)


def main():
    saved = inspect_main()
    csv_counts,bvse = inspect_csvs()
    files = dict(CHECKED)
    pdfs = {}
    for name,description in MAIN.items():
        original = FINAL/name
        rel = original.relative_to(ROOT).as_posix()
        files[rel] = description
        pdf = FINAL/"Word_PDF_Previews"/original.with_suffix(".pdf").name
        with fitz.open(pdf) as doc:
            assert all(page.get_text().strip() for page in doc)
            pdfs[pdf.name] = len(doc)
        files[pdf.relative_to(ROOT).as_posix()] = description + " (local Word PDF preview)"
    doc_checks = FINAL/"Document_checks.json"
    doc_checks.write_text(json.dumps({**saved, "word_pdf_pages":pdfs},indent=2)+"\n",encoding="utf8")
    files[doc_checks.relative_to(ROOT).as_posix()] = "Current document verification"
    checksums = {}
    for rel,description in files.items():
        path=ROOT/rel
        assert path.is_file() and path.stat().st_size>0
        checksums[rel]={"description":description,"bytes":path.stat().st_size,"sha256":checksum(path)}
    with ZipFile(ROOT/"findings/04_deliverables/BVSE_Stage3_Run_Package_Updated.zip") as z:
        cif_count = sum(n.lower().endswith(".cif") for n in z.namelist())
    assert cif_count==8006
    local_cifs=sum(1 for p in (ROOT/"additional data/drive_stage3_cifs").rglob("*") if p.suffix.lower()==".cif" and p.is_file())
    assert local_cifs==8006
    md_source=sum(1 for p in (ROOT/"additional data/drive_md_source").rglob("*.traj") if p.is_file())
    counts = {
        "internal_conventional_model_files": len(list((ROOT/"findings/05_internal_bvse_benchmark/results/models").glob("*.joblib"))),
        "full_distance_conventional_model_files": len(list((ROOT/"findings/06_full_reciprocal_distance/results/models").glob("*.joblib"))),
        "grouped_fold_conventional_model_files": len(list((ROOT/"findings/09_bvse_grouped_sensitivity/results").glob("fold_*/models/*.joblib"))),
    }
    assert list(counts.values()) == [8,9,40]

    sections = [
        "# Local research project index",
        "",
        "Start with the current Word files in `findings/04_deliverables/Final_Revision/`. Earlier drafts and the Git checkout are preserved as reference copies. The latest reviewer-focused Word edits and the internal model analyses are saved in this local project.",
        "",
        "## Current reviewer package",
        "",
    ]
    for name,description in MAIN.items():
        rel=(FINAL/name).relative_to(ROOT).as_posix()
        pdf=(FINAL/"Word_PDF_Previews"/Path(name).with_suffix(".pdf").name).relative_to(ROOT).as_posix()
        sections.append(f"- {md_link(rel,description)}. {md_link(pdf,'Word PDF preview')}.")
    sections += [
        "",
        "## Source data, figures and model evidence",
        "",
        "| Location | Contents |",
        "| --- | --- |",
        f"| {md_link('additional data','Additional data')} | Original uploads, raw database export, screening CIF archives, 8,006 extracted CIFs, and {md_source} recovered trajectory files. |",
        f"| {md_link('findings/01_code','Base analysis scripts')} | BVSE and MD runners, structural checks, refits, plots, and document-building scripts. |",
        f"| {md_link('findings/02_results','Structural and MD results')} | Candidate checks, CIF manifest, fine-grid shortlist, and recovered MSD curves and windows. |",
        f"| {md_link('findings/03_supplementary/BVSE_stage3_020A.csv','BVSE outcome CSV')} | 8,006 material IDs with 7,211 completed searches and 795 failed rows. |",
        f"| {md_link('findings/04_deliverables/BVSE_Stage3_Run_Package_Updated.zip','Updated BVSE run ZIP')} | All 8,006 CIFs, runner, charge assignments, and result table. |",
        f"| {md_link('findings/05_internal_bvse_benchmark/README.md','Internal BVSE benchmark')} | Highlighted Word addendum, plots, local TabPFN checkpoints, full-context results, and eight saved conventional models. |",
        f"| {md_link('findings/06_full_reciprocal_distance/Summary.md','Original distance benchmark')} | All 8,006 structures, classifier and regression reports, predictions, figures, and nine saved conventional models. |",
        f"| {md_link('findings/07_feature_selection_audit/README.md','Feature selection and SMOTE audit')} | Column-by-column record and 168 reconstruction cases. |",
        f"| {md_link('findings/08_arrhenius_rank_audit/README.md','Label and permutation audit')} | 7,211-row BVSE training matrix, split manifest, six paired inputs, all 720 permutations, and prefactor check. |",
        f"| {md_link('findings/09_bvse_grouped_sensitivity/Summary.md','Matched model and MD sensitivity checks')} | Five folds, 40 saved models, matched TabPFN scores, MD scale and fit-window checks, and figures. |",
        f"| {md_link('findings/10_historical_provenance/README.md','Historical labels, model replay and shortlist audit')} | Original Git data, 24 conventional model comparisons, TabPFN fallback check, and cross-check of 15 shortlisted structures and six MD fits. |",
        f"| {md_link('git/novelelectrolyte','Local Git checkout')} | Repository archive and earlier committed revision materials. |",
        "",
        "## File inventory and evidence",
        "",
        f"- {md_link(MANIFEST.relative_to(ROOT),'Complete local file inventory')}. One CSV row per file, with its project path, category, byte size and last modification time. It also lists Git metadata, runtime dependencies, caches, and Word lock files where present. The inventory excludes its own CSV.",
        f"- {md_link(VERIFICATION.relative_to(ROOT),'Local save verification')}. Key-file checksums, verified row counts, and checks of the current Word and PDF files. Checksums cover the key artifacts listed here.",
        ""
    ]
    INDEX.write_text("\n".join(sections),encoding="utf8")
    report = {"workspace":str(ROOT),"checked_utc":datetime.now(timezone.utc).isoformat(),
              "document_checks":saved,"word_pdf_pages":pdfs,"verified_csv_rows":csv_counts,
              "BVSE_status":bvse,"extracted_CIF_files":local_cifs,"CIF_files_in_run_zip":cif_count,
              "recovered_trajectory_files":md_source,"saved_model_files":counts,"key_files":checksums}
    VERIFICATION.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    tally=Counter()
    with MANIFEST.open("w",encoding="utf-8-sig",newline="") as output:
        writer=csv.writer(output)
        writer.writerow(["project_relative_path","category","bytes","last_modified_utc"])
        for base,dirs,names in os.walk(ROOT,followlinks=False):
            dirs.sort(key=str.casefold)
            for name in sorted(names,key=str.casefold):
                path=Path(base)/name
                if path==MANIFEST:
                    continue
                rel=path.relative_to(ROOT)
                info=path.lstat()
                category=classify(rel)
                writer.writerow([rel.as_posix(),category,info.st_size,
                                 datetime.fromtimestamp(info.st_mtime,timezone.utc).isoformat()])
                tally[category]+=1
    print(f"Indexed {sum(tally.values()):,} files in {ROOT}.")
    print(f"Verified {len(checksums)} key files, {saved['reviewer_comments']} reviewer comments, "
          f"{local_cifs:,} extracted CIFs and {sum(counts.values())} saved conventional models.")
    for category,n in sorted(tally.items()):
        print(f"{category}: {n:,}")


if __name__=="__main__":
    main()

