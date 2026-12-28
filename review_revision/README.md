# Reviewer revision package

Use the [final revision set](final/) for author review. It includes the [yellow-highlighted manuscript](final/Manuscript_Highlighted.docx), [clean manuscript](final/Manuscript_Clean.docx), [point-by-point reviewer letter](final/Response_to_Reviewers_Final.docx) and [supplement](final/Supplementary_Information.docx). Files under `manuscript/` are the earlier drafts used to prepare this set.

This folder gathers the revised manuscript and reviewer response, supporting calculations, code, and the BVSE run package. The files are a revision draft, not a claim that every full-dataset calculation succeeded.

## Deliverables

- `manuscript/Manuscript_DRAFT_not_for_submission.docx` — revised draft with reviewer comments integrated and no internal `[PENDING]` tags.
- `manuscript/Response_to_Reviewers.docx` — point-by-point responses to R1.1–R1.6 and R2.1–R2.8.
- `manuscript/Supplementary_Information.docx` — MSD tables, 15-structure fine-grid barriers, and Table S5 describing full-set BVSE coverage and failures.
- `Reviewer_Comment_Map.md` — maps each comment to manuscript locations, response, evidence, and scope.
- `data/BVSE_stage3_020A.csv` — all 8,006 Stage 3 IDs, 7,211 computed rows, and 795 failed rows with settings and errors.
- `data/BVSE_stage3_failure_summary.csv` — failure counts after retry.
- `data/bvlain_shortlist_fine.csv` — 0.10 Å barriers for the 15 shortlisted CIFs.
- `data/fixed_window_fits.csv`, `data/manuscript_fit_comparison.csv`, and `data/two_block_diagnostics.csv` — recovered MD trajectory refits and within-run check.
- `run_package/BVSE_Stage3_Run_Package_Updated.zip` — exact Stage 3 CIF package, charge guesses, runner, and current result table.
- `code/` — scripts used to audit, refit, revise, and render the documents.

## BVSE scope

The full Stage 3 run used BVlain 0.25.1 at 0.20 Å with Li⁺, 10 Å cutoff, k = 100, f = 0.74, softBV radii disabled, and 5 eV search limit. All 8,006 IDs match the CIF manifest. The 795 failed calculations were retried at the same settings and remained failed:

- 693 promethium parameter lookups;
- 40 hydrogen parameter lookups;
- 56 structures without a standard charge-balanced oxidation-state guess;
- 6 other element or charge lookup errors.

The manuscript does not assign barrier labels to failed rows or claim complete full-set energy labels. The 15 shortlisted structures have separate 0.10 Å calculations. For the six accepted MD fits, those fine-grid 1D/2D/3D barriers were used to recalculate the reviewer-requested rank correlations.

## Classifier scope

The archived classifier scores are corrected and described as historical results on the recorded reciprocal-distance labels. The 7,211 partial BVSE rows were not used to train a replacement classifier. The revision does not claim a verified TabPFN feature-importance result or a complete energy-label benchmark.

## Reproduction

Use `code/requirements.txt` for the document scripts and the run package README for BVlain setup. Rendering the Word files requires Microsoft Word. The verification report is `Word_Verification.json`.

- `manuscript/Research_Workflow_and_Reviewer_Revision_Guide.docx` — detailed workflow, 44 classifier inputs, filters, model and BVSE/MD settings, limitations, and comment-by-comment revision summary.
