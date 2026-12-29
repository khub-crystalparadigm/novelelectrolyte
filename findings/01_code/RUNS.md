# Reproduce the current reviewer revision

Run these commands from the project folder. The reviewer draft and response are in `findings/04_deliverables/`; result tables are under `findings/02_results/` and `findings/03_supplementary/`.

## BVSE results

`additional data/uploads/bvse_results.csv` contains 8,006 Stage 3 IDs at 0.20 Å. The current retry output is `findings/02_results/bvse_results_retry.csv`: 7,211 computed and 795 failed. The same 795 were retried with the same settings and remained failed because BVlain lacks relevant species parameters or the structures have no supported standard charge assignment. The per-row details and summary are copied to `findings/03_supplementary/`.

The 15 shortlisted CIFs have separate BVlain calculations at 0.20 Å and 0.10 Å. The fine-grid values used for the Reviewer 2.3 rank comparison are in `findings/02_results/bvlain_shortlist_fine.csv`. No barrier labels are assigned to the 795 failed full-set rows.

## Reviewer response and documents

The current manuscript has no internal `[PENDING]` tags. Missing source facts are stated as limitations rather than inferred. The response contains all 14 comments and is checked against the rendered manuscript. Generate the documents in this order:

```powershell
python findings/01_code/revise_word.py
python findings/01_code/make_review_reports.py
python findings/01_code/render_review.py findings/04_deliverables/Manuscript_DRAFT_not_for_submission.docx findings/04_deliverables/Response_to_Reviewers.docx findings/03_supplementary/Supplementary_Information.docx
python findings/01_code/verify_word.py
```

The renderer requires Microsoft Word. It exports temporary PDFs and contact sheets.

## Classifier status

The archive scores were corrected from the detailed historical CSVs. They remain results on the recorded reciprocal-distance labels and are not a new BVSE classifier run. No TabPFN importance analysis is claimed. A replacement benchmark could use the 7,211 computed barriers only after reviewing charge assignments, feature leakage, group splits, and the bias caused by 795 missing labels. A new TabPFN run also requires an authorized token and a recorded checkpoint. The current draft does not claim that this replacement was run.

## Molecular dynamics status

The six recovered trajectories were refit and compared with the original windows. All six have common-window fits and two-block diagnostics in `findings/02_results/drive_md_refits/`. LiCaTbBr₆ changes by less than 0.31% across the three tested windows. These are within-trajectory checks; no independent production trajectories were run, so between-run uncertainty is not available.

## Verified local workflow

```powershell
python -m pip install -r findings/01_code/requirements.txt
python findings/01_code/audit_data.py
python findings/01_code/check_references.py
python findings/01_code/run_bvlain.py
python findings/01_code/run_bvlain.py --resolution 0.10 --output findings/02_results/bvlain_shortlist_fine.csv
```

`run_bvlain.py` defaults to the 15 shortlisted CIFs. Do not point it at the full 8,006 structures without validated charge maps and a reviewed treatment for unsupported species.
