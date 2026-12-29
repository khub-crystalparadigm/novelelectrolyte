# Local research project index

Start with the current Word files in `findings/04_deliverables/Final_Revision/`. Earlier drafts and the Git checkout are preserved as reference copies. The latest reviewer-focused Word edits and the internal model analyses are saved in this local project.

## Current reviewer package

- [Marked manuscript, blue editorial and yellow scientific changes](<findings/04_deliverables/Final_Revision/Manuscript_Highlighted.docx>). [Word PDF preview](<findings/04_deliverables/Final_Revision/Word_PDF_Previews/Manuscript_Highlighted.pdf>).
- [Clean reading copy of the same manuscript](<findings/04_deliverables/Final_Revision/Manuscript_Clean.docx>). [Word PDF preview](<findings/04_deliverables/Final_Revision/Word_PDF_Previews/Manuscript_Clean.pdf>).
- [Final response letter with all 14 original comments and replies](<findings/04_deliverables/Final_Revision/Response_to_Reviewers_Final.docx>). [Word PDF preview](<findings/04_deliverables/Final_Revision/Word_PDF_Previews/Response_to_Reviewers_Final.pdf>).
- [Tables S1–S8 and Figure S1](<findings/04_deliverables/Final_Revision/Supplementary_Information.docx>). [Word PDF preview](<findings/04_deliverables/Final_Revision/Word_PDF_Previews/Supplementary_Information.pdf>).

## Source data, figures and model evidence

| Location | Contents |
| --- | --- |
| [Additional data](<additional data>) | Original uploads, raw database export, screening CIF archives, 8,006 extracted CIFs, and 7 recovered trajectory files. |
| [Base analysis scripts](<findings/01_code>) | BVSE and MD runners, structural checks, refits, plots, and document-building scripts. |
| [Structural and MD results](<findings/02_results>) | Candidate checks, CIF manifest, fine-grid shortlist, and recovered MSD curves and windows. |
| [BVSE outcome CSV](<findings/03_supplementary/BVSE_stage3_020A.csv>) | 8,006 material IDs with 7,211 completed searches and 795 failed rows. |
| [Updated BVSE run ZIP](<findings/04_deliverables/BVSE_Stage3_Run_Package_Updated.zip>) | All 8,006 CIFs, runner, charge assignments, and result table. |
| [Internal BVSE benchmark](<findings/05_internal_bvse_benchmark/README.md>) | Highlighted Word addendum, plots, local TabPFN checkpoints, full-context results, and eight saved conventional models. |
| [Original distance benchmark](<findings/06_full_reciprocal_distance/Summary.md>) | All 8,006 structures, classifier and regression reports, predictions, figures, and nine saved conventional models. |
| [Feature selection and SMOTE audit](<findings/07_feature_selection_audit/README.md>) | Column-by-column record and 168 reconstruction cases. |
| [Label and permutation audit](<findings/08_arrhenius_rank_audit/README.md>) | 7,211-row BVSE training matrix, split manifest, six paired inputs, all 720 permutations, and prefactor check. |
| [Matched model and MD sensitivity checks](<findings/09_bvse_grouped_sensitivity/Summary.md>) | Five folds, 40 saved models, matched TabPFN scores, MD scale and fit-window checks, and figures. |
| [Historical labels, model replay and shortlist audit](<findings/10_historical_provenance/README.md>) | Original Git data, 24 conventional model comparisons, TabPFN fallback check, and cross-check of 15 shortlisted structures and six MD fits. |
| [Local Git checkout](<git/novelelectrolyte>) | Repository archive and earlier committed revision materials. |

## File inventory and evidence

- [Complete local file inventory](<findings/00_audit/Local_File_Inventory.csv>). One CSV row per file, with its project path, category, byte size and last modification time. It also lists Git metadata, runtime dependencies, caches, and Word lock files where present. The inventory excludes its own CSV.
- [Local save verification](<findings/00_audit/Local_Save_Verification.json>). Key-file checksums, verified row counts, and checks of the current Word and PDF files. Checksums cover the key artifacts listed here.
