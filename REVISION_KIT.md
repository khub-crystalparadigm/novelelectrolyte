# Research paper revision kit

Materials manuscript **4789655**, branch **`revision`**. The [submission files](findings/04_deliverables/Final_Revision/README.md) contain the current Word documents, Word PDF previews, figures and editable table sources.

| Item | Where to find it |
| --- | --- |
| Original submission | [materials-4789655-revision (1).docx](<materials-4789655-revision (1).docx>) |
| Original reviewer comments | [Response to Reviewer's comments.docx](<Response to Reviewer's comments.docx>) |
| Revised manuscript and reviewer replies | [Final revision](findings/04_deliverables/Final_Revision/README.md) and [reviewer comment map](findings/04_deliverables/Final_Revision/Reviewer_Comment_Map.md) |
| Initial screening data and model labels | [Stage 3 CSV](<datasets/STAGE-3(8006).csv>), [44-descriptor training CSV](tabpfn/training_dataset.csv), [original uploaded tables](<additional data/uploads/>) and [historical audit](findings/10_historical_provenance/README.md) |
| Final BVSE calculations | [All 8,006 Stage 3 outcomes](findings/03_supplementary/BVSE_stage3_020A.csv), [failure summary](findings/03_supplementary/BVSE_stage3_failure_summary.csv), [15 fine-grid results](findings/02_results/bvlain_shortlist_fine.csv) and [BVSE training labels](findings/08_arrhenius_rank_audit/training_dataset_BVSE_3D.csv) |
| Original structures and MD | [8,006 Stage 3 CIFs](<additional data/drive_stage3_cifs/>), [15 shortlisted CIFs](datasets/top_15_cif/), [six raw MD case folders](<additional data/drive_md_source/>) and [six refits](findings/02_results/drive_md_refits/) |
| Spearman and Pearson evidence | [Paired inputs and all 720 permutations](findings/08_arrhenius_rank_audit/README.md), [correlation figure](findings/04_deliverables/Final_Revision/Figures_and_Tables/Spearman_Rank_Comparison.png) and the [internal analysis tables](findings/08_arrhenius_rank_audit/Revision_Analysis_Tables_Internal.docx) |
| Classifiers and TabPFN | [Archived models and imbalance experiments](<class imbalance/>), [TabPFN notebook](tabpfn/), [local TabPFN v2 benchmark and weights](findings/05_internal_bvse_benchmark/), [full reciprocal-distance run](findings/06_full_reciprocal_distance/) and [matched BVSE comparison](findings/09_bvse_grouped_sensitivity/) |

## Findings folders

| Folder | Contents |
| --- | --- |
| [00 Audit](findings/00_audit/) | Research inventory, verification records and audit sources |
| [01 Code](findings/01_code/) | Data checks, BVSE, CHGNet MD, MSD fitting, plots and Word report builders |
| [02 Results](findings/02_results/) | Numerical results, all six trajectory refits, plots and structure checks |
| [03 Supplementary](findings/03_supplementary/) | Full Stage 3 BVSE output, failure summary and earlier supplement |
| [04 Deliverables](findings/04_deliverables/) | Submission folder, project guides, earlier drafts and standalone BVSE run kit |
| [05 Internal BVSE benchmark](findings/05_internal_bvse_benchmark/) | Five model families, saved models, weights, predictions and scores |
| [06 Full reciprocal distance](findings/06_full_reciprocal_distance/) | Full-row geometric classification and numeric regression |
| [07 Feature selection](findings/07_feature_selection_audit/) | Reconstruction of the 169-column to 44-descriptor workflow and SMOTE-NC audit |
| [08 Arrhenius and rank audit](findings/08_arrhenius_rank_audit/) | Label joins, prefactor reconstruction, exact rank tests and permutation records |
| [09 Grouped sensitivity](findings/09_bvse_grouped_sensitivity/) | Matched model comparison, composition-grouped folds and MD sensitivity |
| [10 Historical provenance](findings/10_historical_provenance/) | Original labels, 24 classifier replays, TabPFN fallback and shortlist audit |

## What the evidence supports

- The initial classifier target is a geometric cutoff. It matches the saved labels for all 8,006 structures and reproduces all 15 original shortlist IDs after filtering. A separate final BVSE run completed 7,211 structures. The other 795 have documented failures and remain without BVSE labels.
- Random Forest and Logistic Regression achieved their highest archived test F1 within their respective strategies in the unweighted runs, at 0.8706 and 0.8372. The current manuscript separates the archived TabPFN notebook baseline from the older unsupported tuning and oversampling tables.
- The six archived 300 K trajectories reproduce the original accepted MD fits. LiCaTbBr₆ was the highest-conductivity structure among those six. The fit-window and two-block checks describe variation within the recovered trajectory. Independent-run uncertainty remains unquantified.
- The original Spearman comparison gave −0.43 for the archived and MD conductivity columns. Pairing the computed 3D BVSE barriers with the same six MD cases gave Spearman −0.17 and Pearson −0.14, both with exact p ≈ 0.75. The revision withdraws the claim that MD validates the BVSE ranking.

## Reproduce the files

Use Git LFS to retrieve large files. After cloning the `revision` branch, run `git lfs pull` from the repository root. The [evidence manifest](findings/00_audit/Revision_Kit_Verification.json) records the validated case IDs, frame counts and artifact checksums. The older workspace inventory under `findings/00_audit/` is preserved as a local research snapshot.

```powershell
python -m pip install -r findings/01_code/requirements.txt
python -m pip install -r findings/05_internal_bvse_benchmark/requirements-local-tabpfn.txt
python findings/04_deliverables/release_tools/verify_revision_kit.py
python findings/04_deliverables/release_tools/build_delivery_assets.py
python findings/01_code/analyze_recovered_md.py
```

The Word files in `findings/04_deliverables/Final_Revision/` are the source for the submission. The asset builder exports their Table 4 and Table 5 values directly. The reviewer letter and its figures carry the additional methodological explanations and MSD refits. The expanded BVSE tables and model benchmarks are preserved with the research analyses. For the current figures, see the [image and table guide](findings/04_deliverables/Final_Revision/Figures_and_Tables/README.md).

**Built with PriorLabs-TabPFN** for the internal benchmarks. [TabPFN license](licenses/Prior_Labs_TabPFN_v2_LICENSE.txt) · [Third-party source notices](licenses/README.md)
