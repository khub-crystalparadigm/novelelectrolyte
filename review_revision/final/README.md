# Materials manuscript 4789655

The [submission package](../../findings/04_deliverables/Final_Revision/README.md) includes the matching Word drafts, Word PDF previews, standalone tables, correlation figure and supporting evidence.

The two manuscript files contain the same text, equations and figures. The highlighted copy identifies revisions to the original submission. The response letter preserves the reviewers' questions and gives section, table and figure locations. Use the supplement in this folder when reading the letter.

| Question | Where to check the evidence |
| --- | --- |
| How were the materials selected? | [Stage 3 screening table](../../datasets/STAGE-3%288006%29.csv), [screening audit](../data/audit_summary.json), manuscript §§3.2–3.3 and 4.2, supplementary Table S6 |
| Which classifier results are traceable? | [Archived per-model metric tables](../../class%20imbalance/metrics/), manuscript Tables 2–3 and §4.4. The detailed per-strategy files take precedence over the older consolidated report. |
| Which features and splits were used? | [Prepared training matrix](../../tabpfn/training_dataset.csv), [full input table](../data/final_8k_169_features.csv), Table S1 and §§3.4–3.6 |
| How did the 15 structures and six fitted trajectories compare? | [CIF and transport checks](../data/candidate_transport_checks.csv), [trajectory refits](../data/manuscript_fit_comparison.csv), [three fit windows](../data/fixed_window_fits.csv), [block estimates](../data/two_block_diagnostics.csv), Tables S2–S4 and Figure S1 |
| How do the geometric and physical screens compare? | [Full 0.20 Å-grid output](../data/BVSE_stage3_020A.csv), [0.10 Å shortlist](../data/bvlain_shortlist_fine.csv), Tables S5–S7 and [computed counts and rank statistics](Numerical_checks.json) |
| Where is the experimental comparison? | Manuscript §5.4 and reference 34, [CN112397779A, Table 2, Example 17](https://patents.google.com/patent/CN112397779A/en) |

From the repository root, run `python review_revision/code/build_final_revision.py` with python-docx, numpy and pandas installed. The script rebuilds the four documents from the preserved drafts and the numerical tables. It checks the one-to-one material join, retains failed calculations as a separate category and performs all 720 permutations for each six-material rank comparison.
