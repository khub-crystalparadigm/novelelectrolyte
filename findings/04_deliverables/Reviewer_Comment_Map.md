# Reviewer comment change map

Each reviewer comment has a point-by-point reply in `Response_to_Reviewers.docx`. The table below shows where the manuscript changed and the evidence or limitation stated in that reply.

| Comment | Manuscript location | Response location | Supporting location | Evidence and scope |
| --- | --- | --- | --- |
| R1.1 | §4.4, Table 3, Figure 6, Conclusions | R1.1 | — | Corrected archived Random Forest, Logistic Regression and Gradient Boosting scores. These remain historical distance-label results; no shared-split model rerun is claimed. |
| R1.2 | Abstract, §§3.7, 4.5 and 5.3, Figure 7 caption, Conclusions | R1.2 | Figure 7 | Removed unsupported density and band-gap claims. Figure 7 is identified as archived XGBoost output, not verified TabPFN importance. |
| R1.3 | §§3.4–3.6 | R1.3 | — | Disclosed that feature-selection provenance is unavailable and that the historical SMOTE-NC ratio was selected using test F1. |
| R1.4 | §3.3, Equation 1 discussion, Table 4 note | R1.4 | Table 4 | Reports the common assumed prefactor and states that it has no recovered physical calibration; legacy values are not interpreted as physical conductivity estimates. |
| R1.5 | §3.8, §4.7, Figure 8 | R1.5 | Tables S2–S3, Figure S1 | Recovered six trajectories, reproduced original fit windows, reported three common windows, and included a descriptive two-block check. Independent-run uncertainty is not measured. |
| R1.6 | §1, Methods citations, reference list, typographical fixes | R1.6 | — | Corrected formula and citation mappings; verified first-use numbering [1]–[34]. |
| R2.1 | Introduction, §§4.7 and 5.4, Figure 8 caption, Conclusions | R2.1 | Figure 8 | Describes 13.2 mS/cm as a one-trajectory CHGNet MD prediction. |
| R2.2 | §4.7, Figure 8 | R2.2 | Table S3 | Refit the LiCaTbBr₆ trajectory over 20–720, 20–500 and 100–720 ps; conductivity changes are +0.014% and +0.305% from the reference window. |
| R2.3 | §3.3, §5.4 | R2.3 | Table S4 | States assumed Arrhenius prefactor and replaces the distance-proxy correlation with explicit 0.10 Å BVlain comparisons for six accepted MD fits. |
| R2.4 | §5.4 and Table 5 discussion | R2.4 | — | Compares 6.59 mS/cm predicted with 0.30 mS/cm reported at room temperature; phase equivalence is unresolved because the patent gives no phase assignment. |
| R2.5 | §4.4, Table 3, Figure 6, Conclusions | R2.5 | — | Reconciles archived classifier values and points to the detailed R1.1 response. |
| R2.6 | Tables 4–5 and §5.4 | R2.6 | — | Identifies two duplicated compositions and frames the rare-earth bromide MD results as complementary to Guo et al., without claiming first discovery. |
| R2.7 | Abstract | R2.7 | — | Abstract is 152 words. |
| R2.8 | Figures 1–8 | R2.8 | Figure S1 | Regenerated data-backed figures and rendered the manuscript to check page-size legibility. Figure 7 is retained as an archived XGBoost panel. |

## BVSE and model scope

The 0.20 Å Stage 3 run computed barriers for 7,211 of 8,006 structures. The 795 failed rows were retried and remained failed: 693 promethium parameter lookups, 40 hydrogen parameter lookups, 56 unavailable standard charge assignments, and 6 other element or charge lookups. The 15 shortlisted structures have separate 0.10 Å calculations. The manuscript does not claim that the full dataset has complete BVSE labels.

The historical classifier values were corrected and described as distance-label results. No new ML model was trained on the partial set of 7,211 barriers, and no energy-label TabPFN feature-importance result is claimed.
