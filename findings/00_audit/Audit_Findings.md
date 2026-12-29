# Audit findings

## Scope of the current revision

The revision preserves the original 8,006-material screening and historical classifier analysis as reciprocal-distance proxy work. It adds a separately labeled BVlain calculation: 7,211 full-set successes with 795 failures, plus 0.10 Å calculations on the 15 previously shortlisted structures. These datasets are not merged into replacement labels, and the historical classifier was not retrained. The revised manuscript and reviewer replies describe this sequence and its limits.

The Stage 3 product residual is at most 4.44e-16. All 8,006 labels match the distance criterion. All 15 supplied CIF distances match the stored values to floating-point precision.

## Independent BVlain shortlist calculations

BVlain 0.25.1 used explicit charge-balanced oxidation states, Li⁺, a 10 Å cutoff, 100 neighbors, the default 0.74 scaling and a 5 eV search limit. The shortlist was selected before this calculation, so subset results cannot validate a full-dataset barrier threshold or establish a new ranking.

- Grid 0.2 Å. 15/15 structures evaluated. 3D barriers span 0.3906–1.1035 eV. Below 0.40 eV: mv-31101918.
- Grid 0.1 Å. 15/15 structures evaluated. 3D barriers span 0.3906–1.1035 eV. Below 0.40 eV: mv-31101918.

## Completed checks and disclosed evidence limitations

- BVSE: 7,211 of 8,006 structures computed at 0.20 Å; 795 remain failed after same-setting retry. The full output and failure categories are included. No labels were assigned to failures.
- Manuscript consistency: corrected the stale “full BVSE run pending” sentence, changed Table 1 initial count to 896,068 and the Stage 3 removal arithmetic to 888,062, and updated data/code availability to point to the review branch.
- Shortlist BVSE: 15 selected structures were evaluated at 0.10 Å. These calculations support the revised six-fit rank comparison, not a full-dataset ranking.
- Classifiers: historical metrics were reconciled and identified as reciprocal-distance proxy-label results. No classifier was retrained on the partial BVSE table.
- Figure 7 and feature importance: identified as archived XGBoost output; no verified TabPFN importance analysis is claimed.
- MD: six recovered trajectories were refit using original and common windows; a descriptive two-block check is included. Independent-run uncertainty is unavailable.
- Manuscript and response: all 14 reviewer comments have point-by-point responses, mapped manuscript edits, and supporting locations in Reviewer_Comment_Map.md. The abstract is 152 words; citation first use is sequential 1–34; no unmatched printed phrases were found by the document verifier.
- References: local mismatches and citation order were corrected. Full source-support and publisher-metadata verification remains an author check before submission.
- Front matter and submission: author names, affiliations, final disclosure and journal-managed metadata require author confirmation. This is a reviewer-response draft for author review, not a submission-ready final.

The CPU environment has no CUDA device. No long production trajectory was run. A 50-step CPU smoke test used MPtrj-efsm on 72 atoms. This tested execution only.

The numeric traceability index lists 2,409 printed tokens from Word text. The table-level checks, figures' source CSVs and Word change log accompany it. Unmatched provenance remains for electrochemical window calculation, archived model outputs, some reference support, and original simulation settings. This is not a zero-unmatched audit.

## Author sources and comparison

- CN112397779A, Table 2, Example 17. Li₂CaBr₄ experimental comparison. https://patents.google.com/patent/CN112397779A/en
- Guo et al., Journal of Materials Chemistry A, Table 1 and Methods. https://doi.org/10.1039/D4TA00721B
- He et al., statistical variances in MD. https://doi.org/10.1038/s41524-018-0074-y
- BVlain implementation and parameters. https://github.com/dembart/BVlain
- Materials instructions and generative AI policy. https://www.mdpi.com/journal/Materials/instructions
