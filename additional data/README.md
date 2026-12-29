# Additional research data

This folder preserves local copies of the files supplied for the manuscript revision. Copies of supplied files were verified against their sources using SHA-256.

| Folder | Contents |
| --- | --- |
| [uploads](uploads/) | The 15-candidate conductivity report with MSD graphs, the ionic-conductivity methodology, the original feature matrix, and the supplied 8,000-material screening CSV. |
| [drive_md_source](drive_md_source/) | The files recovered from the shared Drive for the six MD cases, including the trajectories, available MSD CSVs, logs, checkpoint metadata, and conductivity summaries. The [source manifest](drive_md_source/manifest.json) records the Drive file IDs and checksums. |
| [reference](reference/) | The supplied manuscript revision brief, LiTraj barrier datasets, the original [8006_compounds_CIFs.zip](reference/8006_compounds_CIFs.zip), [initial material database export](reference/initial_material_database_export.csv), and CN112397779A.pdf. |
| [drive_stage3_cifs](drive_stage3_cifs/) | Exactly the 8,006 extracted CIFs whose IDs match the Stage 3 screen. |

`final_8k_169_features.csv` contains 8,006 material records and 169 columns. `bvse 8k.csv` is a byte-for-byte copy of the repository’s Stage 3 data and records the reciprocal-distance screening proxy.

The later upload [bvse 8k (1).csv](uploads/bvse%208k%20%281%29.csv) has the same 8,006 IDs in the same order and the same columns. The five changed numerical columns equal the earlier values rounded to the precision displayed in the new upload. All 8,006 entries in `estimated_barrier` remain reciprocal distances.

BVEL13k contains periodic structures and calculated 1D, 2D and 3D Li⁺ percolation barriers for 12,807 Materials Project IDs. The archive was verified against the supplied ZIP with SHA-256. The [ID-overlap audit](../findings/02_results/bvel13k_id_overlap.csv) lists 833 exact ID matches to Stage 3. All 833 share the same reduced formula, and 831 share the same site count. The volume per atom differs by more than 5% for 101 matches. Confirm the geometry and calculation protocol before reusing a benchmark barrier as a screening label. [LiTraj dataset paper](https://www.nature.com/articles/s41524-025-01571-z)

nebBVSE122k contains 122,421 BVSE-NEB lithium-vacancy hop barriers in eV for 11,290 Materials Project IDs. The [hop-overlap audit](../findings/02_results/nebBVSE122k_id_overlap.csv) finds 707 exact Stage 3 ID matches and 4,056 individual hop barriers. All 707 also occur in BVEL13k, and none of the 15 mv-prefixed shortlist IDs occurs in this archive. The XYZ geometries include a vacancy and migration-path centroid, so they are not complete CIFs of the equilibrium parent structures. Per-hop barriers provide useful comparison data, but taking their minimum or median does not reproduce a 1D, 2D, or 3D percolation barrier.

The original linked spreadsheet export contains 896,068 rows and 896,068 unique material IDs. The repository README gives 896,069. The supplied export is preserved under reference.

The CIF link supplied by the authors contains exactly 8,006 CIFs. Filenames match all 8,006 Stage 3 IDs, with no extras or omissions. Pymatgen parsed all files as ordered structures. Every composition and site count matches the Stage 3 record. See [stage3_cif_manifest.csv](../findings/02_results/stage3_cif_manifest.csv). For the initial BVlain calculation, Pymatgen's standard oxidation-state guesses with Li⁺ fixed returned one charge-balanced assignment for 7,950 structures. The first standard guess is recorded for 892 ambiguous compositions. No standard guess was found for 56 structures. These assumptions and unresolved cases are recorded in [oxidation_state_guess_audit.csv](../findings/02_results/oxidation_state_guess_audit.csv). The full calculation runs at 0.20 Å grid resolution. Its settings and progress are in [run_bvlain.py](../findings/01_code/run_bvlain.py) and [bvse_full_stage3.csv](../findings/02_results/bvse_full_stage3.csv).

The [MD refits and regenerated figures](../findings/02_results/drive_md_refits/) are in the findings folder.
