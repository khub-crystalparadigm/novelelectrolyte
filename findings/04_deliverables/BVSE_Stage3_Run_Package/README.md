# Stage 3 BVSE run package

This folder contains the exact 8,006 CIFs whose names match the Stage 3 material IDs, a charge-guess JSON file, an audit of those guesses, an input manifest, the latest full-set results, and a parallel resumable BVlain runner.

At the 0.20 Å grid, 7,211 of 8,006 structures computed successfully. The remaining 795 were retried with the same settings and still failed: 693 promethium parameter lookups, 40 hydrogen parameter lookups, 56 formulas without a standard charge-balanced oxidation-state guess, and 6 other element or charge lookup errors. The full per-row output, including failure details, is in bvse_results.csv. The previous 175-row checkpoint is retained separately as bvse_results_initial_175.csv. The runner writes checkpoints after each 25 new calculations.

## Windows setup in VS Code or Antigravity

Open this folder as the workspace. In its integrated PowerShell terminal, create an environment and install the listed packages:

- py -3.13 -m venv .venv
- .\.venv\Scripts\Activate.ps1
- python -m pip install --upgrade pip
- python -m pip install -r requirements.txt

The recommended start is python run_bvse.py --workers 2 at the default 0.20 Å grid resolution. Four workers can be tried on a machine with enough memory by using python run_bvse.py --workers 4. Each process builds its own BVSE grid. On the development computer, two simultaneous worker processes used about 0.8 GB and 0.5 GB of memory. A GPU is not used by BVlain.

The default output is bvse_results.csv. Stop the process with Ctrl+C when needed. Restarting the same command resumes from the most recent complete checkpoint. To retry previously failed entries, run python run_bvse.py --workers 2 --retry-failed. The retry did not resolve the known unsupported species and missing charge assignments; do not treat failed rows as having barriers.

Use a different grid spacing only when the change is intentional. For example, python run_bvse.py --workers 4 --resolution 0.10 --output bvse_results_010A.csv uses a 0.10 Å grid and creates a separate results file.

## Input assumptions and results

The package uses BVlain 0.25.1 with Li⁺ as the mobile ion, a 10 Å cutoff, k = 100, f = 0.74, softBV covalent radii disabled, and a 5 eV percolation search limit. Results report E_1D, E_2D and E_3D in eV for each material ID.

Pymatgen's standard charge-neutral oxidation-state guesses, with Li fixed at +1, supplied one selected assignment for 7,950 structures. Of those, 892 formulas had multiple valid guesses and the first standard guess was selected. Fifty-six formulas had no standard guess and are recorded as failed. Review oxidation_state_guess_audit.csv before using ambiguous assignments as scientific conclusions. The selected maps are in oxidation_state_guesses.json.

A computed infinite barrier indicates that no corresponding percolating path was found within the configured 5 eV search. A failed row indicates an unsupported element, missing charge assignment, or another calculation error. Resolve these rows separately and preserve the original error in the results.

The pilot file bvse_100_cif_pilot.csv records a previous 90-structure smoke run. Eighty entries computed and ten failed. The failed rows include chemistries for which the installed BVlain parameter table does not provide the required species data. The full-set failure counts above reflect the completed retry.
