# Novel Solid-State Electrolyte Discovery and Screening

**Built with PriorLabs-TabPFN** for the internal model benchmarks. The redistributed v2 checkpoints are accompanied by the [Prior Labs license](licenses/Prior_Labs_TabPFN_v2_LICENSE.txt).

Start with the [revision kit](REVISION_KIT.md) and the [final submission files](findings/04_deliverables/Final_Revision/README.md). The branch contains the original submission and review comments, the marked and clean revisions, the point-by-point response, and the code and data that support them.

## Important status of the screening labels

The archived Stage 3 field named `estimated_barrier` is the reciprocal of an interatomic distance, not a calculated BVSE migration barrier. The historical 572/8,006 cutoff and classifier labels therefore describe a distance-based proxy. They must not be described as a measured or computed BVSE fast/slow classification.

A separate BVlain 0.25.1 run at 0.20 Å returned actual 1D, 2D, and 3D percolation barriers for 7,211 of 8,006 Stage 3 structures. The other 795 failed after retry because of unsupported species parameters or unavailable oxidation-state assignments. The 15 shortlisted CIFs have separate 0.10 Å calculations. The manuscript reports these limits and does not claim complete full-dataset BVSE labels.

The manuscript’s historical classifier metrics describe the original distance labels. The [internal benchmarks](findings/05_internal_bvse_benchmark/README.md) compare those labels with calculated 3D BVSE labels on 7,211 completed structures. The [historical audit](findings/10_historical_provenance/README.md) records the classifier replay and traces the old TabPFN tuning table to its fallback.

## Archived workflow

```mermaid
flowchart TD
    A[Initial export: 896,068 unique IDs] --> B[Stage 3: 8,006 structures]
    B --> C[Historical reciprocal-distance cutoff: 572]
    C --> D[Further archived filters: 346]
    D --> E[Distance-selected shortlist: 15 CIFs]
    E --> F[CHGNet MD trajectories]
    B --> G[Separate BVlain run: 7,211 computed, 795 failed]
    E --> H[Fine-grid BVlain: 15 structures]
```

The repository README originally listed 896,069 initial entries. The supplied spreadsheet export contains 896,068 unique IDs; the one-entry discrepancy is documented in the revision audit.

## Repository contents

- `datasets/` — archived Stage 1–7 tables and shortlisted CIFs.
- `barrier/` — historical distribution figures and summaries. These reflect the reciprocal-distance proxy; see its README before using them.
- `class imbalance/` — archived classifier metrics and a reproducible benchmark pipeline. The historical metrics use proxy labels.
- `tabpfn/` — archived TabPFN workflow and outputs; no verified model-importance claim is made in the revision.
- `MD results/` — archived conductivity summary for the 15 shortlisted structures.
- `review_revision/` — revised manuscript, point-by-point responses, supplementary data, results, scripts, and run package.

## Reproducing the classifier pipeline

Use Python 3.10 or later. Install the packages and Prior Labs client:

```bash
python -m pip install numpy pandas scikit-learn matplotlib seaborn xgboost imbalanced-learn tabpfn-client
```

From the repository root, run each step with the same `--run-dir`. The first step records the IDs and dataset checksum in `split_manifest.csv`; subsequent steps use that manifest.

```bash
python "class imbalance/code/standard_models_pipeline.py" --run-dir runs/review
python "class imbalance/code/smote_sensitivity_pipeline.py" --run-dir runs/review
python "class imbalance/code/tabpfn_pipeline.py" --run-dir runs/review --model-path YOUR_TABPFN_MODEL_PATH
python "class imbalance/code/plot_5models_smote.py" --run-dir runs/review
```

Set `TABPFN_TOKEN` in the environment before the TabPFN step and replace `YOUR_TABPFN_MODEL_PATH` with a checkpoint available to your account. The TabPFN step sends labeled training and evaluation features to Prior Labs for cloud inference. These commands require valid labels as input. Running them on the archived proxy labels reproduces a proxy-label benchmark, not BVSE validation.

## Molecular-dynamics interpretation

The recovered trajectories reproduce the archived material-specific MSD fits. LiCaTbBr₆ gives 13.17 mS/cm in the 20–720 ps window and changes by less than 0.31% across the tested windows of that same trajectory. This is a single-trajectory CHGNet MD prediction; it is not an independently replicated or experimental conductivity. The other five trajectories show differing sensitivity to a common fit window.

## Data availability

The original 896,068-entry export is linked from the archived data documentation. Downstream tables and the current revision results are available in this repository, including the full Stage 3 BVSE table with computed/failed status under `review_revision/data/`.
