# Internal BVSE benchmark

This is the local companion to the manuscript and reviewer letter in `findings/04_deliverables/Final_Revision/`. Open `Internal_BVSE_Model_Benchmark_Highlighted.docx` for the method, model summary, figures, shortlisted material results and suggested manuscript wording. New results in the document are marked in yellow.

| File or folder | Contents |
| --- | --- |
| `results/material_manifest.csv` | 8,006 IDs, reduced composition groups, split membership, raw 1D/2D/3D outputs, error status and target labels. Failed rows have blank energy labels. |
| `results/run_metadata.json` | Training features, excluded source fields, split counts, file hashes and installed package versions. |
| `results/validation_strategies.csv` | Training variants and decision thresholds compared on validation. |
| `results/test_summary.csv` and `test_predictions.csv` | Held-out metrics, confusion counts and per-material predictions for the winning configuration of each conventional model and target. |
| `results/all_8006_conventional_predictions.csv` | Predictions from the eight saved conventional models for every Stage 3 ID. The split column identifies in-sample, validation, test and excluded rows. BVSE labels remain blank for the 795 calculation failures. |
| `results/models/` | Eight fitted conventional pipelines/estimators with feature order and thresholds. Load with joblib from this trusted local output only. |
| `results/logistic_coefficients.csv` | Standardized logistic coefficients for both targets. |
| `results/shortlist_barrier_comparison.csv` | Fine-grid barriers, coarse-grid 3D values and the six available accepted MD conductivity estimates. |
| `results/barrier_dimensions.csv`, `distance_vs_bvse.csv`, `failure_breakdown.csv` | Barrier coverage and comparison to the old selection rule. |
| `results/tabpfn_*` | Offline CPU inference log, context IDs and scores when completed. |
| `figures/` | Seven figures, each in both PNG and PDF. |

The two source CSVs are in the connected project's Git checkout under `git/novelelectrolyte/review_revision/data/`. The energy target is the strict comparison E₃ᴅ < 0.40 eV. Completed searches returning infinity at the 5 eV search limit are above the classification cutoff and appear separately from finite barriers in the coverage table. The 795 failed calculations are excluded.

Run these from this directory with the project's Python 3.13 environment. `deps/` supplies supplementary packages for this local run.

```powershell
python benchmark.py
$env:HF_HUB_OFFLINE='1'
$env:TABPFN_ALLOW_CPU_LARGE_DATASET='1'
python benchmark.py --tabpfn
python score_all_rows.py
python make_report.py
```

The TabPFN option uses the local `tabpfn-v2-classifier-v2_default.ckpt` checkpoint from the [official v2 classifier repository](https://huggingface.co/Prior-Labs/TabPFN-v2-clf). It uses the full training partition and performs inference locally on CPU. The previous 1,000-row sensitivity results are preserved separately in `results/tabpfn_1000_row_archive/`. The saved conventional models use the full training partition, subject to the validation-selected sampling variant.
