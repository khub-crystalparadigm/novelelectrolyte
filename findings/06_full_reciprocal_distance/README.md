# Full reciprocal-distance benchmark

Read [Summary.md](Summary.md) for the results. These runs describe the original geometric target from the paper. The classification target is the strict cutoff `1/min_distance < 0.40 Å⁻¹`. The regression target is the actual value `1/min_distance` in inverse ångströms. When the stored distance is available, the reciprocal formula gives the target directly.

- [Split and target manifest](results/material_manifest.csv) covers every original Stage 3 ID, including the structures with failed BVSE calculations.
- [Classifier metrics](results/all_classification_metrics.csv) and [numeric regression metrics](results/all_regression_metrics.csv) report held-out results for the two tasks.
- [Conventional predictions for all rows](results/all_8006_conventional_model_outputs.csv) identify the split for every prediction. Treat training-row predictions as in-sample.
- [Classification metrics on the previous test IDs](results/classification_on_original_1442_ids.csv) preserve the overlap with the earlier evaluation cohort. The training dataset for this extension is larger, so use the earlier paired run to isolate the change from geometric labels to BVSE labels.
- [Verification record](results/verification.json) and [split counts and source checksum](results/manifest_summary.json) document coverage and metric checks.

The split keeps reduced compositions together. The 64 input features and prior split assignments come from the internal BVSE benchmark. The old training subset used to select those features remains within training. The conventional classifier settings and validation selection follow the earlier benchmark. Each TabPFN run uses a whole training context and one ensemble member. The separate regression estimators predict values in Å⁻¹.

```powershell
python run.py conventional
$env:TABPFN_ALLOW_CPU_LARGE_DATASET='1'
$env:TABPFN_DISABLE_TELEMETRY='1'
$env:HF_HUB_OFFLINE='1'
python run.py classification
python run.py regression
python summarize.py
```

The scripts use the connected project's Python installation and dependencies in `findings/05_internal_bvse_benchmark/deps/`. The adjacent benchmark folder stores the two checkpoints. Checkpoint sources are the official [TabPFN v2 classifier](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) and [TabPFN v2 regressor](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) repositories. All model inference runs locally.
