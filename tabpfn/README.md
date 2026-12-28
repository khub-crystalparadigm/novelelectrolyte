# TabPFN cloud baseline

> **Label and result status:** `training_dataset.csv` and the archived notebook metrics use the historical reciprocal-distance labels, not verified BVSE barriers. The notebook can reproduce a proxy-label baseline when configured with a valid token/checkpoint. It does not provide a verified energy-label model or a TabPFN feature-importance result for the revision.

The notebook loads the checked-in `training_dataset.csv` and uses the same stratified 70/15/15 material-ID split as the benchmark scripts. It reports validation and test metrics and writes baseline predictions with material IDs to the run directory.

1. Install the [benchmark dependencies](../README.md#reproducing-the-classifier-pipeline) and Jupyter.
2. Set `TABPFN_TOKEN` in the environment before launching Jupyter. Revoke or rotate the credential that was previously committed. Keep the replacement in the environment.
3. Set `TABPFN_MODEL_PATH` to the exact cloud checkpoint to evaluate. Optionally set `ELECTROLYTE_RUN_DIR` to the directory used for your other benchmark runs. It defaults to `runs/review` at the repository root.
4. From this checkout, open `tabpfn_api_classification.ipynb` and run the cells. The results are saved in the `tabpfn_notebook` subdirectory of the run directory.

For threshold tuning and SMOTE-NC evaluation, use the [full benchmark workflow](../README.md#reproducing-the-classifier-pipeline).
