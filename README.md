# 🔋 Novel Solid-State Electrolyte Discovery & Screening Suite

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Machine Learning](https://img.shields.io/badge/ML-TabPFN%20%7C%20XGBoost%20%7C%20Scikit--Learn-green.svg)](https://github.com/tabpfn/tabpfn)
[![Domain](https://img.shields.io/badge/Domain-Materials%20Science%20%26%20Solid--State%20Electrolytes-orange.svg)]()
[![Status](https://img.shields.io/badge/Status-Research%20Pipeline%20Complete-brightgreen.svg)]()

A comprehensive, end-to-end computational materials science research suite for screening and discovering **fast lithium-ion solid-state electrolyte materials**. This repository integrates multi-stage dataset filtering, Bond Valence Site Energy (BVSE) migration barrier calculations, machine learning benchmarking for severe class imbalance (~7.14% positive minority share), prior-data fitted network classification (TabPFN), and Ab-Initio / Molecular Dynamics (MD) validation for top candidate materials.

---

## 🗺️ Research Pipeline Architecture

```mermaid
flowchart TD
    A["Raw Dataset (N = 896,069)"] --> B["Stage 1-7 Filtering & Preprocessing"]
    B --> C["Screened Electrolyte Dataset (N = 8,006)"]
    C --> D["BVSE Migration Barrier Estimation"]
    D --> E{"Fast Conductor? (ΔE_est < 0.40 eV)"}
    E -- "Yes (7.14%, N = 572)" --> F["Positive Minority Class"]
    E -- "No (92.86%, N = 7,434)" --> G["Negative Majority Class"]
    F & G --> H["Class Imbalance Benchmarking Suite"]
    H --> I["TabPFN / conventional classifier comparison"]
    C --> J["BVSE-ranked shortlist after screening (15 CIFs)"]
    J --> K["Molecular Dynamics (MD) Simulation"]
    K --> L["Final Conductive Electrolyte Discovery (e.g. σ ≈ 13.17 mS/cm)"]
```

---

## 📁 Repository Structure

Below is the high-level layout of the workspace. Each major subdirectory contains its own dedicated documentation and assets:

| Directory | Description | Link |
| :--- | :--- | :---: |
| 📂 [`datasets/`](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/datasets/README.md) | Multi-stage datasets (`STAGE-1` through `STAGE-7`), data attrition logs, Google Sheets link for raw data, and CIF structure files for top candidates (`top_15_cif/`). | [Read Documentation](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/datasets/README.md) |
| 📂 [`barrier/`](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/barrier/README.md) | Estimated migration barrier ($\Delta E_{\text{est}}$) distribution statistics ($N = 8,006$), publication-quality graphics, and fast vs. slow kinetic screening summary metrics. | [Read Documentation](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/barrier/README.md) |
| 📂 [`class imbalance/`](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/class%20imbalance/README.md) | Extensive empirical benchmark on handling severe class imbalance (~7.14% minority prevalence) across 5 ML models (TabPFN, XGBoost, Gradient Boosting, Random Forest, Logistic Regression) using 3 techniques (Weighting, Thresholding, SMOTE-NC). | [Read Documentation](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/class%20imbalance/README.md) |
| 📂 [`tabpfn/`](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/tabpfn/README.md) | TabPFN Cloud API pipeline implementation, executable Jupyter notebook (`tabpfn_api_classification.ipynb`), evaluation metrics, and prediction outputs. | [Read Documentation](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/tabpfn/README.md) |
| 📂 [`MD results/`](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/MD%20results/md_results.csv) | Molecular Dynamics simulation results (`md_results.csv`) for the top 15 candidate materials, including diffusion coefficients ($D$), ionic conductivity ($\sigma$), and fit quality ratings. | [View CSV Data](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/MD%20results/md_results.csv) |

---

## 📊 Summary of Key Research Findings

### 1. Data Processing & Screening Pipeline
- **Raw Initial Database**: 896,069 entries (accessible via [Google Sheets](https://docs.google.com/spreadsheets/d/1twHcNdqzp9Y6izD97jlPyzK0T0b6Gt5vJCULKoWGcUg/edit?usp=drive_link)).
- **Screened Analysis Subset**: 8,006 solid-state inorganic materials characterized by 44 compositional and crystal structure descriptors (MAGPIE atomic features + Matminer space group/centrosymmetry).
- **Refined Final Candidates**: Progressive reduction down to Stage 7 ($N = 346$) and top 15 candidates extracted into CIF format.

### 2. BVSE Migration Barrier Distribution ($N = 8,006$)
- **Mean $\pm$ Std Dev**: $0.5691 \pm 0.1120\text{ eV}$ (Median: $0.5647\text{ eV}$, IQR: $0.0931\text{ eV}$)
- **Fast Conductors ($\Delta E_{\text{est}} < 0.40\text{ eV}$)**: **572 materials ($7.14\%$)** (Positive Class)
- **Slow Conductors ($\Delta E_{\text{est}} \ge 0.40\text{ eV}$)**: **7,434 materials ($92.86\%$)** (Negative Class)
- **Imbalance Ratio**: $\approx 13.0 : 1$ (Slow : Fast)

### 3. Machine Learning and Class Imbalance

The checked-in metrics and plots document earlier runs. Rebuild the classifier comparison and SMOTE-NC sensitivity figure with the workflow below. The benchmark uses one shared stratified split and selects thresholds and oversampling ratios on validation F1.

### 4. Molecular Dynamics (MD) Validation Highlights
From the top candidate materials evaluated via MD simulations:
- **Top Performer (`mv-24017966`)**: High diffusivity ($D = 6.17 \times 10^{-7}\text{ cm}^2/\text{s}$) yielding an ionic conductivity $\sigma = 13.17\text{ mS/cm}$ ($R^2 = 0.9996$, Reliable).
- **Secondary Candidates**: `mv-24017972` ($\sigma = 8.82\text{ mS/cm}$) and `mv-24017957` ($\sigma = 7.02\text{ mS/cm}$).

---

## Run the classifier benchmark

Use Python 3.10 or later. Install the scientific packages and the official Prior Labs cloud client.

```bash
python -m pip install numpy pandas scikit-learn matplotlib seaborn xgboost imbalanced-learn tabpfn-client
```

From the repository root, run the steps in order with the same `--run-dir`. Use a new directory for each new experiment. The first step saves the material IDs and dataset checksum in `split_manifest.csv`, and the other steps read that manifest. The split is stratified 70/15/15 with seed 42.

```bash
python "class imbalance/code/standard_models_pipeline.py" --run-dir runs/review
python "class imbalance/code/smote_sensitivity_pipeline.py" --run-dir runs/review
python "class imbalance/code/tabpfn_pipeline.py" --run-dir runs/review --model-path YOUR_TABPFN_MODEL_PATH
python "class imbalance/code/plot_5models_smote.py" --run-dir runs/review
```

Set `TABPFN_TOKEN` in the environment before the TabPFN step and replace `YOUR_TABPFN_MODEL_PATH` with the checkpoint available to your account. The TabPFN step sends the labeled training features and the evaluation features to Prior Labs for cloud inference. It requires a working credential and does not fall back to synthetic scores. The checkpoint and client version are saved in the run directory. See the [TabPFN client documentation](https://github.com/PriorLabs/tabpfn-client).

The final step writes `final_comparison_report.csv` with the measured test F1 and average precision for each strategy, and flags the strategy with the highest validation F1 for each model. Conventional threshold tuning starts from class-weighted models. The SMOTE-NC plot shows validation F1 at each ratio. The test results use only the validation-selected SMOTE-NC ratio per model.

The [TabPFN notebook](tabpfn/README.md) supports a standalone baseline on the same split. The [class imbalance reports](<class imbalance/README.md>) describe earlier runs.

---

## 🔗 Data Availability Statement

The complete raw initial dataset (`896069.csv`) is hosted on Google Sheets due to file size limits:  
👉 [Access 896069 Dataset (Google Sheets)](https://docs.google.com/spreadsheets/d/1twHcNdqzp9Y6izD97jlPyzK0T0b6Gt5vJCULKoWGcUg/edit?usp=drive_link)

All downstream datasets (`STAGE-1` through `STAGE-7`), feature matrices, and evaluation output files are fully accessible within this repository.
