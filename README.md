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
    H --> I["TabPFN / XGBoost ML Model Selection"]
    I --> J["Top 15 Candidate CIF Selection"]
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

### 3. Machine Learning & Class Imbalance Benchmark ($N = 8,006$, 15% Holdout Test Set)

| Model | Baseline F1 | Class Weighting F1 | Threshold Tuning F1 | Best SMOTE-NC F1 | Best Approach | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| 👑 **TabPFN** | **0.9091** | *N/A (Fixed Prior)* | **0.9143** | **0.9143** | **Threshold Tuning ($\tau=0.40$)** | **0.9815** |
| ⚡ **XGBoost** | 0.8864 | 0.8632 | 0.8889 | 0.8889 | **Threshold Tuning ($\tau=0.90$)** | 0.9601 |
| 🌲 **Gradient Boosting** | 0.8571 | 0.8556 | 0.8851 | 0.8736 | **Threshold Tuning ($\tau=0.85$)** | 0.9619 |
| 🌳 **Random Forest** | 0.8706 | 0.8495 | 0.8353 | 0.8757 | **SMOTE-NC (20% share)** | 0.9655 |
| 📈 **Logistic Regression**| 0.8372 | 0.7830 | 0.8315 | 0.8427 | **SMOTE-NC (20% share)** | 0.9306 |

- **Key Finding**: TabPFN achieved state-of-the-art performance (**0.9143 Test F1**, **0.9815 PR-AUC**).
- **Oversampling Optimum**: SMOTE-NC peaked at **20% minority share** across all models; higher ratios (30–40%) degraded precision due to feature boundary blurring.

### 4. Molecular Dynamics (MD) Validation Highlights
From the top candidate materials evaluated via MD simulations:
- **Top Performer (`mv-24017966`)**: High diffusivity ($D = 6.17 \times 10^{-7}\text{ cm}^2/\text{s}$) yielding an ionic conductivity $\sigma = 13.17\text{ mS/cm}$ ($R^2 = 0.9996$, Reliable).
- **Secondary Candidates**: `mv-24017972` ($\sigma = 8.82\text{ mS/cm}$) and `mv-24017957` ($\sigma = 7.02\text{ mS/cm}$).

---

## 🛠️ Prerequisites & Installation

To run the pipeline scripts and notebooks across this repository, install the standard Python dependencies:

```bash
pip install tabpfn xgboost scikit-learn imbalanced-learn pandas numpy matplotlib seaborn
```

---

## 🚀 Quick Start & Usage

### 1. Running TabPFN API Classification Notebook
Navigate to the `tabpfn/` folder and launch the Jupyter Notebook:
```bash
cd tabpfn
jupyter notebook tabpfn_api_classification.ipynb
```

### 2. Executing Class Imbalance Experiments
Navigate to `class imbalance/code/` to reproduce the machine learning benchmark:
```bash
cd "class imbalance/code"
# Run standard 4-model pipeline
python standard_models_pipeline.py

# Run SMOTE-NC sensitivity study
python smote_sensitivity_pipeline.py

# Run 5-model SMOTE curve plotting script
python plot_5models_smote.py
```

### 3. Reviewing Sub-Package Reports
Detailed technical guides and LaTeX snippets for manuscript preparation are available in:
- [`class imbalance/04_master_comparison_and_paper_guide.md`](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/class%20imbalance/04_master_comparison_and_paper_guide.md)
- [`barrier/reports/BVSE_barrier_classification_and_distribution.md`](file:///c:/Users/dsant/OneDrive/Pictures/Desktop/novelelectrolyte/barrier/reports/BVSE_barrier_classification_and_distribution.md)

---

## 🔗 Data Availability Statement

The complete raw initial dataset (`896069.csv`) is hosted on Google Sheets due to file size limits:  
👉 [Access 896069 Dataset (Google Sheets)](https://docs.google.com/spreadsheets/d/1twHcNdqzp9Y6izD97jlPyzK0T0b6Gt5vJCULKoWGcUg/edit?usp=drive_link)

All downstream datasets (`STAGE-1` through `STAGE-7`), feature matrices, and evaluation output files are fully accessible within this repository.
