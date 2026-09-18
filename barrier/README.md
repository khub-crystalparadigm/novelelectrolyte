# Barrier: Estimated Migration Barrier Distribution & Classification Package

This dedicated package contains all dataset statistics, high-resolution figures, and reports focused exclusively on the **estimated migration barrier distribution across the dataset as a whole ($N = 8,006$)** and the **fast vs. slow kinetic classification**.

All 1D, 2D, and 3D pathway references have been excluded.

---

## Directory Structure

```
barrier/
├── README.md                                  # Package guide and summary
├── reports/
│   └── BVSE_barrier_classification_and_distribution.md # Dedicated standalone report
├── figures/
│   ├── BVSE_barrier_distribution.png          # 300 DPI distribution figure (Full Dataset N=8,006)
│   ├── BVSE_barrier_distribution_600dpi.png   # 600 DPI archival publication graphic
│   └── BVSE_barrier_distribution.pdf          # Scalable vector graphics PDF
└── data/
    ├── BVSE_barrier_statistics.csv            # Summary metrics for full dataset (N=8,006)
    └── BVSE_screening_summary.csv             # Kinetic screening retention counts (Fast vs. Slow)
```

---

## Key Results Summary (Dataset as a Whole, $N = 8,006$)

### 1. Estimated Migration Barrier Distribution
- **Total Compounds ($N$)**: $8,006$
- **Mean $\pm$ Standard Deviation**: $0.5691 \pm 0.1120\text{ eV}$
- **Median ($Q_2$)**: $0.5647\text{ eV}$
- **25th Percentile ($Q_1$)**: $0.5134\text{ eV}$
- **75th Percentile ($Q_3$)**: $0.6065\text{ eV}$
- **Interquartile Range (IQR)**: $0.0931\text{ eV}$
- **Minimum Value**: $0.3317\text{ eV}$
- **Maximum Value**: $1.3162\text{ eV}$

### 2. Fast vs. Slow Classification Breakdown
- **Fast Conductors ($\Delta E_{\text{est}} < 0.40\text{ eV}$)**: **$572$ materials ($7.14\%$)**
- **Slow Conductors / Kinetic Insulators ($\Delta E_{\text{est}} \ge 0.40\text{ eV}$)**: **$7,434$ materials ($92.86\%$)**
- **Class Imbalance Ratio**: **$\approx 13.0 : 1$** (Slow : Fast)
