# Estimated Migration Barrier Distribution and Fast/Slow Classification

This standalone report presents the dedicated analysis of the **high-throughput estimated migration barrier ($\Delta E_{\text{est}}$)**, the **fast vs. slow kinetic classification protocol**, and the **barrier distribution across the entire solid-state electrolyte dataset ($N = 8,006$)**.

---

## 1. Estimated Migration Barrier Distribution on the Dataset as a Whole

### 1.1 Physical Role & Definition
The estimated migration barrier ($\Delta E_{\text{est}}$) is the surrogate activation energy required for macroscopic lithium-ion ($\text{Li}^+$) transport across crystalline solid electrolyte host frameworks. It quantifies the energetic obstacle mobile $\text{Li}^+$ ions must overcome during lattice site hops across $N = 8,006$ stoichiometric, ordered lithium-containing crystalline compounds.

### 1.2 Quantitative Distribution Summary ($N = 8,006$)
The global distribution of estimated migration activation energies across all $8,006$ materials exhibits the following statistical properties:

| Statistical Parameter | Value (eV) | Description / Physical Interpretation |
| :--- | :--- | :--- |
| **Total Evaluated Materials ($N$)** | $8,006$ | $100.0\%$ of the curated lithium solid repository |
| **Arithmetic Mean ($\mu$)** | $0.5691\text{ eV}$ | Global average activation energy |
| **Standard Deviation ($\sigma$)** | $0.1120\text{ eV}$ | Framework-to-framework variance |
| **Median ($Q_2$)** | $0.5647\text{ eV}$ | Central tendency ($50\text{th}$ percentile) |
| **25th Percentile ($Q_1$)** | $0.5134\text{ eV}$ | Lower quartile threshold |
| **75th Percentile ($Q_3$)** | $0.6065\text{ eV}$ | Upper quartile threshold |
| **Interquartile Range (IQR)** | $0.0931\text{ eV}$ | Core $50\%$ distribution width [$Q_1, Q_3$] |
| **Minimum Barrier ($\min$)** | $0.3317\text{ eV}$ | Lowest barrier (highest theoretical mobility) |
| **Maximum Barrier ($\max$)** | $1.3162\text{ eV}$ | Highest barrier (tightly bound/blocked framework) |
| **Number with $\Delta E_{\text{est}} < 0.40\text{ eV}$** | $572$ | **$7.14\%$** of full dataset |
| **Number with $\Delta E_{\text{est}} \ge 0.40\text{ eV}$** | $7,434$ | **$92.86\%$** of full dataset |

---

## 2. Dataset Classification: Fast vs. Slow Conductors

### 2.1 Mathematical Criterion
The entire $8,006$-compound dataset is partitioned into binary kinetic conductor classes based on the critical activation energy ceiling of $0.40\text{ eV}$:

$$\text{Kinetic Class} = \begin{cases} 
\mathbf{Fast\ Conductor} \quad (\text{Label } = 1), & \text{if } \Delta E_{\text{est}} < 0.40\text{ eV} \\ 
\mathbf{Slow\ Conductor} \quad (\text{Label } = 0), & \text{if } \Delta E_{\text{est}} \ge 0.40\text{ eV} 
\end{cases}$$

### 2.2 Physical and Electrochemical Basis
1. **Room-Temperature Conductivity Target**: All-solid-state lithium batteries require room-temperature ($300\text{ K}$) ionic conductivity of $\sigma \ge 10^{-4}\text{ to } 10^{-3}\text{ S cm}^{-1}$ for viable device rate capability.
2. **Arrhenius Temperature Dependence**:
   $$\sigma T = \sigma_0 \exp\left(-\frac{\Delta E_{\text{est}}}{k_B T}\right)$$
   where $k_B T \approx 0.0257\text{ eV}$ at $300\text{ K}$. An activation energy threshold of $\Delta E_{\text{est}} \le 0.40\text{ eV}$ represents the kinetic barrier ceiling required to sustain superionic conductivity at ambient temperatures. Compounds with $\Delta E_{\text{est}} \ge 0.40\text{ eV}$ exhibit exponentially suppressed $\text{Li}^+$ hopping rates and act as kinetic insulators.

### 2.3 Class Breakdown & Retention Metrics

| Kinetic Class | Criterion | Count ($N$) | Percentage (%) | Role in Solid Electrolyte Design |
| :--- | :--- | :--- | :--- | :--- |
| **Fast Conductor** (`fast_label = 1`) | $\Delta E_{\text{est}} < 0.40\text{ eV}$ | **$572$** | **$7.14\%$** | Primary candidate pool for high-rate solid electrolytes |
| **Slow Conductor** (`fast_label = 0`) | $\Delta E_{\text{est}} \ge 0.40\text{ eV}$ | **$7,434$** | **$92.86\%$** | Thermally sluggish or kinetically blocked phases |
| **Total Screened Repository** | — | **$8,006$** | **$100.00\%$** | Complete dataset |

> [!NOTE]
> **Severe Class Imbalance**: The ratio of slow-to-fast conductors across the crystal structure repository is approximately **$13.0 : 1$** ($92.86\%$ vs. $7.14\%$). This indicates that crystal lattices with open, low-energy interconnected migration pathways are intrinsically scarce in chemical space.

---

## 3. Global Barrier Distribution (`BVSE_barrier_distribution`)

The figure below presents the distribution profile of estimated migration barriers across the complete solid-state electrolyte dataset ($N = 8,006$).

![Full Dataset Barrier Distribution](file:///c:/Users/sahasra/OneDrive/Desktop/BVSE/barrier/figures/BVSE_barrier_distribution.png)

### 3.1 Distribution Characteristics
- **Distribution Shape**: The barrier distribution exhibits a non-symmetric profile characterized by a prominent central peak at the median value ($0.565\text{ eV}$ / mean $0.569\text{ eV}$) and a long, extended tail toward higher activation energies up to $1.32\text{ eV}$.
- **Fast Candidate Subpopulation (Shaded Region)**: The shaded teal area highlights the leftmost tail bounded by the red dashed line at $\Delta E_{\text{est}} < 0.40\text{ eV}$. Exactly $572$ compounds ($7.14\%$) reside in this superionic regime.
- **Bulk Inactive Subpopulation**: The remaining $7,434$ compounds ($92.86\%$) lie to the right of the $0.40\text{ eV}$ threshold, confirming that the vast majority of lithium-containing crystalline solids are kinetic insulators under ambient operational conditions.

---

## 4. Associated Data and Figure Files in `barrier/`
- **Publication Graphic (300 DPI PNG)**: [`BVSE_barrier_distribution.png`](file:///c:/Users/sahasra/OneDrive/Desktop/BVSE/barrier/figures/BVSE_barrier_distribution.png)
- **Archival Graphic (600 DPI PNG)**: [`BVSE_barrier_distribution_600dpi.png`](file:///c:/Users/sahasra/OneDrive/Desktop/BVSE/barrier/figures/BVSE_barrier_distribution_600dpi.png)
- **Vector Graphic (PDF)**: [`BVSE_barrier_distribution.pdf`](file:///c:/Users/sahasra/OneDrive/Desktop/BVSE/barrier/figures/BVSE_barrier_distribution.pdf)
- **Barrier Distribution Statistics CSV**: [`BVSE_barrier_statistics.csv`](file:///c:/Users/sahasra/OneDrive/Desktop/BVSE/barrier/data/BVSE_barrier_statistics.csv)
- **Fast/Slow Retention Funnel CSV**: [`BVSE_screening_summary.csv`](file:///c:/Users/sahasra/OneDrive/Desktop/BVSE/barrier/data/BVSE_screening_summary.csv)
