# WGU D502 Capstone: U.S. Vehicle Recalls vs. Monthly Vehicle Sales (2015–2024)

**Interactive Dashboard:** [View on Tableau Public](https://public.tableau.com/app/profile/luiscruz.veteran/viz/WGUD502Capstone-VehicleRecallsandSales/VehicleRecallsSalesDashboard)

## Project Overview
Exploratory time-series and lag-correlation analysis evaluating whether monthly U.S. vehicle recall activity (campaign volume and affected unit scale) precedes measurable changes in U.S. monthly vehicle sales across a 120-month panel (January 2015 – December 2024).

## Key Findings
* **Weak Overall Relationship:** Across lags 0–3 months ($n = 117$–$120$ months), Pearson ($r$) and Spearman ($\rho$) correlations remain weak ($|r| \le 0.250$), indicating that recall volume alone does not drive broad monthly vehicle sales fluctuations.
* **Recall Campaign Count (`recall_count`):** Exhibits a modest positive contemporaneous correlation at **lag 0** ($r = 0.250$, $\rho = 0.192$), drops near zero at lags 1–2, and shifts slightly negative at **lag 3** ($r = -0.127$, $\rho = -0.165$).
* **Affected Unit Scale (`total_affected_units` & `log_affected_units`):** Peaks weakly at **lag 2** ($r = 0.195$, $\rho = 0.173$ raw; $r = 0.148$, $\rho = 0.173$ log-transformed).
* **Methodological Caveat:** `TOTALNSA` is not seasonally adjusted; recurring spring/summer sales peaks and 2020 macroeconomic supply disruptions outweigh recall effects, so findings are exploratory and non-causal.

## Repository Structure
* `src/build_dataset.py` — Cleans and merges NHTSA recall archives with FRED `TOTALNSA` monthly sales into `data/processed/monthly_recalls_sales.csv`.
* `src/analyze_recalls_sales.py` — Generates 1–3 month lagged features and computes Pearson $r$ and Spearman $\rho$ correlations (`data/processed/monthly_recalls_sales_lags.csv`, `data/processed/lag_correlations.csv`).
* `data/processed/` — Frozen analysis outputs used to power the Tableau Public dashboard.
* `data/raw/` — Local raw source files (excluded from Git via `.gitignore`):
  * NHTSA Recall Flat Files (`FLAT_RCL_POST_2010.zip`, `RCL_FROM_2015_2019.zip`, `RCL_FROM_2020_2024.zip`)
  * FRED U.S. Total Vehicle Sales (`TOTALNSA.csv`)

## Reproducing the Analysis
```bash
python src/build_dataset.py
python src/analyze_recalls_sales.py