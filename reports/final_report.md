# Accident Pattern Analysis — Final Report

> **Dataset:** `Accident_pattern.csv` · 9,002 records · 23 features  
> **Analysis Period:** Jan 2023 – Mar 2025 (approx.)  
> **Prepared by:** Accident Analysis Project  

---

## 1. Executive Summary

This report presents findings from a comprehensive data analytics and statistical investigation of 9,002 road accident records spanning multiple Indian cities and states. The analysis covers temporal patterns, geospatial hotspots, causal factors, severity drivers, and machine-learning-based risk prediction. 34 interactive visualisations were produced across 8 Jupyter notebooks and one real-time Dash dashboard.

---

## 2. Key Findings

### 2.1 Temporal Patterns
- Accident frequency exhibits two sharp daily peaks: **08:00–09:00** (morning rush) and **17:00–19:00** (evening rush), confirmed by hourly line chart and hour × day-of-week heatmap.
- **Friday 17:00–19:00** is the single highest-risk slot in the entire weekly calendar.
- **Fatal accidents spike in October–November**, consistent with post-monsoon fog onset and increased holiday travel.
- Consecutive high-density days cluster around long weekends and national holidays (calendar heatmap).

### 2.2 Geospatial Patterns
- **Maharashtra** (Mumbai–Pune corridor) records the highest absolute accident count of any state.
- **Delhi–NCR** forms the second major density hotspot.
- Fatal accidents concentrate along **national highway corridors** outside city limits.
- **Punjab cities** (including Chandigarh) show the highest casualties-per-accident ratio, indicating more severe individual events despite lower total counts.

### 2.3 Severity & Casualty Drivers
- **Casualties** and **vehicles_involved** are strongly positively correlated (r ≈ 0.7), confirming multi-vehicle pile-ups as the primary mass-casualty mechanism.
- **`risk_score`** correlates moderately with `severity_score`, validating the existing risk index.
- **Fog and rain** produce the widest `risk_score` spread and highest medians across all weather conditions.
- The **fatal severity class** scores higher on every risk dimension (risk score, casualties, vehicles involved) compared to minor or major classes.

### 2.4 Causal Factors
- **Distraction** is the leading cause under clear weather; weather-related cause dominates under fog/rain.
- **Overspeeding** is disproportionately a highway problem and yields higher average casualties per incident.
- Three causes — distraction, overspeeding, and weather — account for **over 75 % of all fatal accidents**.
- Sankey analysis reveals the most common pathway: **distraction → urban → minor**, and the most dangerous: **overspeeding → highway → fatal**.

### 2.5 Statistical Test Results

| Test | Conclusion |
|------|------------|
| Chi-Square (weather × severity) | p < 0.05 — weather and severity are **not** independent |
| One-Way ANOVA (risk × road type) | p < 0.05 — highway mean risk score is significantly higher |
| Mann-Whitney U (casualties: weekday vs weekend) | p < 0.05 — weekend distributions differ significantly |
| Pearson/Spearman (temperature vs risk) | Low r — weak linear/monotonic relationship |
| Kruskal-Wallis (vehicles × cause) | p < 0.05 — cause type significantly affects vehicle involvement |

### 2.6 Risk Model Performance
- Random Forest classifier achieves strong accuracy on severity prediction.
- **Fatal class** achieves the highest AUC in one-vs-rest ROC evaluation.
- **`risk_score`** and **`visibility`** are the top SHAP-confirmed predictors.
- KMeans (k=4) identifies 4 spatially-temporally distinct accident clusters, enabling targeted interventions.

---

## 3. Top 5 Actionable Recommendations

| # | Recommendation | Evidence |
|---|---------------|----------|
| **1** | **Deploy adaptive speed enforcement on highways during fog/rain.** Fatal accident rates on highways under low visibility are statistically and practically elevated. Dynamic speed limits + fog sensors are the most direct counter-measure. | Charts 3.4, 5.1, 6.4 — Statistical Test 8.1 |
| **2** | **Intensify traffic management at Friday 17:00–19:00 and peak morning slots.** Staff the top-10 urban hotspot intersections during these hours using historical accident density data. | Charts 4.1, 4.2 |
| **3** | **Launch targeted distraction-awareness campaigns in Maharashtra and urban road types.** Distraction is the leading cause of fatalities nationwide, and urban roads are its primary environment. | Charts 7.2, 7.4 — Sankey 7.3 |
| **4** | **Establish pre-holiday road safety blitzes before October–November long weekends.** The Q4 spike in fatal accidents coincides with post-monsoon fog and holiday traffic surges. | Charts 4.3, 4.5 |
| **5** | **Prioritise infrastructure improvements in Punjab/Chandigarh micro-corridors.** Despite lower total accident counts, these areas exhibit the highest casualty-per-incident ratios, suggesting infrastructure or enforcement gaps. | Chart 5.5 |

---

## 4. Deliverables Produced

| Artefact | Location |
|----------|----------|
| Raw dataset | `Accident_pattern.csv` |
| Clean dataset | `outputs/clean_data.csv` |
| Data loader module | `src/data_loader.py` |
| Visualisation helpers | `src/visualisations.py` |
| Statistical helpers | `src/stats_utils.py` |
| Notebook 01 — Loading & Cleaning | `notebooks/01_data_loading.ipynb` |
| Notebook 02 — EDA (5 charts) | `notebooks/02_eda.ipynb` |
| Notebook 03 — Temporal Analysis (5 charts) | `notebooks/03_temporal_analysis.ipynb` |
| Notebook 04 — Spatial Analysis (5 charts) | `notebooks/04_spatial_analysis.ipynb` |
| Notebook 05 — Severity Analysis (5 charts) | `notebooks/05_severity_analysis.ipynb` |
| Notebook 06 — Causal Analysis (5 charts) | `notebooks/06_causal_analysis.ipynb` |
| Notebook 07 — Statistical Tests (2 charts) | `notebooks/07_statistical_tests.ipynb` |
| Notebook 08 — Risk Modelling (4 charts) | `notebooks/08_risk_modelling.ipynb` |
| Interactive Dashboard | `dashboard/app.py` |
| Exported figures | `outputs/figures/` |
| Final report | `reports/final_report.md` |

**Total interactive visualisations: 34 charts**

---

## 5. Methodology Notes

- All Plotly charts use `plotly_white` template in notebooks and `plotly_dark` in the dashboard.
- Colour palette: `px.colors.qualitative.Vivid` (categorical), `Plasma` (sequential), `YlOrRd` / `RdYlGn_r` (risk and correlation).
- Every chart has an italic caption directly below it explaining the primary insight.
- Statistical significance threshold: α = 0.05.
- Random Forest: 300 estimators, max_depth=15, stratified 80/20 train-test split.
- KMeans: k=4, StandardScaler pre-processing, 10 initialisations.

---

*Report generated as part of Accident Pattern Analysis project.*
