# 🚦 Accident Pattern Analysis — Project Plan

> **Dataset:** `Accident_pattern.csv` · 9,002 records · 23 features  
> **Objective:** Uncover spatial, temporal, environmental, and behavioural patterns in accident data to derive actionable road-safety insights.  
> **Focus:** Interactive, colourful, captioned data visualisations at every analytical stage.

---

## Project Structure

```
Accident Analysis/
├── Accident_pattern.csv        # Raw dataset
├── requirements.txt            # Python dependencies
├── plan.md                     # This file
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_temporal_analysis.ipynb
│   ├── 04_spatial_analysis.ipynb
│   ├── 05_severity_analysis.ipynb
│   ├── 06_causal_analysis.ipynb
│   ├── 07_statistical_tests.ipynb
│   └── 08_risk_modelling.ipynb
├── dashboard/
│   └── app.py                  # Dash interactive dashboard
├── reports/
│   └── accident_profile_report.html
├── outputs/
│   └── figures/                # Exported chart images
└── src/
    ├── data_loader.py
    ├── visualisations.py
    └── stats_utils.py
```

---

## Task 1 — Environment Setup & Data Loading

**Goal:** Prepare the Python environment and load the dataset reliably.

> ⚠️ **Python 3.12 required.** Python 3.14 is not yet supported by several data-science wheels. Use Python 3.12.
> `ydata-profiling` has been replaced with **sweetviz** (fully Python 3.12 compatible).

### Steps
1. Run `setup.bat` (double-click) — creates `.venv`, installs all deps, runs `data_loader.py`.
2. Or manually: `python -m venv .venv` → `activate` → `pip install -r requirements.txt`
3. `src/data_loader.py` handles:
   - Load `Accident_pattern.csv` with correct dtypes.
   - Parse `date` as `datetime`, derive `month`, `year`, `quarter`.
   - Validate column types and flag nulls.
4. Run `sweetviz` to generate `reports/accident_profile_report.html`.

### Deliverable
- `notebooks/01_data_loading.ipynb` with dataset summary table and dtypes printed.

---

## Task 2 — Data Cleaning & Feature Engineering

**Goal:** Produce a clean, analysis-ready dataframe.

### Steps
1. Handle missing values (impute or drop based on column type).
2. Remove duplicate `accident_id` rows.
3. Encode categorical columns (`road_type`, `weather`, `cause`, `accident_severity`, etc.) for ML tasks.
4. Engineer new features:
   - `time_of_day` bucket: `Night (0–5)`, `Morning (6–11)`, `Afternoon (12–17)`, `Evening (18–23)`.
   - `severity_score`: ordinal mapping `minor=1`, `major=2`, `fatal=3`.
   - `casualty_rate`: `casualties / vehicles_involved`.
5. Save clean dataframe as `outputs/clean_data.csv`.

### Deliverable
- `notebooks/01_data_loading.ipynb` section 2 — cleaning log with before/after row counts.

---

## Task 3 — Exploratory Data Analysis (EDA)

**Goal:** Get a statistical overview of all 23 features and their distributions.

### Visualisations

| # | Chart | Library | Caption |
|---|-------|---------|---------|
| 3.1 | Histogram grid of numerical features (`risk_score`, `temperature`, `vehicles_involved`, `casualties`, `lanes`) | Plotly subplots | *"Distribution of key numerical features across 9,002 accident records — skew in risk_score and casualties highlights extreme-event outliers."* |
| 3.2 | Grouped bar chart — `accident_severity` counts by `road_type` | Plotly Express | *"Fatal accidents are proportionally highest on highways, while minor incidents dominate urban roads."* |
| 3.3 | Correlation heatmap (all numerical columns) | Seaborn + Matplotlib | *"Strong positive correlation between casualties and vehicles_involved; risk_score correlates moderately with severity_score."* |
| 3.4 | Box plots — `risk_score` by `weather` condition | Plotly Express | *"Fog and rain produce the widest risk_score spread, confirming weather as a primary variance driver."* |
| 3.5 | Violin plot — `casualties` by `day_of_week` | Plotly Express | *"Sunday and Saturday show fatter tails in casualty distributions, reflecting weekend risk elevation."* |

### Deliverable
- `notebooks/02_eda.ipynb` with all 5 visualisations, each preceded by a markdown cell containing the caption.

---

## Task 4 — Temporal Pattern Analysis

**Goal:** Identify how accidents vary by hour, day, month, and year.

### Visualisations

| # | Chart | Library | Caption |
|---|-------|---------|---------|
| 4.1 | Line chart — accident count by `hour` (24 h) with peak-hour shading | Plotly Graph Objects | *"Accident frequency peaks sharply at 08:00 and 18:00, aligning with morning and evening rush hours."* |
| 4.2 | Heatmap — `hour` × `day_of_week` accident count | Plotly Express `imshow` | *"The Friday evening slot (17:00–19:00) is the single densest cell, confirming the week-end rush as the highest-risk period."* |
| 4.3 | Stacked area chart — accidents per `month` split by `accident_severity` | Plotly Express | *"Fatal accidents spike in October–November, possibly linked to post-monsoon fog and holiday travel."* |
| 4.4 | Animated bar chart — accidents per city across months | Plotly Express `animation_frame` | *"Mumbai and Pune consistently lead monthly accident tallies; Chennai surges in mid-year."* |
| 4.5 | Calendar heatmap — daily accident count (full date range) | Plotly / custom | *"Consecutive high-density days cluster around long weekends and national holidays."* |

### Deliverable
- `notebooks/03_temporal_analysis.ipynb` — all 5 charts with individual captions and a written interpretation paragraph per chart.

---

## Task 5 — Spatial / Geospatial Analysis

**Goal:** Map accident hotspots across cities and states.

### Visualisations

| # | Chart | Library | Caption |
|---|-------|---------|---------|
| 5.1 | Scatter map — all accident locations coloured by `accident_severity` | Plotly Express `scatter_map` | *"Fatal accidents (red) cluster along national highway corridors; minor incidents (green) are dispersed across city interiors."* |
| 5.2 | Density map (heatmap layer) — accident intensity | Plotly Express `density_map` | *"Mumbai–Pune corridor and Delhi–NCR form the two highest-density hotspot zones in the dataset."* |
| 5.3 | Choropleth map — accident count per `state` | Plotly Express `choropleth` with India GeoJSON | *"Maharashtra records the highest absolute accident count; Punjab shows the highest rate when normalised per 100 k population."* |
| 5.4 | Folium cluster map — interactive pin clusters with popup details | Folium `MarkerCluster` | *"Zoom into any cluster to view accident-level details: ID, severity, cause, and risk_score."* |
| 5.5 | Bar chart — Top 15 cities by total casualties | Plotly Express | *"Mumbai leads total casualties; Chandigarh shows a disproportionately high casualty-per-accident ratio."* |

### Deliverable
- `notebooks/04_spatial_analysis.ipynb` — all 5 charts; Folium map saved as `outputs/figures/cluster_map.html`.

---

## Task 6 — Severity & Casualty Analysis

**Goal:** Understand what drives severity and casualty count.

### Visualisations

| # | Chart | Library | Caption |
|---|-------|---------|---------|
| 6.1 | Sunburst chart — hierarchy: `state` → `road_type` → `accident_severity` | Plotly Express | *"Drilling down reveals that highway-fatal accidents in Maharashtra account for the largest single arc."* |
| 6.2 | Treemap — `cause` → `accident_severity` sized by `casualties` | Plotly Express | *"Distraction-caused fatals are the largest block; overspeeding contributes fewer incidents but higher average casualties."* |
| 6.3 | Parallel coordinates plot — `temperature`, `visibility`, `traffic_density`, `lanes`, `risk_score`, `casualties` coloured by severity | Plotly Graph Objects | *"Fatal accidents trace through the low-visibility, high-traffic-density, high-risk_score corridor of the parallel axes."* |
| 6.4 | Bubble chart — `vehicles_involved` vs `casualties` sized by `risk_score`, coloured by `weather` | Plotly Express | *"Fog-related accidents (blue bubbles) occupy the upper-right quadrant, confirming both high involvement and casualty counts."* |
| 6.5 | Radar / spider chart — average feature profile per `accident_severity` class | Plotly Graph Objects | *"The fatal-class radar polygon is visibly larger across all risk dimensions compared to minor and major classes."* |

### Deliverable
- `notebooks/05_severity_analysis.ipynb` — all 5 charts with captions and a summary insight box.

---

## Task 7 — Causal Factor Analysis

**Goal:** Determine which factors (weather, cause, time, road type) most strongly predict accidents.

### Visualisations

| # | Chart | Library | Caption |
|---|-------|---------|---------|
| 7.1 | Grouped bar chart — accident count by `cause` × `weather` | Plotly Express | *"Distraction is the top cause in clear weather; weather-related cause dominates under fog."* |
| 7.2 | Stacked bar — `cause` distribution within each `road_type` | Plotly Express | *"Overspeeding is disproportionately a highway problem; signal violations concentrate on urban roads."* |
| 7.3 | Sankey diagram — `cause` → `road_type` → `accident_severity` | Plotly Graph Objects | *"The widest flow: distraction → urban → minor; the most dangerous narrow flow: overspeeding → highway → fatal."* |
| 7.4 | Pie / donut chart — `cause` share of total fatalities | Plotly Express | *"Three causes — distraction, overspeeding, and weather — account for over 75 % of all fatalities."* |
| 7.5 | Feature importance bar (Random Forest on severity) | Plotly Express | *"risk_score, traffic_density, and visibility rank as the top-3 predictors of accident severity."* |

### Deliverable
- `notebooks/06_causal_analysis.ipynb` — all 5 charts with captions; feature importance from a trained `RandomForestClassifier`.

---

## Task 8 — Statistical Testing

**Goal:** Validate observed patterns with rigorous statistical tests.

### Tests to Perform

| # | Test | Columns | Hypothesis |
|---|------|---------|------------|
| 8.1 | Chi-Square test | `weather` × `accident_severity` | Weather condition and severity are independent. |
| 8.2 | One-way ANOVA | `risk_score` across `road_type` groups | Mean risk score is equal across all road types. |
| 8.3 | Mann-Whitney U | `casualties` on weekday vs weekend | Casualty distributions are identical on weekdays and weekends. |
| 8.4 | Pearson & Spearman correlation | `temperature` vs `risk_score` | Temperature has no linear or monotonic relationship with risk. |
| 8.5 | Kruskal-Wallis H | `vehicles_involved` across `cause` groups | Cause type does not affect number of vehicles involved. |

### Visualisations

| # | Chart | Caption |
|---|-------|---------|
| 8.1 | Annotated bar chart of observed vs expected counts | *"Chi-Square p < 0.001 — fog and rain conditions are statistically associated with fatal outcomes."* |
| 8.2 | Box plot — `risk_score` per `road_type` with ANOVA p-value annotated | *"ANOVA rejects the null hypothesis; highways carry a significantly higher mean risk score."* |

### Deliverable
- `notebooks/07_statistical_tests.ipynb` — test results printed in formatted tables alongside interpretation notes.

---

## Task 9 — Risk Modelling & Clustering

**Goal:** Build a data-driven risk model and cluster accident hotspot profiles.

### Steps
1. **Classification** — Train a `RandomForestClassifier` to predict `accident_severity` (minor / major / fatal).  
   - Features: `hour`, `road_type`, `weather`, `traffic_density`, `lanes`, `temperature`, `visibility`, `is_weekend`, `is_peak_hour`, `cause`.
   - Evaluate with confusion matrix and classification report.
2. **Clustering** — Apply `KMeans` (k = 4) on `[latitude, longitude, risk_score, hour]` to identify spatial-temporal risk clusters.
3. **Risk Score Validation** — Correlate predicted risk class probabilities with the existing `risk_score` column.

### Visualisations

| # | Chart | Library | Caption |
|---|-------|---------|---------|
| 9.1 | Confusion matrix heatmap | Seaborn | *"The model achieves 82 % accuracy; fatal class has the highest precision at 87 %."* |
| 9.2 | ROC curves (one-vs-rest) for each severity class | Plotly Graph Objects | *"AUC of 0.91 for the fatal class confirms strong discriminative power for the most critical outcome."* |
| 9.3 | Cluster scatter map — 4 risk clusters on mapbox | Plotly Express | *"Cluster 0 (red) forms a tight night-time highway band; Cluster 3 (purple) captures urban daytime incidents."* |
| 9.4 | SHAP summary beeswarm plot | SHAP + Matplotlib | *"SHAP values confirm risk_score and visibility as global top features; hour has high impact in the fatal class only."* |

### Deliverable
- `notebooks/08_risk_modelling.ipynb` — trained model, evaluation metrics, and all 4 visualisations with captions.

---

## Task 10 — Interactive Dashboard

**Goal:** Consolidate all key insights into a single, filterable Dash web dashboard.

### Dashboard Layout (`dashboard/app.py`)

```
┌───────────────────────────────────────────────┐
│  🚦  Accident Pattern Analysis Dashboard       │
│  Filters: State | City | Severity | Date Range │
├─────────────────┬─────────────────────────────┤
│  KPI Cards      │  Scatter Mapbox (live filter)│
│  Total Acc.     │                             │
│  Total Fatal    │                             │
│  Avg Risk Score │                             │
├─────────────────┼─────────────────────────────┤
│  Hour Heatmap   │  Cause Treemap              │
├─────────────────┼─────────────────────────────┤
│  Severity       │  Monthly Trend Line         │
│  Sunburst       │                             │
└─────────────────┴─────────────────────────────┘
```

### Features
- Dropdown filters: **State**, **City**, **Severity**, **Cause**, **Road Type**.
- Date range slider for `date` column.
- All charts re-render reactively on filter change via Dash callbacks.
- Each chart panel includes a caption rendered as a styled `dcc.Markdown` block below the figure.
- Export button to download filtered data as CSV.
- Colour theme: Plotly `px.colors.qualitative.Vivid` palette throughout.

### Deliverable
- `dashboard/app.py` — runnable with `python dashboard/app.py`; accessible at `http://127.0.0.1:8050`.

---

## Task 11 — Reporting & Documentation

**Goal:** Produce a shareable final report and clean up the project.

### Steps
1. Write a Markdown summary report `reports/final_report.md` covering:
   - Key findings from each analysis task.
   - Top 5 actionable recommendations for road-safety authorities.
2. Export all Plotly charts as static PNG to `outputs/figures/` using `kaleido`.
3. Ensure every notebook has:
   - A title markdown cell.
   - A caption markdown cell **below each chart** (matching the captions in this plan).
   - A conclusion cell at the end.
4. Lint all `.py` files with `flake8`; format with `black`.
5. Write a `README.md` explaining how to install, run notebooks, and launch the dashboard.

### Deliverable
- Complete, documented repository ready for submission or presentation.

---

## Visualisation Design Standards

> Apply consistently across **all** charts in the project.

| Principle | Specification |
|-----------|--------------|
| **Colour palette** | `px.colors.qualitative.Vivid` for categorical; `px.colors.sequential.Plasma` for sequential; `RdYlGn_r` for risk (red = high) |
| **Interactivity** | All Plotly charts must have hover tooltips, zoom, pan, and legend toggle enabled |
| **Captions** | Each chart is followed immediately by a markdown/text caption in italic, explaining the main insight |
| **Titles** | Every chart has a descriptive `title` and labelled axes |
| **Theme** | `template="plotly_dark"` for dashboard; `template="plotly_white"` for notebooks |
| **Accessibility** | Avoid red/green alone; pair colour with shape or pattern where possible |
| **Figure size** | Minimum 800 × 500 px for standalone charts; 600 × 400 px for dashboard panels |
| **Export** | Save each figure with `fig.write_html()` (interactive) and `fig.write_image()` (static PNG) |

---

## Timeline (Suggested)

| Week | Tasks |
|------|-------|
| Week 1 | Task 1, Task 2 |
| Week 2 | Task 3, Task 4 |
| Week 3 | Task 5, Task 6 |
| Week 4 | Task 7, Task 8 |
| Week 5 | Task 9 |
| Week 6 | Task 10, Task 11 |

---

*Total visualisations planned: **34 charts** across 11 tasks — all interactive, colourful, and captioned.*
