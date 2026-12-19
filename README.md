# 🚦 Accident Pattern Analysis

> A data analytics and statistics project exploring 9,002 road accident records to uncover spatial, temporal, environmental, and behavioural patterns — with interactive, colourful, captioned visualisations at every stage.

---

## Project Structure

```
Accident Analysis/
├── Accident_pattern.csv        # Raw dataset (9,002 rows × 23 features)
├── requirements.txt            # Python dependencies
├── plan.md                     # Full project plan with 11 tasks & 34 charts
├── README.md                   # This file
│
├── src/
│   ├── data_loader.py          # Load, validate, clean & feature-engineer the dataset
│   ├── visualisations.py       # Reusable Plotly chart functions
│   └── stats_utils.py          # Statistical test helpers (chi-square, ANOVA, etc.)
│
├── notebooks/
│   ├── 01_data_loading.ipynb   # Task 1 & 2 — loading, cleaning, feature engineering
│   ├── 02_eda.ipynb            # Task 3 — Exploratory Data Analysis (5 charts)
│   ├── 03_temporal_analysis.ipynb  # Task 4 — Temporal patterns (5 charts)
│   ├── 04_spatial_analysis.ipynb   # Task 5 — Geospatial hotspot maps (5 charts)
│   ├── 05_severity_analysis.ipynb  # Task 6 — Severity & casualty analysis (5 charts)
│   ├── 06_causal_analysis.ipynb    # Task 7 — Causal factor analysis (5 charts)
│   ├── 07_statistical_tests.ipynb  # Task 8 — Hypothesis testing
│   └── 08_risk_modelling.ipynb     # Task 9 — Risk model & clustering (4 charts)
│
├── dashboard/
│   └── app.py                  # Task 10 — Interactive Dash dashboard
│
├── outputs/
│   └── figures/                # Exported chart HTML & PNG files
│
└── reports/
    ├── accident_profile_report.html  # Auto-generated EDA profile
    └── final_report.md               # Summary findings & recommendations
```

---

## Quick Start

### 1 · Clone & Install

```bash
# (optional) create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

### 2 · Run the Data Loader

```bash
python src/data_loader.py
```

This will:
- Load `Accident_pattern.csv` with correct dtypes
- Run validation checks
- Output `outputs/clean_data.csv` with engineered features

### 3 · Launch Jupyter Notebooks

```bash
jupyter lab
```

Open notebooks in order: `01_data_loading.ipynb` → `02_eda.ipynb` → … → `08_risk_modelling.ipynb`

### 4 · Run the Interactive Dashboard

```bash
python dashboard/app.py
```

Open your browser at **http://127.0.0.1:8050**

---

## Dataset Features

| Column | Type | Description |
|--------|------|-------------|
| `accident_id` | int | Unique accident identifier |
| `city`, `state` | category | Location |
| `latitude`, `longitude` | float | GPS coordinates |
| `date`, `time`, `hour` | date/int | Temporal fields |
| `day_of_week`, `is_weekend` | category/int | Day info |
| `road_type`, `lanes` | category/int | Road characteristics |
| `traffic_signal` | int | Signal present (1/0) |
| `weather`, `visibility` | category | Environmental conditions |
| `temperature` | float | °C at time of accident |
| `traffic_density` | category | low / medium / high |
| `cause` | category | Primary cause of accident |
| `accident_severity` | category | minor / major / fatal |
| `vehicles_involved`, `casualties` | int | Impact metrics |
| `is_peak_hour`, `risk_score` | int/float | Derived risk indicators |

**Engineered features (added by `data_loader.py`):**

| Column | Description |
|--------|-------------|
| `time_of_day` | Night / Morning / Afternoon / Evening bucket |
| `severity_score` | Ordinal: minor=1, major=2, fatal=3 |
| `casualty_rate` | casualties ÷ vehicles_involved |
| `month`, `year`, `quarter`, `month_name` | Derived from `date` |

---

## Visualisation Design Standards

| Principle | Specification |
|-----------|--------------|
| Colour palette | `px.colors.qualitative.Vivid` (categorical), `Plasma` (sequential) |
| Interactivity | All charts: hover tooltips, zoom, pan, legend toggle |
| Captions | Italic caption below every chart explaining the key insight |
| Theme | `plotly_white` (notebooks), `plotly_dark` (dashboard) |
| Export | Each chart saved as `.html` (interactive) + `.png` (static) |

---

## Key Analysis Tasks

| # | Task | Charts |
|---|------|--------|
| 1 & 2 | Data Loading & Cleaning | 4 |
| 3 | Exploratory Data Analysis | 5 |
| 4 | Temporal Pattern Analysis | 5 |
| 5 | Spatial / Geospatial Analysis | 5 |
| 6 | Severity & Casualty Analysis | 5 |
| 7 | Causal Factor Analysis | 5 |
| 8 | Statistical Testing | 2 |
| 9 | Risk Modelling & Clustering | 4 |
| 10 | Interactive Dashboard | — |
| 11 | Reporting & Documentation | — |
| **Total** | | **34 charts** |

---

*See [`plan.md`](plan.md) for the full project plan including chart captions, library choices, and 6-week timeline.*
