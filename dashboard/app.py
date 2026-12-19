"""
dashboard/app.py — Accident Pattern Analysis
=============================================
6-Tab Interactive Dashboard:
  Tab 1: Overview
  Tab 2: Trends in the Data
  Tab 3: Correlation Analysis
  Tab 4: Hypothesis Testing
  Tab 5: Key Findings
  Tab 6: Statistical Summary

Run:   python dashboard/app.py
Open:  http://127.0.0.1:8050
"""

import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

import dash
from dash import dcc, html, Input, Output, State, callback, dash_table
import dash_bootstrap_components as dbc

from src.data_loader import load_clean

# ============================================================================
# DATA PREPARATION
# ============================================================================

_raw = load_clean(save=False)

_CAT_COLS = ["state", "city", "accident_severity", "cause", "road_type",
             "weather", "visibility", "traffic_density", "day_of_week", "time_of_day"]
df = _raw.copy()
for _c in _CAT_COLS:
    if _c in df.columns:
        df[_c] = df[_c].astype(str)

df["risk_score"]        = df["risk_score"].fillna(0.01).clip(lower=0.01)
df["casualties"]        = df["casualties"].fillna(0).astype("int64")
df["vehicles_involved"] = df["vehicles_involved"].fillna(1).astype("int64")
df["hour"]              = df["hour"].fillna(0).astype(int)
df["month"]             = df["month"].fillna(1).astype(int)
df["year"]              = df["year"].fillna(2023).astype(int)
df["lanes"]             = df["lanes"].fillna(0).astype(int)
df["temperature"]       = pd.to_numeric(df["temperature"], errors="coerce").fillna(df["temperature"].median() if "temperature" in df.columns else 25)
df["traffic_signal"]    = pd.to_numeric(df["traffic_signal"], errors="coerce").fillna(0).astype(int)
df["is_peak_hour"]      = pd.to_numeric(df["is_peak_hour"], errors="coerce").fillna(0).astype(int)
df["is_weekend"]        = pd.to_numeric(df["is_weekend"], errors="coerce").fillna(0).astype(int)

# Pre-compute filter option lists
ALL_STATES    = sorted(df["state"].dropna().unique().tolist())
ALL_CITIES    = sorted(df["city"].dropna().unique().tolist())
ALL_SEVERITY  = sorted(df["accident_severity"].dropna().unique().tolist())
ALL_CAUSES    = sorted(df["cause"].dropna().unique().tolist())
ALL_ROAD      = sorted(df["road_type"].dropna().unique().tolist())
ALL_WEATHER   = sorted(df["weather"].dropna().unique().tolist())

DATE_MIN = df["date"].min()
DATE_MAX = df["date"].max()

MONTH_NAMES = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
               7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
DAY_ORDER   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

# ============================================================================
# PRE-COMPUTE HYPOTHESIS TESTS (whole dataset, run once at startup)
# ============================================================================

def _chi2(col1, col2):
    ct = pd.crosstab(df[col1], df[col2])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))) if n > 0 else 0.0
    return {"chi2": round(chi2, 3), "p": round(p, 6), "dof": dof,
            "n": int(n), "cramers_v": round(cramers_v, 4)}

def _mannwhitney(col, group_col, g0, g1):
    a = df[df[group_col] == g0][col].dropna()
    b = df[df[group_col] == g1][col].dropna()
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = float(1 - 2 * u / (len(a) * len(b))) if len(a) * len(b) > 0 else 0.0
    return {"U": round(u, 1), "p": round(p, 6),
            "n0": len(a), "n1": len(b), "r": round(r, 4)}

def _kruskal(col, group_col):
    groups = [g[col].dropna().values for _, g in df.groupby(group_col, observed=True)]
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2:
        return {"H": 0.0, "p": 1.0, "k": 0}
    H, p = stats.kruskal(*groups)
    return {"H": round(H, 3), "p": round(p, 6), "k": len(groups)}

try:
    HT1 = _chi2("weather", "accident_severity")
    HT2 = _chi2("road_type", "accident_severity")
    HT3 = _mannwhitney("risk_score", "is_peak_hour", 0, 1)
    HT4 = _kruskal("casualties", "accident_severity")
except Exception as _e:
    HT1 = HT2 = {"chi2": 0, "p": 1, "dof": 0, "n": 0, "cramers_v": 0}
    HT3 = {"U": 0, "p": 1, "n0": 0, "n1": 0, "r": 0}
    HT4 = {"H": 0, "p": 1, "k": 0}

# ============================================================================
# PRE-COMPUTE CORRELATION MATRIX (numerical columns)
# ============================================================================

NUM_COLS = ["risk_score", "casualties", "vehicles_involved",
            "temperature", "lanes", "hour", "traffic_signal", "is_peak_hour"]
_valid_num = [c for c in NUM_COLS if c in df.columns]
CORR_PEARSON  = df[_valid_num].corr(method="pearson").round(3)
CORR_SPEARMAN = df[_valid_num].corr(method="spearman").round(3)

# ============================================================================
# DESIGN TOKENS
# ============================================================================

SEV_COLORS = {"minor": "#2ecc71", "major": "#f39c12", "fatal": "#e74c3c"}
SEV_ORDER  = ["minor", "major", "fatal"]
VIVID      = px.colors.qualitative.Vivid
TMPL       = "plotly_white"

PALETTE = {
    "navy":   "#1e3a5f",
    "teal":   "#0d9488",
    "purple": "#7c3aed",
    "orange": "#ea580c",
    "slate":  "#334155",
}

CHART_CARD = {
    "backgroundColor": "#ffffff",
    "border": "1px solid #e2e8f0",
    "borderRadius": "14px",
    "boxShadow": "0 2px 12px rgba(0,0,0,0.06)",
    "padding": "22px 26px 18px 26px",
    "marginBottom": "28px",
}
CARD_STYLE = {
    "backgroundColor": "#ffffff",
    "border": "1px solid #e2e8f0",
    "borderRadius": "12px",
    "boxShadow": "0 2px 8px rgba(0,0,0,0.05)",
    "padding": "18px 20px",
    "textAlign": "center",
}
SECTION_HEADER = {
    "fontSize": "12px", "fontWeight": "800", "letterSpacing": "0.1em",
    "textTransform": "uppercase", "color": PALETTE["navy"],
    "marginBottom": "10px", "marginTop": "12px",
    "borderBottom": f"2px solid #dbeafe", "paddingBottom": "6px",
}
CHART_TITLE_STYLE = {
    "fontSize": "17px", "fontWeight": "700", "color": "#0f172a", "marginBottom": "0px",
}
INSIGHT_BOX = {
    "backgroundColor": "#eff6ff", "border": "1px solid #bfdbfe",
    "borderLeft": f"4px solid {PALETTE['navy']}", "borderRadius": "8px",
    "padding": "12px 16px", "marginTop": "14px",
}
INSIGHT_LABEL = {
    "fontSize": "10px", "fontWeight": "800", "letterSpacing": "0.1em",
    "textTransform": "uppercase", "color": PALETTE["navy"], "marginBottom": "4px",
}
INSIGHT_TEXT  = {"fontSize": "13px", "color": "#1e293b", "lineHeight": "1.65", "margin": "0"}

FINDING_CARD = {
    "backgroundColor": "#f0fdf4", "border": "1px solid #bbf7d0",
    "borderLeft": f"5px solid {PALETTE['teal']}", "borderRadius": "10px",
    "padding": "16px 20px", "marginBottom": "16px",
}
ALERT_CARD = {
    "backgroundColor": "#fef9f0", "border": "1px solid #fde68a",
    "borderLeft": f"5px solid {PALETTE['orange']}", "borderRadius": "10px",
    "padding": "16px 20px", "marginBottom": "16px",
}
HT_PASS = {"backgroundColor": "#ecfdf5", "border": "1px solid #6ee7b7",
           "borderRadius": "8px", "padding": "12px 16px", "marginBottom": "10px"}
HT_FAIL = {"backgroundColor": "#fff1f2", "border": "1px solid #fca5a5",
           "borderRadius": "8px", "padding": "12px 16px", "marginBottom": "10px"}

# ============================================================================
# APP
# ============================================================================

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="Accident Pattern Analysis",
    suppress_callback_exceptions=True,
)
server = app.server

# ============================================================================
# LAYOUT HELPERS
# ============================================================================

def chart_card(title, graph_id, insight_id, graph_config=None):
    cfg = graph_config or {}
    return dbc.Row(dbc.Col(html.Div([
        html.P(title, style=CHART_TITLE_STYLE),
        dcc.Graph(
            id=graph_id,
            config={"displayModeBar": True, "scrollZoom": cfg.get("scrollZoom", False),
                    "responsive": True, "toImageButtonOptions": {"format": "png", "scale": 2}},
            style={"width": "100%"},
        ),
        html.Div([
            html.P("Chart Insight", style=INSIGHT_LABEL),
            html.P(id=insight_id, children="Loading…", style=INSIGHT_TEXT),
        ], style=INSIGHT_BOX),
    ], style=CHART_CARD), width=12), className="mb-1")


def section_hdr(icon, text):
    return html.P(f"{icon}  {text}", style=SECTION_HEADER)


def make_dropdown(id_, label, options, multi=False):
    return dbc.Col([
        html.Label(label, style={"fontSize": "12px", "fontWeight": "700",
                                  "color": "#334155", "marginBottom": "4px"}),
        dcc.Dropdown(id=id_,
                     options=[{"label": o.title(), "value": o} for o in options],
                     multi=multi, placeholder=f"All {label}s", clearable=True,
                     style={"fontSize": "13px"}),
    ], md=2, sm=4, xs=6, className="mb-2")


def kpi_card(label, id_, accent=PALETTE["navy"]):
    return dbc.Col(html.Div([
        html.P(label, style={"fontSize": "11px", "color": "#64748b", "fontWeight": "700",
                              "letterSpacing": "0.07em", "textTransform": "uppercase",
                              "marginBottom": "6px"}),
        html.H3(id=id_, children="—",
                style={"fontSize": "26px", "fontWeight": "800",
                       "color": accent, "margin": "0", "lineHeight": "1"}),
    ], style=CARD_STYLE), md=3, sm=6, xs=6)


def finding_card(icon, title, body, style=None):
    s = style or FINDING_CARD
    return html.Div([
        html.P(f"{icon}  {title}",
               style={"fontWeight": "700", "color": PALETTE["navy"],
                      "fontSize": "14px", "marginBottom": "6px"}),
        html.P(body, style={"fontSize": "13px", "color": "#334155",
                             "lineHeight": "1.6", "margin": "0"}),
    ], style=s)


def ht_result_card(title, q, h0, h1, test, stat_lbl, stat_val, p, alpha, decision, effect, interp):
    passed = p < alpha
    card_style = HT_PASS if passed else HT_FAIL
    badge_color = "#059669" if passed else "#dc2626"
    badge_text  = "REJECT H₀" if passed else "FAIL TO REJECT H₀"
    rows = [
        ("Research Question", q),
        ("Null Hypothesis (H₀)", h0),
        ("Alternative Hypothesis (H₁)", h1),
        ("Statistical Test", test),
        (stat_lbl, f"{stat_val}"),
        ("p-value", f"{p:.6f}"),
        ("Significance Level (α)", f"{alpha}"),
        ("Decision", html.Span(badge_text,
            style={"backgroundColor": badge_color, "color": "#fff",
                   "padding": "2px 10px", "borderRadius": "12px",
                   "fontSize": "11px", "fontWeight": "700"})),
        ("Effect Size", effect),
        ("Interpretation", interp),
    ]
    return html.Div([
        html.P(title, style={"fontWeight": "800", "color": PALETTE["navy"],
                              "fontSize": "15px", "marginBottom": "10px"}),
        html.Table([
            html.Tbody([
                html.Tr([
                    html.Td(lbl, style={"fontWeight": "600", "color": "#475569",
                                        "fontSize": "12px", "paddingRight": "16px",
                                        "paddingBottom": "6px", "whiteSpace": "nowrap",
                                        "verticalAlign": "top", "width": "220px"}),
                    html.Td(val, style={"fontSize": "13px", "color": "#0f172a",
                                        "paddingBottom": "6px"}),
                ]) for lbl, val in rows
            ])
        ], style={"width": "100%", "borderCollapse": "collapse"}),
    ], style=card_style)


# ============================================================================
# GLOBAL FILTER BAR (shared across all tabs)
# ============================================================================

FILTER_BAR = dbc.Row(dbc.Col(html.Div([
    dbc.Row([dbc.Col(html.P("🔧  Dashboard Filters",
                             style={**SECTION_HEADER, "marginBottom": "8px",
                                    "borderBottom": "none"}), width=12)]),
    dbc.Row([
        make_dropdown("dd-state",    "State",     ALL_STATES,   multi=True),
        make_dropdown("dd-city",     "City",      ALL_CITIES,   multi=True),
        make_dropdown("dd-severity", "Severity",  ALL_SEVERITY, multi=True),
        make_dropdown("dd-cause",    "Cause",     ALL_CAUSES,   multi=True),
        make_dropdown("dd-road",     "Road Type", ALL_ROAD,     multi=True),
        make_dropdown("dd-weather",  "Weather",   ALL_WEATHER,  multi=True),
        dbc.Col([
            html.Label("Date Range", style={"fontSize": "12px", "fontWeight": "700",
                                             "color": "#334155", "marginBottom": "4px"}),
            dcc.DatePickerRange(
                id="date-range",
                min_date_allowed=DATE_MIN, max_date_allowed=DATE_MAX,
                start_date=DATE_MIN, end_date=DATE_MAX,
                display_format="DD/MM/YYYY", style={"fontSize": "12px"},
            ),
        ], md=2, sm=4, xs=6, className="mb-2"),
        dbc.Col([
            html.Label("\u00a0", style={"display": "block", "fontSize": "12px", "marginBottom": "4px"}),
            dbc.Button("↺  Reset Filters", id="btn-reset", color="secondary",
                       outline=True, size="sm", style={"width": "100%", "fontWeight": "600"}),
        ], md=2, sm=4, xs=6, className="mb-2"),
    ], className="g-2 align-items-end"),
], style={**CHART_CARD, "marginBottom": "16px"}), width=12))

# ============================================================================
# LAYOUT
# ============================================================================

app.layout = dbc.Container([

    # Masthead
    dbc.Row(dbc.Col(html.Div([
        html.H1("🚦 Accident Pattern Analysis",
                style={"fontWeight": "800", "color": PALETTE["navy"],
                       "fontSize": "28px", "marginBottom": "2px"}),
        html.P("Interactive analytics dashboard · 9,002 accident records · "
               "8 cities · 7 states · Jan 2022 – Apr 2025",
               style={"color": "#64748b", "fontSize": "14px", "marginBottom": "0"}),
    ], style={"padding": "20px 0 12px 0"}))),

    html.Hr(style={"borderColor": "#e2e8f0", "marginBottom": "12px"}),

    FILTER_BAR,

    # KPI Row
    dbc.Row([
        kpi_card("Total Accidents",         "kpi-total",      PALETTE["navy"]),
        kpi_card("Total Casualties",        "kpi-casualties", "#dc2626"),
        kpi_card("Fatal Accidents",         "kpi-fatal",      PALETTE["purple"]),
        kpi_card("Avg Risk Score",          "kpi-risk",       PALETTE["orange"]),
        kpi_card("Cities",                  "kpi-cities",     PALETTE["teal"]),
        kpi_card("States",                  "kpi-states",     "#0369a1"),
        kpi_card("Avg Casualties/Accident", "kpi-avg-cas",    "#b45309"),
    ], className="mb-3 g-2 row-cols-2 row-cols-sm-3 row-cols-md-4 row-cols-lg-7"),

    html.Hr(style={"borderColor": "#e2e8f0", "marginBottom": "16px"}),

    # Tabs
    dbc.Tabs(id="main-tabs", active_tab="tab-overview", children=[

        # ════════════════════════════════════════════════
        # TAB 1 — OVERVIEW
        # ════════════════════════════════════════════════
        dbc.Tab(label="📊 Overview", tab_id="tab-overview", children=[
            html.Div([
                section_hdr("📊", "Overview — Accident Distribution"),
                chart_card("Accident Severity Distribution",
                           "chart-severity-donut", "insight-severity-donut"),
                chart_card("City-wise Accident Distribution",
                           "chart-city-bar", "insight-city-bar"),
                chart_card("Accident Cause Analysis",
                           "chart-cause", "insight-cause"),
                chart_card("Geographical Accident Distribution",
                           "chart-map", "insight-map",
                           graph_config={"scrollZoom": True}),
                chart_card("Weather vs Accident Severity",
                           "chart-weather-severity", "insight-weather-severity"),
            ], className="pt-3")
        ]),

        # ════════════════════════════════════════════════
        # TAB 2 — TRENDS
        # ════════════════════════════════════════════════
        dbc.Tab(label="📅 Trends", tab_id="tab-trends", children=[
            html.Div([
                section_hdr("📅", "Trends in the Data"),
                chart_card("Monthly Accident Trend (by Severity)",
                           "chart-trend", "insight-trend"),
                chart_card("Hourly Accident Distribution",
                           "chart-hourly", "insight-hourly"),
                chart_card("Day-of-Week Accident Analysis",
                           "chart-dow", "insight-dow"),
                chart_card("Day & Hour Accident Heatmap",
                           "chart-heatmap", "insight-heatmap"),
                chart_card("Weather-wise Accident Trends",
                           "chart-weather-trend", "insight-weather-trend"),
                chart_card("Accident Severity Trends Over Time",
                           "chart-sev-trend", "insight-sev-trend"),
            ], className="pt-3")
        ]),

        # ════════════════════════════════════════════════
        # TAB 3 — CORRELATION
        # ════════════════════════════════════════════════
        dbc.Tab(label="🔗 Correlation", tab_id="tab-corr", children=[
            html.Div([
                section_hdr("🔗", "Correlation Analysis"),
                html.Div([
                    html.P("ℹ️  Correlation measures the strength and direction of a linear (Pearson) "
                           "or monotonic (Spearman) relationship between two variables. "
                           "Correlation does NOT imply causation.",
                           style={**INSIGHT_TEXT, "marginBottom": "8px",
                                  "backgroundColor": "#fffbeb", "borderLeft": f"4px solid {PALETTE['orange']}",
                                  "padding": "10px 14px", "borderRadius": "6px"}),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Correlation Method", style={"fontWeight": "700", "fontSize": "13px"}),
                            dcc.RadioItems(
                                id="corr-method",
                                options=[{"label": " Pearson (linear)", "value": "pearson"},
                                         {"label": " Spearman (monotonic)", "value": "spearman"}],
                                value="pearson",
                                inline=True,
                                style={"fontSize": "13px"},
                                inputStyle={"marginRight": "4px", "marginLeft": "12px"},
                            ),
                        ], md=6),
                    ], className="mb-3"),
                ], style={**CHART_CARD, "marginBottom": "16px"}),
                chart_card("Correlation Heatmap",
                           "chart-corr-heat", "insight-corr-heat"),
                chart_card("Risk Score vs Casualties (Scatter)",
                           "chart-scatter-risk-cas", "insight-scatter-risk-cas"),
                chart_card("Vehicles Involved vs Casualties",
                           "chart-scatter-veh-cas", "insight-scatter-veh-cas"),
                chart_card("Correlation Strength — Ranked Bar Chart",
                           "chart-corr-bar", "insight-corr-bar"),
            ], className="pt-3")
        ]),

        # ════════════════════════════════════════════════
        # TAB 4 — HYPOTHESIS TESTING
        # ════════════════════════════════════════════════
        dbc.Tab(label="🧪 Hypothesis Tests", tab_id="tab-hyp", children=[
            html.Div([
                section_hdr("🧪", "Hypothesis Testing  (α = 0.05)"),
                html.Div([
                    html.P("All hypothesis tests below are computed on the full unfiltered dataset "
                           "to ensure statistical power. Test statistics and p-values are exact.",
                           style={**INSIGHT_TEXT, "backgroundColor": "#f0f9ff",
                                  "borderLeft": f"4px solid {PALETTE['teal']}",
                                  "padding": "10px 14px", "borderRadius": "6px"}),
                ], style={**CHART_CARD, "marginBottom": "16px"}),

                # Test 1
                dbc.Row(dbc.Col(html.Div([
                    ht_result_card(
                        "Test 1 — Weather Condition vs Accident Severity",
                        q="Is accident severity associated with weather conditions?",
                        h0="Weather condition and accident severity are statistically independent.",
                        h1="Weather condition and accident severity are associated.",
                        test="Chi-Square Test of Independence (χ²)",
                        stat_lbl="χ² Statistic",
                        stat_val=HT1["chi2"],
                        p=HT1["p"],
                        alpha=0.05,
                        decision="",
                        effect=f"Cramér's V = {HT1['cramers_v']} (effect size)",
                        interp=(
                            f"Based on a contingency table of {HT1['n']:,} records "
                            f"(df = {HT1['dof']}), the chi-square statistic is {HT1['chi2']}. "
                            f"{'A p-value < 0.05 indicates sufficient evidence to reject the null hypothesis — weather and severity are statistically associated.' if HT1['p'] < 0.05 else 'A p-value ≥ 0.05 means we do not have sufficient evidence to reject independence.'} "
                            f"Cramér's V = {HT1['cramers_v']} indicates the practical magnitude of the association."
                        ),
                    ),
                ], style=CHART_CARD), width=12), className="mb-1"),

                # Test 2
                dbc.Row(dbc.Col(html.Div([
                    ht_result_card(
                        "Test 2 — Road Type vs Accident Severity",
                        q="Does road type influence accident severity?",
                        h0="Road type and accident severity are statistically independent.",
                        h1="Road type and accident severity are associated.",
                        test="Chi-Square Test of Independence (χ²)",
                        stat_lbl="χ² Statistic",
                        stat_val=HT2["chi2"],
                        p=HT2["p"],
                        alpha=0.05,
                        decision="",
                        effect=f"Cramér's V = {HT2['cramers_v']}",
                        interp=(
                            f"n = {HT2['n']:,}, df = {HT2['dof']}, χ² = {HT2['chi2']}. "
                            f"{'Evidence supports a statistically significant association between road type and severity.' if HT2['p'] < 0.05 else 'Insufficient evidence to conclude road type affects severity.'}"
                        ),
                    ),
                ], style=CHART_CARD), width=12), className="mb-1"),

                # Test 3
                dbc.Row(dbc.Col(html.Div([
                    ht_result_card(
                        "Test 3 — Peak Hour vs Risk Score",
                        q="Do accidents during peak hours have different risk score distributions?",
                        h0="Risk score distributions are equal for peak-hour and non-peak-hour accidents.",
                        h1="Risk score distributions differ between peak and non-peak hours.",
                        test="Mann-Whitney U Test (non-parametric, two-sided)",
                        stat_lbl="U Statistic",
                        stat_val=HT3["U"],
                        p=HT3["p"],
                        alpha=0.05,
                        decision="",
                        effect=f"Rank-biserial r = {HT3['r']} (n₀={HT3['n0']:,}, n₁={HT3['n1']:,})",
                        interp=(
                            f"Mann-Whitney U = {HT3['U']:.0f}, p = {HT3['p']:.6f}. "
                            f"{'The distributions differ significantly — peak-hour and non-peak-hour accidents have different risk score profiles.' if HT3['p'] < 0.05 else 'No statistically significant difference found between peak and non-peak hour risk scores.'} "
                            f"Rank-biserial r = {HT3['r']} indicates the effect magnitude."
                        ),
                    ),
                ], style=CHART_CARD), width=12), className="mb-1"),

                # Test 4
                dbc.Row(dbc.Col(html.Div([
                    ht_result_card(
                        "Test 4 — Accident Severity vs Casualty Count",
                        q="Do casualty distributions differ across accident severity categories?",
                        h0="Casualty distributions are equal across minor, major, and fatal severity categories.",
                        h1="At least one severity category has a different casualty distribution.",
                        test=f"Kruskal-Wallis H Test ({HT4['k']} groups)",
                        stat_lbl="H Statistic",
                        stat_val=HT4["H"],
                        p=HT4["p"],
                        alpha=0.05,
                        decision="",
                        effect="Eta-squared (η²) ≈ H / (n − 1) where n = total observations",
                        interp=(
                            f"Kruskal-Wallis H = {HT4['H']}, p = {HT4['p']:.6f} ({HT4['k']} groups). "
                            f"{'Significant differences exist in casualty counts across severity classes.' if HT4['p'] < 0.05 else 'No significant differences found in casualty distributions across severity groups.'}"
                        ),
                    ),
                ], style=CHART_CARD), width=12), className="mb-1"),

                # Summary table
                dbc.Row(dbc.Col(html.Div([
                    html.P("Hypothesis Test Results — Summary",
                           style={**CHART_TITLE_STYLE, "marginBottom": "14px"}),
                    dash_table.DataTable(
                        id="ht-summary-table",
                        columns=[
                            {"name": "Test", "id": "test"},
                            {"name": "Variables", "id": "vars"},
                            {"name": "Method", "id": "method"},
                            {"name": "Statistic", "id": "stat"},
                            {"name": "p-value", "id": "pval"},
                            {"name": "Decision (α=0.05)", "id": "decision"},
                            {"name": "Effect Size", "id": "effect"},
                        ],
                        data=[
                            {"test": "Test 1", "vars": "Weather × Severity",
                             "method": "Chi-Square", "stat": HT1["chi2"],
                             "pval": HT1["p"],
                             "decision": "REJECT H₀" if HT1["p"] < 0.05 else "FAIL TO REJECT H₀",
                             "effect": f"Cramér's V = {HT1['cramers_v']}"},
                            {"test": "Test 2", "vars": "Road Type × Severity",
                             "method": "Chi-Square", "stat": HT2["chi2"],
                             "pval": HT2["p"],
                             "decision": "REJECT H₀" if HT2["p"] < 0.05 else "FAIL TO REJECT H₀",
                             "effect": f"Cramér's V = {HT2['cramers_v']}"},
                            {"test": "Test 3", "vars": "Peak Hour vs Risk Score",
                             "method": "Mann-Whitney U", "stat": HT3["U"],
                             "pval": HT3["p"],
                             "decision": "REJECT H₀" if HT3["p"] < 0.05 else "FAIL TO REJECT H₀",
                             "effect": f"r = {HT3['r']}"},
                            {"test": "Test 4", "vars": "Severity × Casualties",
                             "method": "Kruskal-Wallis", "stat": HT4["H"],
                             "pval": HT4["p"],
                             "decision": "REJECT H₀" if HT4["p"] < 0.05 else "FAIL TO REJECT H₀",
                             "effect": "η² ≈ H/(n-1)"},
                        ],
                        style_header={"backgroundColor": PALETTE["navy"], "color": "#fff",
                                      "fontWeight": "700", "fontSize": "12px"},
                        style_cell={"textAlign": "left", "padding": "8px 12px",
                                    "fontSize": "12px", "fontFamily": "inherit"},
                        style_data_conditional=[
                            {"if": {"filter_query": '{decision} = "REJECT H₀"'},
                             "backgroundColor": "#ecfdf5", "color": "#065f46"},
                            {"if": {"filter_query": '{decision} = "FAIL TO REJECT H₀"'},
                             "backgroundColor": "#fff1f2", "color": "#991b1b"},
                        ],
                        style_table={"width": "100%"},
                    ),
                ], style=CHART_CARD), width=12), className="mb-1"),

            ], className="pt-3")
        ]),

        # ════════════════════════════════════════════════
        # TAB 5 — KEY FINDINGS
        # ════════════════════════════════════════════════
        dbc.Tab(label="💡 Key Findings", tab_id="tab-findings", children=[
            html.Div(id="findings-content", className="pt-3")
        ]),

        # ════════════════════════════════════════════════
        # TAB 6 — STATISTICAL SUMMARY
        # ════════════════════════════════════════════════
        dbc.Tab(label="📋 Summary Table", tab_id="tab-summary", children=[
            html.Div([
                section_hdr("📋", "Statistical Summary — All 23 Dataset Features"),
                html.Div([
                    dbc.Row([
                        dbc.Col([
                            html.Label("Feature Type", style={"fontWeight": "700", "fontSize": "13px"}),
                            dcc.RadioItems(
                                id="summary-type",
                                options=[
                                    {"label": " Numerical", "value": "numerical"},
                                    {"label": " Categorical", "value": "categorical"},
                                    {"label": " Date / Time", "value": "datetime"},
                                ],
                                value="numerical",
                                inline=True,
                                style={"fontSize": "13px"},
                                inputStyle={"marginRight": "4px", "marginLeft": "12px"},
                            ),
                        ], md=8),
                        dbc.Col([
                            dbc.Button("⬇ Export CSV", id="btn-export-summary",
                                       color="primary", outline=True, size="sm"),
                            dcc.Download(id="download-summary"),
                        ], md=4, className="d-flex align-items-end justify-content-end"),
                    ], className="mb-3"),
                ], style={**CHART_CARD, "marginBottom": "16px"}),
                dbc.Row(dbc.Col(html.Div(id="summary-table-container"), width=12)),
            ], className="pt-3")
        ]),

    ], className="mb-4"),

    # Footer download row
    dbc.Row(dbc.Col(html.Div([
        dbc.Button("⬇  Download Filtered Data (CSV)", id="btn-download",
                   color="primary", size="sm"),
        dcc.Download(id="download-data"),
        html.Span(" Export filtered dataset.", style={"fontSize": "12px", "color": "#64748b",
                                                        "marginLeft": "10px"}),
    ], style={"padding": "4px 0 24px 0"}), width=12)),

    html.Hr(style={"borderColor": "#e2e8f0"}),
    html.P("Accident Pattern Analysis · Dash & Plotly · Academic Project",
           style={"textAlign": "center", "fontSize": "11px",
                  "color": "#94a3b8", "marginBottom": "20px"}),

], fluid=True, style={
    "fontFamily": '-apple-system,"Segoe UI",Roboto,system-ui,sans-serif',
    "backgroundColor": "#f8fafc", "maxWidth": "1400px",
    "margin": "0 auto", "padding": "0 20px",
})


# ============================================================================
# FILTER HELPERS
# ============================================================================

def _empty_fig(msg="No data for the current filter selection."):
    fig = go.Figure()
    fig.update_layout(paper_bgcolor="#f8fafc", plot_bgcolor="#f8fafc", height=400,
                      margin=dict(r=0, t=0, l=0, b=0),
                      annotations=[dict(text=f"<b>{msg}</b>", x=0.5, y=0.5,
                                        xref="paper", yref="paper", showarrow=False,
                                        font=dict(size=15, color="#94a3b8"))])
    return fig


def apply_filters(state, city, severity, cause, road, weather, start_date, end_date):
    dff = df.copy()
    if state:    dff = dff[dff["state"].isin([str(s) for s in state])]
    if city:     dff = dff[dff["city"].isin([str(c) for c in city])]
    if severity: dff = dff[dff["accident_severity"].isin([str(s) for s in severity])]
    if cause:    dff = dff[dff["cause"].isin([str(c) for c in cause])]
    if road:     dff = dff[dff["road_type"].isin([str(r) for r in road])]
    if weather:  dff = dff[dff["weather"].isin([str(w) for w in weather])]
    if start_date and end_date:
        dff = dff[(dff["date"] >= pd.to_datetime(start_date)) &
                  (dff["date"] <= pd.to_datetime(end_date))]
    return dff


_FI = [
    Input("dd-state",    "value"), Input("dd-city",     "value"),
    Input("dd-severity", "value"), Input("dd-cause",    "value"),
    Input("dd-road",     "value"), Input("dd-weather",  "value"),
    Input("date-range",  "start_date"), Input("date-range", "end_date"),
]


# ============================================================================
# RESET CALLBACK
# ============================================================================

@callback(
    Output("dd-state","value"), Output("dd-city","value"),
    Output("dd-severity","value"), Output("dd-cause","value"),
    Output("dd-road","value"), Output("dd-weather","value"),
    Output("date-range","start_date"), Output("date-range","end_date"),
    Input("btn-reset","n_clicks"), prevent_initial_call=True,
)
def reset_filters(_):
    return None, None, None, None, None, None, DATE_MIN, DATE_MAX


# ============================================================================
# KPI CALLBACK
# ============================================================================

@callback(
    Output("kpi-total","children"), Output("kpi-casualties","children"),
    Output("kpi-fatal","children"), Output("kpi-risk","children"),
    Output("kpi-cities","children"), Output("kpi-states","children"),
    Output("kpi-avg-cas","children"),
    *_FI,
)
def update_kpis(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty:
        return "0","0","0","—","0","0","—"
    avg_cas = dff["casualties"].sum() / len(dff) if len(dff) else 0
    return (
        f"{len(dff):,}",
        f"{int(dff['casualties'].sum()):,}",
        f"{(dff['accident_severity'].str.lower()=='fatal').sum():,}",
        f"{dff['risk_score'].mean():.2f}",
        f"{dff['city'].nunique()}",
        f"{dff['state'].nunique()}",
        f"{avg_cas:.2f}",
    )


# ============================================================================
# TAB 1 — OVERVIEW CALLBACKS
# ============================================================================

@callback(Output("chart-severity-donut","figure"), *_FI)
def chart_sev_donut(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    sev = dff.groupby("accident_severity", observed=True).size().reset_index(name="count")
    sev["accident_severity"] = sev["accident_severity"].str.lower()
    sev = sev[sev["count"] > 0]
    total = sev["count"].sum()
    fig = px.pie(sev, names="accident_severity", values="count", hole=0.52,
                 color="accident_severity", color_discrete_map=SEV_COLORS,
                 category_orders={"accident_severity": SEV_ORDER},
                 height=440, template=TMPL)
    fig.update_traces(textinfo="percent+label", textfont_size=13,
                      hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>%{percent}<extra></extra>",
                      pull=[0.04 if s == "fatal" else 0 for s in sev["accident_severity"]])
    fig.update_layout(showlegend=True,
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05),
                      margin=dict(r=10, t=20, l=10, b=20),
                      annotations=[dict(text=f"<b>{total:,}</b><br>accidents",
                                        x=0.5, y=0.5, font_size=14, showarrow=False)])
    return fig

@callback(Output("insight-severity-donut","children"), *_FI)
def ins_sev_donut(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    t = len(dff)
    c = dff["accident_severity"].str.lower().value_counts()
    minor, major, fatal = c.get("minor",0), c.get("major",0), c.get("fatal",0)
    return (f"{t:,} accidents: {minor:,} minor ({minor/t*100:.1f}%), "
            f"{major:,} major ({major/t*100:.1f}%), {fatal:,} fatal ({fatal/t*100:.1f}%). "
            f"The fatal slice is pulled outward for emphasis.")


@callback(Output("chart-city-bar","figure"), *_FI)
def chart_city_bar(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    cg = dff.groupby("city", observed=True).size().reset_index(name="accidents").sort_values("accidents", ascending=True)
    # Use explicit colour per bar (gradient from teal to navy) — avoids invisible-bar
    # issue where continuous scales map near-equal values to near-white.
    n = len(cg)
    blue_shades = px.colors.sample_colorscale("Blues", [0.45 + 0.55 * i / max(n - 1, 1) for i in range(n)])
    fig = px.bar(cg, x="accidents", y="city", orientation="h",
                 text="accidents", labels={"accidents":"Accidents","city":"City"},
                 height=max(380, len(cg)*52), template=TMPL,
                 color_discrete_sequence=blue_shades)
    fig.update_traces(textposition="outside", textfont_size=11,
                      hovertemplate="<b>%{y}</b><br>Accidents: %{x:,}<extra></extra>")
    fig.update_layout(showlegend=False, margin=dict(r=60, t=20, l=10, b=20),
                      xaxis=dict(title="Number of Accidents",
                                 range=[0, cg["accidents"].max() * 1.15]),
                      yaxis_title="")
    return fig

@callback(Output("insight-city-bar","children"), *_FI)
def ins_city_bar(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    cg = dff.groupby("city", observed=True).size().sort_values(ascending=False)
    return (f"{len(cg)} cities, {len(dff):,} total accidents. "
            f"{cg.index[0]} leads with {int(cg.iloc[0]):,} accidents "
            f"({cg.iloc[0]/len(dff)*100:.1f}% of selection).")


@callback(Output("chart-cause","figure"), *_FI)
def chart_cause(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    cg = dff.groupby("cause", observed=True).agg(
        accidents=("accident_id","count"), casualties=("casualties","sum")
    ).reset_index().sort_values("accidents", ascending=True)
    cg["cause_label"] = cg["cause"].str.title()
    n = len(cg)
    # Sample from mid-to-dark range of Oranges so bars stay visible on white bg
    orange_shades = px.colors.sample_colorscale("Oranges", [0.4 + 0.6 * i / max(n - 1, 1) for i in range(n)])
    fig = px.bar(cg, x="accidents", y="cause_label", orientation="h",
                 text="accidents", custom_data=["casualties"],
                 labels={"accidents":"Accidents","cause_label":"Cause"},
                 height=max(380, len(cg)*58), template=TMPL,
                 color_discrete_sequence=orange_shades)
    fig.update_traces(textposition="outside", textfont_size=11,
                      hovertemplate="<b>%{y}</b><br>Accidents: %{x:,}<br>Casualties: %{customdata[0]:,}<extra></extra>")
    fig.update_layout(showlegend=False, margin=dict(r=60, t=20, l=10, b=20),
                      xaxis=dict(title="Number of Accidents",
                                 range=[0, cg["accidents"].max() * 1.15]))
    return fig

@callback(Output("insight-cause","children"), *_FI)
def ins_cause(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    cg = dff.groupby("cause", observed=True).size()
    top = cg.idxmax(); n = int(cg.max())
    return (f"'{top.title()}' is the most frequent cause ({n:,} accidents, "
            f"{n/len(dff)*100:.1f}%). Hover over bars to see associated casualty counts.")


@callback(Output("chart-map","figure"), *_FI)
def chart_map(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    md = dff.dropna(subset=["latitude","longitude"]).copy()
    md = md[md["latitude"].between(-90,90) & md["longitude"].between(-180,180)]
    md["risk_score"] = md["risk_score"].clip(lower=0.01)
    if md.empty: return _empty_fig("No valid coordinates.")
    s = md.sample(min(4000, len(md)), random_state=42)
    ps = [x for x in SEV_ORDER if x in s["accident_severity"].unique()]
    fig = px.scatter_map(s, lat="latitude", lon="longitude",
                         color="accident_severity", color_discrete_map=SEV_COLORS,
                         size="risk_score", size_max=14, opacity=0.72,
                         hover_name="city",
                         hover_data={"accident_severity":True,"cause":True,"date":True,
                                     "risk_score":":.2f","casualties":True,
                                     "latitude":False,"longitude":False},
                         map_style="open-street-map", zoom=3.8,
                         center=dict(lat=20.5937, lon=78.9629),
                         height=560, category_orders={"accident_severity": ps})
    fig.update_layout(margin=dict(r=0,t=10,l=0,b=0), legend_title_text="Severity",
                      legend=dict(bgcolor="rgba(255,255,255,0.85)",
                                  bordercolor="#e2e8f0", borderwidth=1))
    return fig

@callback(Output("insight-map","children"), *_FI)
def ins_map(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    n = len(dff); fp = (dff["accident_severity"].str.lower()=="fatal").mean()*100
    top = dff.groupby("city", observed=True).size().idxmax()
    return (f"{n:,} records mapped (up to 4,000 shown). {fp:.1f}% fatal. "
            f"Highest concentration: {top}. Dot size = risk score.")


@callback(Output("chart-weather-severity","figure"), *_FI)
def chart_ws(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    ws = dff.groupby(["weather","accident_severity"], observed=True).size().reset_index(name="count")
    ws["weather"] = ws["weather"].str.title()
    ws["accident_severity"] = ws["accident_severity"].str.lower()
    ws["total"] = ws.groupby("weather")["count"].transform("sum")
    ws["pct"] = (ws["count"]/ws["total"]*100).round(1)
    present = [s for s in SEV_ORDER if s in ws["accident_severity"].unique()]
    fig = px.bar(ws[ws["accident_severity"].isin(present)],
                 x="weather", y="pct", color="accident_severity", barmode="stack",
                 color_discrete_map=SEV_COLORS, category_orders={"accident_severity": present},
                 custom_data=["count","total"],
                 labels={"weather":"Weather","pct":"% of Accidents","accident_severity":"Severity"},
                 height=430, template=TMPL)
    fig.update_traces(hovertemplate="<b>%{x}</b> — %{fullData.name}<br>Share: %{y:.1f}%<br>Count: %{customdata[0]:,}<extra></extra>")
    fig.update_layout(legend_title_text="Severity", yaxis=dict(title="% of Accidents",ticksuffix="%"),
                      margin=dict(r=10,t=20,l=10,b=20))
    return fig

@callback(Output("insight-weather-severity","children"), *_FI)
def ins_ws(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    ws = dff.groupby(["weather","accident_severity"], observed=True).size().reset_index(name="count")
    ws["weather"] = ws["weather"].str.lower(); ws["accident_severity"] = ws["accident_severity"].str.lower()
    tots = ws.groupby("weather")["count"].sum()
    fatals = ws[ws["accident_severity"]=="fatal"].groupby("weather")["count"].sum()
    if fatals.empty: return "No fatal accidents in this selection."
    rates = (fatals/tots*100).dropna().round(1)
    worst = rates.idxmax(); best = rates.idxmin()
    return (f"100% stacked bars show severity mix per weather condition. "
            f"'{worst.title()}' has the highest fatal rate ({float(rates[worst]):.1f}%); "
            f"'{best.title()}' has the lowest ({float(rates[best]):.1f}%).")


# ============================================================================
# TAB 2 — TRENDS CALLBACKS
# ============================================================================

@callback(Output("chart-trend","figure"), *_FI)
def chart_trend(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    md = dff.groupby(["year","month","accident_severity"], observed=True).size().reset_index(name="count")
    md["year"] = md["year"].astype(int); md["month"] = md["month"].astype(int)
    md["period"] = md["year"].astype(str)+"-"+md["month"].apply(lambda m: f"{m:02d}")
    md = md.sort_values(["year","month"])
    present = [s for s in SEV_ORDER if s in md["accident_severity"].unique()]
    fig = px.line(md[md["accident_severity"].isin(present)], x="period", y="count",
                  color="accident_severity", color_discrete_map=SEV_COLORS,
                  markers=True, category_orders={"accident_severity": present},
                  labels={"period":"Month","count":"Accidents","accident_severity":"Severity"},
                  height=460, template=TMPL)
    fig.update_traces(line_width=2.5, marker_size=6,
                      hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y}<extra></extra>")
    fig.update_layout(legend_title_text="Severity", hovermode="x unified",
                      xaxis=dict(tickangle=-45, tickfont_size=10),
                      yaxis_title="Number of Accidents", margin=dict(r=10,t=20,l=10,b=60))
    return fig

@callback(Output("insight-trend","children"), *_FI)
def ins_trend(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    ms = dff.groupby(["year","month"]).size(); pk = ms.idxmax()
    pk_lbl = f"{MONTH_NAMES.get(pk[1],pk[1])} {pk[0]}"
    fatals = dff[dff["accident_severity"].str.lower()=="fatal"]
    fn = ""
    if not fatals.empty:
        fm = fatals.groupby(["year","month"]).size().idxmax()
        fn = f" Fatal peak: {MONTH_NAMES.get(fm[1],fm[1])} {fm[0]} ({fatals.groupby(['year','month']).size().max():,})."
    return (f"{len(dff):,} total. Busiest month: {pk_lbl} ({int(ms.max()):,} accidents).{fn} "
            f"Note: Jan–Apr 2025 are partial-year data and should not be compared directly with full years.")


@callback(Output("chart-hourly","figure"), *_FI)
def chart_hourly(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    hg = dff.groupby("hour").size().reset_index(name="count")
    # Set colorscale range to start at 0 so the minimum non-zero count
    # always gets a visible (non-white) colour, not just the darkest bar.
    c_min = 0
    c_max = int(hg["count"].max())
    fig = px.bar(hg, x="hour", y="count", color="count",
                 color_continuous_scale="Plasma",
                 range_color=[c_min, c_max],
                 labels={"hour":"Hour of Day","count":"Accidents"},
                 height=440, template=TMPL)
    for x0,x1,lbl in [(7,10,"Morning Rush"),(17,20,"Evening Rush")]:
        fig.add_vrect(x0=x0,x1=x1,fillcolor="rgba(234,88,12,0.12)",line_width=0,
                      annotation_text=lbl, annotation_position="top left",
                      annotation_font=dict(size=10,color=PALETTE["orange"]))
    fig.update_traces(hovertemplate="%{x}:00 — <b>%{y:,}</b> accidents<extra></extra>")
    fig.update_layout(coloraxis_showscale=True,
                      coloraxis_colorbar=dict(title="Count", thickness=12),
                      hovermode="x",
                      xaxis=dict(title="Hour of Day", dtick=1),
                      yaxis=dict(title="Number of Accidents",
                                 range=[0, c_max * 1.12]),
                      margin=dict(r=70, t=20, l=10, b=20))
    return fig

@callback(Output("insight-hourly","children"), *_FI)
def ins_hourly(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    hg = dff.groupby("hour").size(); pk = hg.idxmax()
    return (f"Hourly distribution of {len(dff):,} accidents. "
            f"Peak hour: {pk:02d}:00 ({int(hg.max()):,} accidents). "
            f"Shaded zones mark morning (07–10) and evening (17–20) rush hours.")


@callback(Output("chart-dow","figure"), *_FI)
def chart_dow(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    dg = dff.groupby("day_of_week", observed=True).size().reset_index(name="count")
    dg["day_of_week"] = pd.Categorical(dg["day_of_week"], categories=DAY_ORDER, ordered=True)
    dg = dg.sort_values("day_of_week")
    colors = [PALETTE["orange"] if d in ["Saturday","Sunday"] else PALETTE["navy"]
              for d in dg["day_of_week"]]
    d_max = int(dg["count"].max()) if not dg.empty else 1
    fig = px.bar(dg, x="day_of_week", y="count", text="count",
                 labels={"day_of_week":"Day","count":"Accidents"},
                 height=440, template=TMPL)
    fig.update_traces(marker_color=colors, textposition="outside",
                      textfont_size=11,
                      hovertemplate="<b>%{x}</b><br>%{y:,} accidents<extra></extra>")
    fig.update_layout(margin=dict(r=10, t=20, l=10, b=20),
                      xaxis_title="Day of Week", yaxis_title="Accidents",
                      yaxis=dict(range=[0, d_max * 1.15]))
    return fig

@callback(Output("insight-dow","children"), *_FI)
def ins_dow(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    dg = dff.groupby("day_of_week", observed=True).size()
    top = dg.idxmax()
    we = int(dff["is_weekend"].sum())
    return (f"Day-of-week distribution of {len(dff):,} accidents. "
            f"'{top}' records the most ({int(dg[top]):,}). "
            f"Weekend accidents (orange): {we:,} ({we/len(dff)*100:.1f}%).")


@callback(Output("chart-heatmap","figure"), *_FI)
def chart_heatmap(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    pv = dff.groupby(["day_of_week","hour"], observed=True).size().reset_index(name="count")
    pv["day_of_week"] = pd.Categorical(pv["day_of_week"], categories=DAY_ORDER, ordered=True)
    mx = pv.sort_values("day_of_week").pivot(index="day_of_week",columns="hour",values="count").fillna(0).astype(int)
    fig = px.imshow(mx, color_continuous_scale="YlOrRd",
                    labels=dict(x="Hour",y="Day",color="Accidents"),
                    aspect="auto", height=380, template=TMPL, text_auto=True)
    fig.update_traces(hovertemplate="%{y}, %{x}:00 → <b>%{z}</b> accidents<extra></extra>")
    fig.update_layout(xaxis=dict(tickvals=list(range(24)),
                                 ticktext=[f"{h:02d}:00" for h in range(24)],
                                 tickangle=-45,tickfont_size=10),
                      margin=dict(r=10,t=20,l=10,b=50),
                      coloraxis_colorbar=dict(title="Count",thickness=12))
    return fig

@callback(Output("insight-heatmap","children"), *_FI)
def ins_heatmap(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    pv = dff.groupby(["day_of_week","hour"], observed=True).size().reset_index(name="count")
    pk = pv.loc[pv["count"].idxmax()]
    return (f"{len(dff):,} accidents across all hour-day slots. "
            f"Peak: {pk['day_of_week']} {int(pk['hour']):02d}:00 ({int(pk['count']):,} accidents). "
            f"Darker cells = higher accident density.")


@callback(Output("chart-weather-trend","figure"), *_FI)
def chart_wt(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    wg = dff.groupby("weather", observed=True).size().reset_index(name="count").sort_values("count",ascending=False)
    wg["weather"] = wg["weather"].str.title()
    w_max = int(wg["count"].max()) if not wg.empty else 1
    fig = px.bar(wg, x="weather", y="count", color="weather",
                 color_discrete_sequence=VIVID, text="count",
                 labels={"weather":"Weather","count":"Accidents"},
                 height=440, template=TMPL)
    fig.update_traces(textposition="outside", textfont_size=12,
                      hovertemplate="<b>%{x}</b><br>%{y:,} accidents<extra></extra>")
    fig.update_layout(showlegend=False, margin=dict(r=10, t=20, l=10, b=20),
                      yaxis=dict(range=[0, w_max * 1.15]))
    return fig

@callback(Output("insight-weather-trend","children"), *_FI)
def ins_wt(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    wg = dff.groupby("weather", observed=True).size().sort_values(ascending=False)
    return (f"Weather-wise breakdown of {len(dff):,} accidents. "
            f"'{wg.index[0].title()}' is the most frequent condition ({int(wg.iloc[0]):,} accidents). "
            f"Note: accident counts reflect frequency, not rate — common conditions naturally appear more.")


@callback(Output("chart-sev-trend","figure"), *_FI)
def chart_sev_trend(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    yg = dff.groupby(["year","accident_severity"], observed=True).size().reset_index(name="count")
    yg["year"] = yg["year"].astype(str)
    present = [s for s in SEV_ORDER if s in yg["accident_severity"].unique()]
    fig = px.area(yg[yg["accident_severity"].isin(present)], x="year", y="count",
                  color="accident_severity", color_discrete_map=SEV_COLORS,
                  category_orders={"accident_severity": present},
                  labels={"year":"Year","count":"Accidents","accident_severity":"Severity"},
                  height=430, template=TMPL)
    fig.update_traces(hovertemplate="<b>%{x}</b> — %{fullData.name}: %{y:,}<extra></extra>")
    fig.update_layout(hovermode="x unified", legend_title_text="Severity",
                      margin=dict(r=10,t=20,l=10,b=20))
    return fig

@callback(Output("insight-sev-trend","children"), *_FI)
def ins_sev_trend(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    yg = dff.groupby(["year","accident_severity"], observed=True).size().reset_index(name="count")
    fatals = yg[yg["accident_severity"].str.lower()=="fatal"]
    note = ""
    if not fatals.empty:
        pk_yr = fatals.loc[fatals["count"].idxmax(), "year"]
        note = f" Fatals peaked in {pk_yr}."
    return (f"Stacked area shows how severity mix changed year-over-year for {len(dff):,} accidents.{note} "
            f"⚠ 2022 and 2025 are partial years — treat absolute values with caution.")


# ============================================================================
# TAB 3 — CORRELATION CALLBACKS
# ============================================================================

@callback(Output("chart-corr-heat","figure"),
          Input("corr-method","value"), *_FI)
def chart_corr_heat(method, state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    cols = [c for c in _valid_num if c in dff.columns]
    if dff.empty or len(cols) < 2: return _empty_fig()
    corr = dff[cols].corr(method=method).round(3)
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    text_auto=".2f", aspect="auto", height=500, template=TMPL,
                    title=f"{method.title()} Correlation Matrix")
    fig.update_traces(hovertemplate="%{x} vs %{y}<br>r = %{z:.4f}<extra></extra>")
    fig.update_layout(coloraxis_colorbar=dict(title="r",thickness=12),
                      xaxis=dict(tickangle=-45), margin=dict(r=10,t=50,l=10,b=10))
    return fig

@callback(Output("insight-corr-heat","children"),
          Input("corr-method","value"), *_FI)
def ins_corr_heat(method, state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    cols = [c for c in _valid_num if c in dff.columns]
    if dff.empty or len(cols) < 2: return "No data."
    corr = dff[cols].corr(method=method)
    # Strongest off-diagonal pair
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    vals = corr.where(mask).abs().stack()
    top_pair = vals.idxmax(); top_r = corr.loc[top_pair[0], top_pair[1]]
    return (f"{method.title()} correlation matrix for {len(cols)} numerical features "
            f"({len(dff):,} records). Strongest pair: {top_pair[0]} × {top_pair[1]} "
            f"(r = {top_r:.3f}). Blue = positive, Red = negative. "
            f"Correlation does not imply causation.")


@callback(Output("chart-scatter-risk-cas","figure"), *_FI)
def chart_scatter_rc(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    s = dff.sample(min(2000, len(dff)), random_state=42)
    r, p = stats.pearsonr(s["risk_score"], s["casualties"])
    fig = px.scatter(s, x="risk_score", y="casualties",
                     color="accident_severity", color_discrete_map=SEV_COLORS,
                     opacity=0.55, size_max=8,
                     labels={"risk_score":"Risk Score","casualties":"Casualties",
                              "accident_severity":"Severity"},
                     height=460, template=TMPL,
                     trendline="ols", trendline_scope="overall",
                     trendline_color_override="#334155")
    fig.update_layout(legend_title_text="Severity", margin=dict(r=10,t=30,l=10,b=10),
                      title=f"Risk Score vs Casualties  (Pearson r = {r:.3f}, p = {p:.4f})")
    return fig

@callback(Output("insight-scatter-risk-cas","children"), *_FI)
def ins_scatter_rc(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    r, p = stats.pearsonr(dff["risk_score"], dff["casualties"])
    sig = "statistically significant" if p < 0.05 else "not statistically significant"
    return (f"Pearson r = {r:.3f} (p = {p:.4f}) for {len(dff):,} records. "
            f"The relationship is {sig} at α = 0.05. "
            f"Correlation does not imply that risk score causes higher casualties.")


@callback(Output("chart-scatter-veh-cas","figure"), *_FI)
def chart_scatter_vc(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return _empty_fig()
    s = dff.sample(min(2000, len(dff)), random_state=42)
    r, p = stats.pearsonr(s["vehicles_involved"], s["casualties"])
    fig = px.scatter(s, x="vehicles_involved", y="casualties",
                     color="accident_severity", color_discrete_map=SEV_COLORS,
                     opacity=0.55,
                     labels={"vehicles_involved":"Vehicles Involved","casualties":"Casualties",
                              "accident_severity":"Severity"},
                     height=440, template=TMPL,
                     trendline="ols", trendline_scope="overall",
                     trendline_color_override="#334155")
    fig.update_layout(legend_title_text="Severity", margin=dict(r=10,t=30,l=10,b=10),
                      title=f"Vehicles Involved vs Casualties  (Pearson r = {r:.3f})")
    return fig

@callback(Output("insight-scatter-veh-cas","children"), *_FI)
def ins_scatter_vc(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty: return "No data."
    r, p = stats.pearsonr(dff["vehicles_involved"], dff["casualties"])
    return (f"Pearson r = {r:.3f} between vehicles involved and casualties "
            f"({len(dff):,} records, p = {p:.4f}). "
            f"More vehicles involved tends to associate with higher casualty counts, "
            f"though the relationship is not strictly linear.")


@callback(Output("chart-corr-bar","figure"),
          Input("corr-method","value"), *_FI)
def chart_corr_bar(method, state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    cols = [c for c in _valid_num if c in dff.columns]
    if dff.empty or "risk_score" not in cols or len(cols) < 2: return _empty_fig()
    corr = dff[cols].corr(method=method)["risk_score"].drop("risk_score").sort_values()
    colors = [PALETTE["teal"] if v > 0 else "#e74c3c" for v in corr.values]
    fig = go.Figure(go.Bar(x=corr.values, y=corr.index,
                           orientation="h", marker_color=colors,
                           text=[f"{v:.3f}" for v in corr.values],
                           textposition="outside",
                           hovertemplate="%{y}: r = %{x:.4f}<extra></extra>"))
    fig.update_layout(title=f"{method.title()} Correlation with Risk Score",
                      xaxis=dict(title="Correlation Coefficient", range=[-1,1]),
                      yaxis_title="", height=420, template=TMPL,
                      margin=dict(r=50,t=40,l=10,b=20))
    fig.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
    return fig

@callback(Output("insight-corr-bar","children"),
          Input("corr-method","value"), *_FI)
def ins_corr_bar(method, state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    cols = [c for c in _valid_num if c in dff.columns]
    if dff.empty or "risk_score" not in cols or len(cols) < 2: return "No data."
    corr = dff[cols].corr(method=method)["risk_score"].drop("risk_score")
    top = corr.abs().idxmax(); top_r = corr[top]
    return (f"{method.title()} correlations with Risk Score for {len(dff):,} records. "
            f"Strongest correlate: '{top}' (r = {top_r:.3f}). "
            f"Teal bars = positive correlation, red = negative. "
            f"Correlation magnitude does not establish causal direction.")


# ============================================================================
# TAB 5 — KEY FINDINGS (reactive)
# ============================================================================

@callback(Output("findings-content","children"), *_FI)
def update_findings(state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    if dff.empty:
        return html.P("No data for the current filter selection.", style=INSIGHT_TEXT)

    n = len(dff)
    total_cas = int(dff["casualties"].sum())
    cause_top  = dff.groupby("cause", observed=True).size().idxmax()
    cause_n    = int(dff.groupby("cause", observed=True).size().max())
    city_top   = dff.groupby("city", observed=True).size().idxmax()
    city_n     = int(dff.groupby("city", observed=True).size().max())
    sev_top    = dff.groupby("accident_severity", observed=True).size().idxmax()
    sev_n      = int(dff.groupby("accident_severity", observed=True).size().max())
    fatal_pct  = (dff["accident_severity"].str.lower()=="fatal").mean()*100

    # Peak time
    hg = dff.groupby("hour").size(); pk_hr = int(hg.idxmax())
    dg = dff.groupby("day_of_week", observed=True).size(); pk_day = dg.idxmax()

    # Weather–fatal rates
    ws = dff.groupby(["weather","accident_severity"], observed=True).size().reset_index(name="count")
    ws["weather"] = ws["weather"].str.lower(); ws["accident_severity"] = ws["accident_severity"].str.lower()
    tots = ws.groupby("weather")["count"].sum()
    fatals_w = ws[ws["accident_severity"]=="fatal"].groupby("weather")["count"].sum()
    if not fatals_w.empty:
        rates = (fatals_w/tots*100).dropna().round(1)
        worst_wx = rates.idxmax(); worst_wx_r = float(rates[worst_wx])
    else:
        worst_wx = "N/A"; worst_wx_r = 0.0

    # Road–fatal
    rd = dff.groupby(["road_type","accident_severity"], observed=True).size().reset_index(name="count")
    rd["accident_severity"] = rd["accident_severity"].str.lower()
    fatals_r = rd[rd["accident_severity"]=="fatal"].groupby("road_type")["count"].sum()
    top_fatal_road = fatals_r.idxmax() if not fatals_r.empty else "N/A"
    top_fatal_road_n = int(fatals_r.max()) if not fatals_r.empty else 0

    # Correlation top pair
    cols = [c for c in _valid_num if c in dff.columns]
    corr_note = ""
    if len(cols) >= 2:
        corr = dff[cols].corr(method="pearson")
        mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
        vals = corr.where(mask).abs().stack()
        if not vals.empty:
            tp = vals.idxmax(); tr = corr.loc[tp[0], tp[1]]
            corr_note = f"{tp[0]} × {tp[1]} (r = {tr:.3f})"

    findings = [
        section_hdr("💡", "Key Findings — Based on Actual Dataset"),
        finding_card("📌", "Most Frequently Recorded Accident Cause",
                     f"'{cause_top.title()}' is recorded as the cause in {cause_n:,} accidents "
                     f"({cause_n/n*100:.1f}% of the current selection of {n:,} records). "
                     f"This reflects the most common cause label in the dataset — not necessarily the root cause."),
        finding_card("🏙️", "City with Highest Recorded Accident Count",
                     f"{city_top} records {city_n:,} accidents ({city_n/n*100:.1f}% of selection). "
                     f"Note: higher counts may reflect larger population, more road length, "
                     f"or better reporting — not necessarily more dangerous roads per kilometre."),
        finding_card("⚠️", "Most Common Accident Severity Class",
                     f"'{sev_top.title()}' is the most frequent severity class "
                     f"({sev_n:,} accidents, {sev_n/n*100:.1f}%). "
                     f"{fatal_pct:.1f}% of accidents in this selection are classified as fatal."),
        finding_card("⏰", "Peak Accident Time",
                     f"Accidents peak at {pk_hr:02d}:00 by hour and on {pk_day}s by day of week. "
                     f"This aligns with typical commuter traffic patterns in Indian urban areas."),
        finding_card("🌦️", "Weather & Severity Relationship",
                     f"'{worst_wx.title()}' has the highest fatal accident rate among weather conditions "
                     f"({worst_wx_r:.1f}% of accidents under that condition are fatal). "
                     f"Chi-Square test (whole dataset): χ² = {HT1['chi2']}, p = {HT1['p']:.6f} — "
                     f"{'statistically significant association detected.' if HT1['p'] < 0.05 else 'no significant association detected.'}",
                     style=FINDING_CARD),
        finding_card("🛣️", "Road Type & Severity Relationship",
                     f"'{top_fatal_road.title()}' roads have the highest fatal accident count "
                     f"({top_fatal_road_n:,} fatals). "
                     f"Chi-Square test (whole dataset): χ² = {HT2['chi2']}, p = {HT2['p']:.6f} — "
                     f"{'statistically significant association.' if HT2['p'] < 0.05 else 'no significant association.'}",
                     style=FINDING_CARD),
        finding_card("🔗", "Key Correlation Finding",
                     f"Strongest numerical correlation: {corr_note if corr_note else 'insufficient data'}. "
                     f"Peak-hour vs risk score (Mann-Whitney U, whole dataset): "
                     f"p = {HT3['p']:.6f} — "
                     f"{'significant difference in risk score distributions.' if HT3['p'] < 0.05 else 'no significant difference.'} "
                     f"Correlation does not imply causation.",
                     style=ALERT_CARD),
        html.Div([
            html.P(f"📊  Total Casualties: {total_cas:,}  •  Avg Casualties/Accident: "
                   f"{total_cas/n:.2f}  •  Records Analysed: {n:,}",
                   style={"fontSize": "13px", "fontWeight": "700", "color": PALETTE["navy"],
                          "margin": "0", "textAlign": "center"}),
        ], style={**CHART_CARD, "backgroundColor": "#f0f9ff",
                  "border": f"1px solid #bae6fd", "marginTop": "8px"}),
    ]
    return findings


# ============================================================================
# TAB 6 — STATISTICAL SUMMARY TABLE
# ============================================================================

def _build_summary(feat_type):
    rows = []
    if feat_type == "numerical":
        num_cols = ["risk_score","casualties","vehicles_involved",
                    "temperature","lanes","hour","is_weekend","is_peak_hour",
                    "traffic_signal","accident_id"]
        for col in num_cols:
            if col not in df.columns: continue
            s = df[col].dropna()
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            if col == "accident_id":
                rows.append({"Feature": col, "Count": len(s),
                             "Missing": int(df[col].isna().sum()),
                             "Note": f"Identifier — {s.nunique()} unique values",
                             "Mean":"—","Median":"—","Mode":"—","Std Dev":"—",
                             "Min":"—","Max":"—","Q1":"—","Q3":"—","IQR":"—","Skewness":"—"})
            else:
                rows.append({
                    "Feature": col,
                    "Count":    len(s),
                    "Missing":  int(df[col].isna().sum()),
                    "Mean":     round(float(s.mean()),3),
                    "Median":   round(float(s.median()),3),
                    "Mode":     round(float(s.mode().iloc[0]),3) if not s.mode().empty else "—",
                    "Std Dev":  round(float(s.std()),3),
                    "Min":      round(float(s.min()),3),
                    "Max":      round(float(s.max()),3),
                    "Q1":       round(q1,3),
                    "Q3":       round(q3,3),
                    "IQR":      round(q3-q1,3),
                    "Skewness": round(float(s.skew()),3),
                    "Note":     "",
                })
    elif feat_type == "categorical":
        cat_cols = ["city","state","day_of_week","road_type","weather",
                    "visibility","traffic_density","cause","accident_severity","time_of_day"]
        for col in cat_cols:
            if col not in df.columns: continue
            s = df[col].dropna()
            vc = s.value_counts()
            mode_val = vc.index[0] if not vc.empty else "—"
            mode_n   = int(vc.iloc[0]) if not vc.empty else 0
            rows.append({
                "Feature":          col,
                "Count":            len(s),
                "Missing":          int(df[col].isna().sum()),
                "Unique Categories":s.nunique(),
                "Mode":             mode_val,
                "Mode Frequency":   mode_n,
                "Mode %":           round(mode_n/len(s)*100, 1) if len(s) else 0,
                "Top 3 Values":     ", ".join([f"{k} ({v})" for k,v in vc.head(3).items()]),
            })
    elif feat_type == "datetime":
        date_col = df["date"]
        rows.append({
            "Feature": "date",
            "Min Date": str(date_col.min().date()),
            "Max Date": str(date_col.max().date()),
            "Total Obs.": len(date_col),
            "Missing": int(date_col.isna().sum()),
            "Date Range (days)": (date_col.max() - date_col.min()).days,
        })
        yr = df.groupby("year").size().reset_index(name="count")
        for _, r in yr.iterrows():
            rows.append({
                "Feature": f"Year {int(r['year'])}",
                "Min Date": "—", "Max Date": "—",
                "Total Obs.": int(r["count"]), "Missing": 0,
                "Date Range (days)": "—",
            })
        mth = df.groupby("month").size().reset_index(name="count")
        for _, r in mth.iterrows():
            rows.append({
                "Feature": f"Month {MONTH_NAMES.get(int(r['month']),r['month'])}",
                "Min Date":"—","Max Date":"—",
                "Total Obs.": int(r["count"]),"Missing":0,"Date Range (days)":"—",
            })
        for col in ["hour","day_of_week","time_of_day"]:
            if col not in df.columns: continue
            rows.append({
                "Feature": col,
                "Min Date":"—","Max Date":"—",
                "Total Obs.": int(df[col].notna().sum()),
                "Missing": int(df[col].isna().sum()),
                "Date Range (days)": "—",
            })
    return rows


@callback(Output("summary-table-container","children"),
          Input("summary-type","value"))
def update_summary_table(feat_type):
    rows = _build_summary(feat_type)
    if not rows: return html.P("No data.")
    cols = list(rows[0].keys())
    tbl = dash_table.DataTable(
        id="summary-datatable",
        columns=[{"name": c, "id": c} for c in cols],
        data=rows,
        filter_action="native",
        sort_action="native",
        page_action="native",
        page_size=15,
        export_format="csv",
        style_header={"backgroundColor": PALETTE["navy"], "color": "#fff",
                       "fontWeight": "700", "fontSize": "12px"},
        style_cell={"textAlign": "left", "padding": "8px 12px",
                     "fontSize": "12px", "fontFamily": "inherit",
                     "maxWidth": "200px", "overflow": "hidden",
                     "textOverflow": "ellipsis"},
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": "#f8fafc"},
        ],
        style_table={"overflowX": "auto", "width": "100%"},
        tooltip_data=[{c: {"value": str(r.get(c,"")), "type": "markdown"}
                       for c in cols} for r in rows],
        tooltip_duration=None,
    )
    return html.Div([tbl], style=CHART_CARD)


@callback(Output("download-summary","data"),
          Input("btn-export-summary","n_clicks"),
          State("summary-type","value"),
          prevent_initial_call=True)
def export_summary(_, feat_type):
    rows = _build_summary(feat_type)
    df_exp = pd.DataFrame(rows)
    return dcc.send_data_frame(df_exp.to_csv, f"summary_{feat_type}.csv", index=False)


# ============================================================================
# DOWNLOAD CALLBACK
# ============================================================================

@callback(Output("download-data","data"),
          Input("btn-download","n_clicks"),
          State("dd-state","value"), State("dd-city","value"),
          State("dd-severity","value"), State("dd-cause","value"),
          State("dd-road","value"), State("dd-weather","value"),
          State("date-range","start_date"), State("date-range","end_date"),
          prevent_initial_call=True)
def download_csv(_, state, city, severity, cause, road, weather, start, end):
    dff = apply_filters(state, city, severity, cause, road, weather, start, end)
    return dcc.send_data_frame(dff.to_csv, "accident_filtered.csv", index=False)


# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    print("=" * 55)
    print("  Accident Pattern Analysis Dashboard")
    print("  Open: http://127.0.0.1:8050")
    print("=" * 55)
    app.run(debug=False, host="127.0.0.1", port=8050)
