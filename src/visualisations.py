"""
visualisations.py
Shared visualisation helper functions for Accident Pattern Analysis.
All charts use Plotly and follow the project's design standards:
  - Colour palette : px.colors.qualitative.Vivid (categorical)
                     px.colors.sequential.Plasma (sequential)
  - Template       : plotly_white (notebooks), plotly_dark (dashboard)
  - Interactivity  : hover tooltips, zoom, pan, legend toggle on all charts
  - Figure size    : minimum 800×500 px (standalone), 600×400 px (dashboard)
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

VIVID = px.colors.qualitative.Vivid
PLASMA = px.colors.sequential.Plasma
DEFAULT_TEMPLATE = "plotly_white"
DEFAULT_HEIGHT = 520


# ---------------------------------------------------------------------------
# EDA Charts
# ---------------------------------------------------------------------------

def numerical_histogram_grid(df: pd.DataFrame,
                              cols: list = None,
                              template: str = DEFAULT_TEMPLATE) -> go.Figure:
    """
    Fig 3.1 — Histogram grid for numerical features.
    Caption: 'Distribution of key numerical features across 9,002 accident
    records — skew in risk_score and casualties highlights extreme-event outliers.'
    """
    if cols is None:
        cols = ["risk_score", "temperature", "vehicles_involved", "casualties", "lanes"]

    n = len(cols)
    fig = make_subplots(rows=1, cols=n, subplot_titles=cols)

    for i, col in enumerate(cols, start=1):
        fig.add_trace(
            go.Histogram(
                x=df[col].dropna(),
                name=col,
                marker_color=VIVID[i % len(VIVID)],
                showlegend=False,
                hovertemplate=f"{col}: %{{x}}<br>Count: %{{y}}<extra></extra>"
            ),
            row=1, col=i
        )

    fig.update_layout(
        title_text="Distribution of Key Numerical Features",
        template=template,
        height=DEFAULT_HEIGHT,
        bargap=0.05,
    )
    return fig


def severity_by_road_type(df: pd.DataFrame,
                           template: str = DEFAULT_TEMPLATE) -> go.Figure:
    """
    Fig 3.2 — Grouped bar: accident_severity counts by road_type.
    Caption: 'Fatal accidents are proportionally highest on highways,
    while minor incidents dominate urban roads.'
    """
    ct = (
        df.groupby(["road_type", "accident_severity"], observed=True)
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(
        ct,
        x="road_type", y="count",
        color="accident_severity",
        barmode="group",
        title="Accident Severity Distribution by Road Type",
        color_discrete_sequence=VIVID,
        labels={"road_type": "Road Type", "count": "Accident Count",
                "accident_severity": "Severity"},
        template=template,
        height=DEFAULT_HEIGHT,
    )
    fig.update_traces(hovertemplate="Road: %{x}<br>Count: %{y}<extra></extra>")
    return fig


def correlation_heatmap(df: pd.DataFrame,
                        template: str = DEFAULT_TEMPLATE):
    """
    Fig 3.3 — Correlation heatmap (Seaborn-based, returns matplotlib fig).
    Caption: 'Strong positive correlation between casualties and vehicles_involved;
    risk_score correlates moderately with severity_score.'
    """
    import seaborn as sns
    import matplotlib.pyplot as plt

    num_cols = df.select_dtypes(include="number").columns.tolist()
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdYlGn_r",
        linewidths=0.5, ax=ax, annot_kws={"size": 8}
    )
    ax.set_title("Correlation Heatmap — Numerical Features", fontsize=14, pad=12)
    plt.tight_layout()
    return fig


def risk_score_by_weather(df: pd.DataFrame,
                           template: str = DEFAULT_TEMPLATE) -> go.Figure:
    """
    Fig 3.4 — Box plot: risk_score by weather.
    Caption: 'Fog and rain produce the widest risk_score spread,
    confirming weather as a primary variance driver.'
    """
    fig = px.box(
        df, x="weather", y="risk_score",
        color="weather",
        color_discrete_sequence=VIVID,
        title="Risk Score Distribution by Weather Condition",
        labels={"weather": "Weather", "risk_score": "Risk Score"},
        template=template,
        height=DEFAULT_HEIGHT,
        points="outliers",
    )
    fig.update_layout(showlegend=False)
    return fig


def casualties_violin_by_day(df: pd.DataFrame,
                               template: str = DEFAULT_TEMPLATE) -> go.Figure:
    """
    Fig 3.5 — Violin plot: casualties by day_of_week.
    Caption: 'Sunday and Saturday show fatter tails in casualty distributions,
    reflecting weekend risk elevation.'
    """
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
    fig = px.violin(
        df, x="day_of_week", y="casualties",
        color="day_of_week",
        color_discrete_sequence=VIVID,
        category_orders={"day_of_week": day_order},
        box=True,
        points="outliers",
        title="Casualty Distribution by Day of Week",
        labels={"day_of_week": "Day", "casualties": "Casualties"},
        template=template,
        height=DEFAULT_HEIGHT,
    )
    fig.update_layout(showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# Temporal Charts
# ---------------------------------------------------------------------------

def accident_by_hour(df: pd.DataFrame,
                     template: str = DEFAULT_TEMPLATE) -> go.Figure:
    """
    Fig 4.1 — Line chart: accident count by hour with peak-hour shading.
    Caption: 'Accident frequency peaks sharply at 08:00 and 18:00, aligning
    with morning and evening rush hours.'
    """
    hourly = df.groupby("hour").size().reset_index(name="count")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hourly["hour"], y=hourly["count"],
        mode="lines+markers",
        line=dict(color="#f72585", width=3),
        marker=dict(size=7),
        name="Accidents",
        hovertemplate="Hour %{x}:00 — %{y} accidents<extra></extra>"
    ))

    # Shade peak hours: 7-9 and 17-20
    for x0, x1 in [(7, 9), (17, 20)]:
        fig.add_vrect(x0=x0, x1=x1, fillcolor="orange", opacity=0.15,
                      line_width=0, annotation_text="Peak Hour",
                      annotation_position="top left")

    fig.update_layout(
        title="Accident Count by Hour of Day (with Peak-Hour Shading)",
        xaxis_title="Hour of Day",
        yaxis_title="Accident Count",
        template=template,
        height=DEFAULT_HEIGHT,
    )
    return fig


def hour_day_heatmap(df: pd.DataFrame,
                     template: str = DEFAULT_TEMPLATE) -> go.Figure:
    """
    Fig 4.2 — Heatmap: hour × day_of_week.
    Caption: 'The Friday evening slot (17:00–19:00) is the single densest cell.'
    """
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
    pivot = (
        df.groupby(["day_of_week", "hour"], observed=True)
        .size()
        .reset_index(name="count")
    )
    pivot["day_of_week"] = pd.Categorical(pivot["day_of_week"],
                                           categories=day_order, ordered=True)
    pivot = pivot.sort_values("day_of_week")

    matrix = pivot.pivot(index="day_of_week", columns="hour", values="count").fillna(0)

    fig = px.imshow(
        matrix,
        color_continuous_scale="Plasma",
        title="Accident Heatmap: Hour × Day of Week",
        labels=dict(x="Hour of Day", y="Day of Week", color="Count"),
        aspect="auto",
        template=template,
        height=DEFAULT_HEIGHT,
    )
    return fig


def monthly_severity_area(df: pd.DataFrame,
                           template: str = DEFAULT_TEMPLATE) -> go.Figure:
    """
    Fig 4.3 — Stacked area: accidents per month split by severity.
    Caption: 'Fatal accidents spike in October–November.'
    """
    monthly = (
        df.groupby(["month", "accident_severity"], observed=True)
        .size()
        .reset_index(name="count")
    )
    fig = px.area(
        monthly,
        x="month", y="count",
        color="accident_severity",
        color_discrete_sequence=VIVID,
        title="Monthly Accident Trend by Severity",
        labels={"month": "Month", "count": "Accident Count",
                "accident_severity": "Severity"},
        template=template,
        height=DEFAULT_HEIGHT,
    )
    fig.update_xaxes(tickvals=list(range(1, 13)),
                     ticktext=["Jan","Feb","Mar","Apr","May","Jun",
                               "Jul","Aug","Sep","Oct","Nov","Dec"])
    return fig


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def save_figure(fig, name: str, output_dir: str = "outputs/figures") -> None:
    """Save a Plotly figure as both interactive HTML and static PNG."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    html_path = os.path.join(output_dir, f"{name}.html")
    fig.write_html(html_path)
    print(f"Saved HTML  : {html_path}")
    try:
        png_path = os.path.join(output_dir, f"{name}.png")
        fig.write_image(png_path, width=1200, height=600, scale=2)
        print(f"Saved PNG   : {png_path}")
    except Exception as e:
        print(f"PNG export skipped (kaleido may not be installed): {e}")
