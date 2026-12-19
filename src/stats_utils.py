"""
stats_utils.py
Reusable statistical helper functions for Accident Pattern Analysis.
"""

import pandas as pd
import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Descriptive helpers
# ---------------------------------------------------------------------------

def summary_stats(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Return mean, median, std, min, max, skew, kurtosis for given columns."""
    result = df[columns].agg(["mean", "median", "std", "min", "max", "skew"])
    result.loc["kurtosis"] = df[columns].kurtosis()
    return result.round(4)


def value_counts_pct(series: pd.Series) -> pd.DataFrame:
    """Return value counts with percentage for a categorical series."""
    vc = series.value_counts()
    pct = (series.value_counts(normalize=True) * 100).round(2)
    return pd.DataFrame({"count": vc, "pct": pct})


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------

def chi_square_test(df: pd.DataFrame, col1: str, col2: str) -> dict:
    """
    Perform a Chi-Square test of independence between two categorical columns.
    Returns chi2, p-value, degrees of freedom, and the contingency table.
    """
    ct = pd.crosstab(df[col1], df[col2])
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    return {
        "chi2": round(chi2, 4),
        "p_value": round(p, 6),
        "dof": dof,
        "contingency_table": ct,
        "expected": pd.DataFrame(
            expected, index=ct.index, columns=ct.columns
        ).round(2),
    }


def one_way_anova(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
    """
    Perform one-way ANOVA across groups defined by group_col.
    Returns F-statistic and p-value.
    """
    groups = [group[value_col].dropna().values for _, group in df.groupby(group_col)]
    f_stat, p_value = stats.f_oneway(*groups)
    return {"F_statistic": round(f_stat, 4), "p_value": round(p_value, 6)}


def mann_whitney_test(df: pd.DataFrame, value_col: str, group_col: str,
                      group_a, group_b) -> dict:
    """
    Perform Mann-Whitney U test between two groups in group_col.
    """
    a = df[df[group_col] == group_a][value_col].dropna()
    b = df[df[group_col] == group_b][value_col].dropna()
    u_stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "U_statistic": round(u_stat, 4),
        "p_value": round(p_value, 6),
        f"n_{group_a}": len(a),
        f"n_{group_b}": len(b),
    }


def kruskal_wallis_test(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
    """
    Perform Kruskal-Wallis H test across all groups in group_col.
    """
    groups = [group[value_col].dropna().values for _, group in df.groupby(group_col)]
    h_stat, p_value = stats.kruskal(*groups)
    return {"H_statistic": round(h_stat, 4), "p_value": round(p_value, 6)}


def pearson_spearman_correlation(df: pd.DataFrame, col_x: str, col_y: str) -> dict:
    """
    Compute both Pearson and Spearman correlation between two numerical columns.
    """
    x = df[col_x].dropna()
    y = df[col_y].dropna()
    common = df[[col_x, col_y]].dropna()
    r_p, p_p = stats.pearsonr(common[col_x], common[col_y])
    r_s, p_s = stats.spearmanr(common[col_x], common[col_y])
    return {
        "pearson_r": round(r_p, 4),
        "pearson_p": round(p_p, 6),
        "spearman_r": round(r_s, 4),
        "spearman_p": round(p_s, 6),
        "n": len(common),
    }
