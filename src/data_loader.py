"""
data_loader.py
Loads, validates, cleans, and feature-engineers the Accident_pattern.csv dataset.

Usage
-----
    from src.data_loader import load_raw, load_clean

    df_raw   = load_raw()    # original data with parsed dates
    df_clean = load_clean()  # cleaned + feature-engineered data
"""

import os
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_PATH = os.path.join(ROOT_DIR, "Accident_pattern.csv")
CLEAN_PATH = os.path.join(ROOT_DIR, "outputs", "clean_data.csv")


# ---------------------------------------------------------------------------
# Column dtype specifications
# ---------------------------------------------------------------------------

DTYPE_MAP = {
    "accident_id": "Int64",
    "city": "category",
    "state": "category",
    "latitude": "float64",
    "longitude": "float64",
    "hour": "Int8",
    "day_of_week": "category",
    "is_weekend": "Int8",
    "road_type": "category",
    "lanes": "Int8",
    "traffic_signal": "Int8",
    "weather": "category",
    "visibility": "category",
    "temperature": "float64",
    "traffic_density": "category",
    "cause": "category",
    "accident_severity": "category",
    "vehicles_involved": "Int8",
    "casualties": "Int8",
    "is_peak_hour": "Int8",
    "risk_score": "float64",
}


# ---------------------------------------------------------------------------
# Severity ordinal mapping
# ---------------------------------------------------------------------------

SEVERITY_ORDER = {"minor": 1, "major": 2, "fatal": 3}

TIME_BUCKETS = [
    (range(0, 6),   "Night"),
    (range(6, 12),  "Morning"),
    (range(12, 18), "Afternoon"),
    (range(18, 24), "Evening"),
]


def _assign_time_of_day(hour: int) -> str:
    for r, label in TIME_BUCKETS:
        if hour in r:
            return label
    return "Unknown"


# ---------------------------------------------------------------------------
# Load raw
# ---------------------------------------------------------------------------

def load_raw() -> pd.DataFrame:
    """
    Load Accident_pattern.csv with correct dtypes and parse the date column.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with parsed `date` column and derived
        `month`, `year`, `quarter`, `month_name` columns.
    """
    df = pd.read_csv(RAW_PATH, dtype={"time": str})

    # Parse date
    df["date"] = pd.to_datetime(df["date"], dayfirst=False, errors="coerce")

    # Apply dtype map (skip 'date' and 'time' — handled separately)
    for col, dtype in DTYPE_MAP.items():
        if col in df.columns:
            try:
                df[col] = df[col].astype(dtype)
            except (ValueError, TypeError):
                pass  # leave as-is if conversion fails

    # Derive time features
    df["month"] = df["date"].dt.month.astype("Int8")
    df["year"] = df["date"].dt.year.astype("Int16")
    df["quarter"] = df["date"].dt.quarter.astype("Int8")
    df["month_name"] = df["date"].dt.strftime("%b")

    return df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(df: pd.DataFrame) -> None:
    """Print a validation report: dtypes, null counts, and basic stats."""
    print("=" * 60)
    print("DATASET VALIDATION REPORT")
    print("=" * 60)
    print(f"Shape : {df.shape[0]:,} rows × {df.shape[1]} columns\n")

    null_counts = df.isnull().sum()
    null_counts = null_counts[null_counts > 0]
    if null_counts.empty:
        print("✅  No null values detected.\n")
    else:
        print("⚠️  Null values found:")
        print(null_counts.to_string())
        print()

    dup_ids = df.duplicated(subset=["accident_id"]).sum()
    print(f"Duplicate accident_id rows : {dup_ids:,}")

    print("\nColumn dtypes:")
    print(df.dtypes.to_string())
    print("=" * 60)


# ---------------------------------------------------------------------------
# Clean + Feature-engineer
# ---------------------------------------------------------------------------

def load_clean(save: bool = True) -> pd.DataFrame:
    """
    Return a cleaned, feature-engineered dataframe.

    New columns added
    -----------------
    time_of_day   : Night / Morning / Afternoon / Evening
    severity_score: 1=minor, 2=major, 3=fatal
    casualty_rate : casualties / vehicles_involved  (NaN if vehicles_involved == 0)

    Parameters
    ----------
    save : bool
        If True, saves the clean dataframe to outputs/clean_data.csv.

    Returns
    -------
    pd.DataFrame
    """
    df = load_raw()
    n_before = len(df)

    # 1. Drop duplicate accident_id rows (keep first)
    df = df.drop_duplicates(subset=["accident_id"], keep="first")

    # 2. Drop rows where latitude or longitude is null (unusable for spatial analysis)
    df = df.dropna(subset=["latitude", "longitude"])

    # 3. Fill numeric nulls with median
    for col in ["temperature", "risk_score"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # 4. Fill categorical nulls with mode
    for col in ["weather", "road_type", "cause", "visibility", "traffic_density"]:
        if col in df.columns:
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val[0])

    n_after = len(df)
    print(f"Rows before cleaning : {n_before:,}")
    print(f"Rows after  cleaning : {n_after:,}")
    print(f"Rows removed         : {n_before - n_after:,}")

    # 5. Feature engineering
    df["time_of_day"] = df["hour"].apply(
        lambda h: _assign_time_of_day(int(h)) if pd.notna(h) else "Unknown"
    ).astype("category")

    df["severity_score"] = (
        df["accident_severity"]
        .str.lower()
        .map(SEVERITY_ORDER)
        .astype("Int8")
    )

    df["casualty_rate"] = (
        df["casualties"].astype("float64")
        / df["vehicles_involved"].astype("float64").replace(0.0, np.nan)
    ).round(4)

    # 6. Save
    if save:
        os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
        df.to_csv(CLEAN_PATH, index=False)
        print(f"\nClean data saved to: {CLEAN_PATH}")

    return df


# ---------------------------------------------------------------------------
# Quick self-test when run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df_raw = load_raw()
    validate(df_raw)
    df_clean = load_clean(save=True)
    print("\nFeature engineering sample:")
    print(df_clean[["accident_id", "time_of_day", "severity_score", "casualty_rate"]].head(10))
