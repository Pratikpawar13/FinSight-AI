"""Reusable cleaning, hashing, date standardization, and deduplication utilities."""

import hashlib
from typing import Iterable

import pandas as pd


def compute_row_hash(df: pd.DataFrame, columns: Iterable[str]) -> pd.Series:
    """Compute deterministic SHA-256 hash per row over specified columns for deduplication."""
    cols = list(columns)
    joined = (
        df[cols]
        .fillna("")
        .astype(str)
        .agg("|".join, axis=1)
    )
    return joined.map(lambda val: hashlib.sha256(val.encode("utf-8")).hexdigest())


def deduplicate_dataframe(
    df: pd.DataFrame,
    subset: list[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Drop duplicate rows keeping the first occurrence; return (deduped_df, dup_count)."""
    before = len(df)
    deduped = df.drop_duplicates(subset=subset, keep="first").copy()
    dup_count = before - len(deduped)
    return deduped, dup_count


def parse_date_column(series: pd.Series, fmt: str | None = None) -> pd.Series:
    """Parse date/datetime strings safely to python datetime.date objects (NaT -> None)."""
    parsed = pd.to_datetime(series, format=fmt, errors="coerce")
    return parsed.dt.date


def parse_percentage_or_float(series: pd.Series) -> pd.Series:
    """Convert numeric or percentage strings (e.g., '13.56%') into floats."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.strip().str.rstrip("%")
    return pd.to_numeric(cleaned, errors="coerce")


def parse_emp_length_years(series: pd.Series) -> pd.Series:
    """Parse LendingClub employment length strings ('< 1 year', '10+ years') to numeric years."""
    s = series.astype(str).str.strip()
    s = s.replace({"< 1 year": "0", "10+ years": "10", "nan": None, "None": None, "": None})
    extracted = s.str.extract(r"(\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def parse_term_months(series: pd.Series) -> pd.Series:
    """Parse loan term strings like ' 36 months' into integer months."""
    extracted = series.astype(str).str.extract(r"(\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")
