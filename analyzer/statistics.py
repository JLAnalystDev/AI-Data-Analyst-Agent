from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd

# Column-name tokens that signal "this number is an identifier/code, not a quantity" —
# e.g. Row ID, Customer ID, Postal Code, Zip. Stats like mean/median are meaningless for these.
_ID_LIKE_TOKENS = {"id", "zip", "zipcode", "postcode", "postal"}

# A column where almost every value is unique (e.g. a sequential row number) behaves like
# an identifier even without an obvious name — this catches those too. Restricted to
# whole-number columns with enough rows to trust the ratio (small samples of ordinary
# continuous data are often "all unique" purely by chance).
_UNIQUENESS_ID_THRESHOLD = 0.98
_MIN_ROWS_FOR_UNIQUENESS_CHECK = 30


def is_identifier_like_name(column_name: str) -> bool:
    """Name-based check: does this column look like an identifier/code by name alone
    (Row ID, Customer ID, Postal Code, Zip...)? Public so other modules — e.g. dtype
    suggestions in cleaner.py — can use the same rule instead of re-guessing it.
    """
    tokens = re.split(r"[^a-zA-Z0-9]+", column_name.lower())
    return any(token in _ID_LIKE_TOKENS for token in tokens if token)


def _looks_like_identifier(column_name: str, series: pd.Series) -> bool:
    if is_identifier_like_name(column_name):
        return True
    if len(series) < _MIN_ROWS_FOR_UNIQUENESS_CHECK:
        return False
    is_whole_numbers = ((series % 1) == 0).all()
    if is_whole_numbers and series.nunique() / len(series) >= _UNIQUENESS_ID_THRESHOLD:
        return True
    return False


def _decimal_places(*magnitudes: float) -> int:
    """Pick one decimal precision for a column, based on its typical value size,
    so every number quoted about that column in the narrative matches."""
    reference = next((abs(m) for m in magnitudes if m), 0.0)
    if reference >= 100:
        return 0
    if reference >= 1:
        return 1
    return 2


def _fmt(n: float, decimals: int) -> str:
    """Format a number for narrative text: fixed decimals, thousands separators."""
    if n != n:  # NaN
        return "n/a"
    return f"{n:,.{decimals}f}"


def _plain_english_summary(
    count: int,
    mean: float,
    median: float,
    std: float,
    minimum: float,
    q25: float,
    q75: float,
    maximum: float,
    pct_negative: float,
) -> str:
    """Translate raw descriptive stats into a one-line, non-technical explanation."""
    decimals = _decimal_places(median, mean, q75)
    fmt = lambda n: _fmt(n, decimals)  # noqa: E731

    parts: List[str] = [f"Half of the {count:,} values are under {fmt(median)}, and half are above."]

    if q75 > q25:
        parts.append(f"The middle 50% falls between {fmt(q25)} and {fmt(q75)}.")

    if pct_negative >= 0.5:
        parts.append(f"About {pct_negative:.0f}% of values are negative.")

    if mean != 0 and std / abs(mean) > 1.2:
        parts.append("Values are spread out widely, so a handful of large outliers are likely pulling the average up.")

    iqr = q75 - q25
    if iqr > 0 and (maximum - q75) > 3 * iqr:
        parts.append(f"The max ({fmt(maximum)}) is far above the typical range — worth a look for outliers.")

    return " ".join(parts)


def identify_id_like_columns(df: pd.DataFrame) -> List[str]:
    """Numeric columns that are identifiers/codes rather than quantities (Row ID, Postal
    Code, etc.) — flagged by name or by being almost entirely unique values."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("identify_id_like_columns expects a pandas DataFrame")

    numeric_df = df.select_dtypes(include="number")
    return [
        column
        for column in numeric_df.columns
        if _looks_like_identifier(column, numeric_df[column].dropna())
    ]


def build_stats_table(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Per-numeric-column stats (with percentiles) plus a plain-English one-liner, for display.

    Identifier-like columns (Row ID, Postal Code, ...) are excluded — see
    identify_id_like_columns() to list what was skipped and why.

    Unlike describe_numeric_columns(), this always returns one row per numeric column in a
    consistent shape, so it's safe to hand straight to a UI table.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("build_stats_table expects a pandas DataFrame")

    numeric_df = df.select_dtypes(include="number")
    id_like = set(identify_id_like_columns(df))
    rows: List[Dict[str, Any]] = []

    for column in numeric_df.columns:
        if column in id_like:
            continue

        series = numeric_df[column].dropna()
        if series.empty:
            continue

        count = int(series.count())
        mean = float(series.mean())
        std = float(series.std(ddof=1)) if count > 1 else 0.0
        minimum = float(series.min())
        maximum = float(series.max())
        q25 = float(series.quantile(0.25))
        median = float(series.quantile(0.50))
        q75 = float(series.quantile(0.75))
        pct_negative = float((series < 0).mean() * 100)

        rows.append(
            {
                "column": column,
                "count": count,
                "mean": mean,
                "median": median,
                "std": std,
                "min": minimum,
                "q25": q25,
                "q75": q75,
                "max": maximum,
                "pct_negative": pct_negative,
                "summary": _plain_english_summary(
                    count, mean, median, std, minimum, q25, q75, maximum, pct_negative
                ),
            }
        )

    return rows


def describe_numeric_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """Return summary statistics for the first numeric column or overall numeric frame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("describe_numeric_columns expects a pandas DataFrame")

    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return {}

    if len(numeric_df.columns) == 1:
        series = numeric_df.iloc[:, 0].dropna()
        return {
            "count": int(series.count()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if series.count() > 1 else 0.0,
            "min": float(series.min()),
            "max": float(series.max()),
        }

    return numeric_df.describe().to_dict()


def profit_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Return the requested profit breakdowns and numeric correlations."""
    metrics: Dict[str, Any] = {}
    required_profit_columns = {"Category", "Sub-Category", "Profit"}

    if required_profit_columns.issubset(df.columns) and pd.api.types.is_numeric_dtype(df["Profit"]):
        profit_by_category = df.groupby("Category")["Profit"].agg(["sum", "mean", "count"])
        profit_by_subcategory = df.groupby("Sub-Category")["Profit"].agg(["sum", "mean", "count"])
        metrics.update(
            {
                "profit_by_category": profit_by_category.to_dict(),
                "profit_by_subcategory": profit_by_subcategory.to_dict(),
                "negative_profit_pct": float((df["Profit"] < 0).mean() * 100),
                "negative_profit_by_category": df[df["Profit"] < 0].groupby("Category").size().to_dict(),
            }
        )

    correlation_columns = ["Sales", "Quantity", "Discount", "Profit", "Shipping Cost"]
    available_correlation_columns = [
        column
        for column in correlation_columns
        if column in df.columns and pd.api.types.is_numeric_dtype(df[column])
    ]
    if len(available_correlation_columns) >= 2:
        metrics["corr_matrix"] = df[available_correlation_columns].corr().to_dict()

    return metrics
