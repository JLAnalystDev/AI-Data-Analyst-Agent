from __future__ import annotations

from typing import Any, Dict, Tuple

import pandas as pd

from analyzer.statistics import is_identifier_like_name

DTYPE_OPTIONS = ["Keep as-is", "Text", "Whole number", "Decimal number", "Date", "Category"]

_DATE_NAME_HINTS = ("date", "time", "_at", "timestamp")

# Once a column is flagged as code/identifier-like (Postal Code, Zip, ...), pick Text vs
# Category by how many distinct values repeat: a handful of postal codes shared across
# many rows behaves like a category; a column where almost every value is unique behaves
# like free-form text, and Category would just be a memory-inefficient copy of it.
_CODE_COLUMN_TEXT_UNIQUENESS_THRESHOLD = 0.9


def suggest_dtype(column_name: str, series: pd.Series) -> str:
    """Suggest a dtype option without risking data loss."""
    non_null = series.dropna()
    if non_null.empty:
        return "Keep as-is"

    lowered = column_name.lower()
    looks_like_code = is_identifier_like_name(column_name)

    if any(hint in lowered for hint in _DATE_NAME_HINTS) and pd.api.types.is_string_dtype(series):
        sample = non_null.head(50)
        parsed = pd.to_datetime(sample, errors="coerce", dayfirst=True)
        if parsed.notna().mean() > 0.9:
            return "Date"

    if pd.api.types.is_float_dtype(series):
        if looks_like_code:
            # A code/identifier (Postal Code, Zip...) isn't meant for arithmetic, even
            # though it happens to be stored as a number — don't suggest a numeric type.
            if non_null.nunique() / len(non_null) >= _CODE_COLUMN_TEXT_UNIQUENESS_THRESHOLD:
                return "Text"
            return "Category"
        if (non_null % 1 == 0).all():
            return "Whole number"
        return "Keep as-is"

    if pd.api.types.is_string_dtype(series):
        if looks_like_code:
            # Already text — leave it as text/category rather than coercing a code into a
            # numeric dtype just because it happens to parse (would also drop leading zeros).
            if non_null.nunique() <= min(50, 0.2 * len(non_null)):
                return "Category"
            return "Keep as-is"

        numeric_sample = pd.to_numeric(non_null.head(200), errors="coerce")
        if numeric_sample.notna().mean() > 0.95:
            if (numeric_sample.dropna() % 1 == 0).all():
                return "Whole number"
            return "Decimal number"

        if non_null.nunique() <= min(50, 0.2 * len(non_null)):
            return "Category"

    return "Keep as-is"


def _clean_string_value(value: Any) -> Any:
    """Render a float that's actually a whole number without the trailing '.0'
    (e.g. a postal code loaded as float64: 90210.0 -> '90210'), leaving anything
    else (including NaN) untouched."""
    if pd.isna(value):
        return value
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def apply_dtype_change(series: pd.Series, target: str) -> Tuple[pd.Series, str]:
    """Convert a series, returning the original series and a note on failure."""
    if target == "Keep as-is":
        return series, ""

    try:
        if target == "Text":
            if pd.api.types.is_float_dtype(series):
                return series.map(_clean_string_value), ""
            return series.astype(str), ""

        if target == "Whole number":
            converted = pd.to_numeric(series, errors="coerce")
            if converted.isna().sum() > series.isna().sum():
                bad = converted.isna().sum() - series.isna().sum()
                return series, f"Skipped: {bad} value(s) aren't numeric."
            return converted.astype("Int64"), ""

        if target == "Decimal number":
            converted = pd.to_numeric(series, errors="coerce")
            if converted.isna().sum() > series.isna().sum():
                bad = converted.isna().sum() - series.isna().sum()
                return series, f"Skipped: {bad} value(s) aren't numeric."
            return converted, ""

        if target == "Date":
            converted = pd.to_datetime(series, errors="coerce", dayfirst=True)
            if converted.isna().sum() > series.isna().sum():
                bad = converted.isna().sum() - series.isna().sum()
                return series, f"Skipped: {bad} value(s) don't look like dates."
            return converted, ""

        if target == "Category":
            if pd.api.types.is_float_dtype(series):
                return series.map(_clean_string_value).astype("category"), ""
            return series.astype("category"), ""

    except Exception as exc:  # pragma: no cover - defensive
        return series, f"Skipped: {exc}"

    return series, ""


def apply_dtype_changes(df: pd.DataFrame, changes: Dict[str, str]) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Apply dtype changes and return the updated frame plus skipped-change notes."""
    result = df.copy()
    notes: Dict[str, str] = {}
    for column, target in changes.items():
        if column not in result.columns or target == "Keep as-is":
            continue
        new_series, note = apply_dtype_change(result[column], target)
        result[column] = new_series
        if note:
            notes[column] = note
    return result, notes
