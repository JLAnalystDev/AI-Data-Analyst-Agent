from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def check_duplicates(df: pd.DataFrame, unique_key_threshold: float = 0.98) -> Dict[str, Any]:
    """Classify identifier repetition and return only genuine duplicate issues."""
    n_rows = len(df)
    report: Dict[str, Any] = {
        "row_duplicates": {"count": int(df.duplicated().sum())},
        "identifier_columns": {},
        "flagged_issues": [],
    }

    if report["row_duplicates"]["count"] > 0:
        report["flagged_issues"].append(
            f"{report['row_duplicates']['count']} exact duplicate rows found."
        )

    id_like_columns = [column for column in df.columns if "id" in column.lower()]
    for column in id_like_columns:
        unique_values = int(df[column].nunique(dropna=True))
        ratio = (unique_values / n_rows) if n_rows else 0.0
        duplicate_count = n_rows - unique_values

        if ratio >= unique_key_threshold:
            classification = "unique_key"
            note = "Appears to be a one-value-per-row identifier."
            if duplicate_count > 0:
                report["flagged_issues"].append(
                    f"'{column}' looks like it should be a unique identifier "
                    f"but has {duplicate_count} duplicate value(s) — worth checking."
                )
        else:
            classification = "expected_repeats"
            label = column.replace("ID", "").replace("Id", "").strip(" _-") or "record"
            note = (
                f"{unique_values:,} unique values across {n_rows:,} rows — normal "
                f"if a single {label.lower()} can span multiple rows "
                "(e.g. multi-item orders, repeat customers)."
            )

        report["identifier_columns"][column] = {
            "unique_values": unique_values,
            "total_rows": n_rows,
            "classification": classification,
            "note": note,
        }

    return report


def generate_duplicate_quality_checks(
    df: pd.DataFrame, unique_key_threshold: float = 0.98
) -> List[Dict[str, Any]]:
    """Return UI-ready warnings for exact rows and unique-key violations only."""
    report = check_duplicates(df, unique_key_threshold=unique_key_threshold)
    checks: List[Dict[str, Any]] = []

    row_duplicate_count = report["row_duplicates"]["count"]
    if row_duplicate_count > 0:
        checks.append(
            {
                "type": "duplicate_rows",
                "message": f"{row_duplicate_count} exact duplicate rows were found in the dataset.",
            }
        )

    for column, info in report["identifier_columns"].items():
        if info["classification"] != "unique_key":
            continue

        duplicate_count = info["total_rows"] - info["unique_values"]
        if duplicate_count > 0:
            checks.append(
                {
                    "type": "duplicate_ids",
                    "message": (
                        f"'{column}' is expected to be a unique identifier "
                        f"but has {duplicate_count} duplicate value(s)."
                    ),
                }
            )

    return checks


def run_quality_checks(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Return a list of data quality issues for a DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("run_quality_checks expects a pandas DataFrame")

    from .profiler import analyze_missing_values

    issues: List[Dict[str, Any]] = []

    missing_by_col = df.isna().sum().to_dict()
    if sum(missing_by_col.values()) > 0:
        missing_analysis = analyze_missing_values(df, missing_by_col)
        structural = missing_analysis["structural"]
        unexplained = missing_analysis["unexplained"]

        message_parts = []
        if structural:
            message_parts.append(
                "; ".join(info["explanation"] for info in structural.values())
            )
        if unexplained:
            cols = ", ".join(
                f"{col} ({info['missing_count']} rows, {info['missing_pct']}%)"
                for col, info in unexplained.items()
            )
            message_parts.append(f"Unexplained missing values in: {cols}.")

        issues.append(
            {
                "type": "missing_values",
                "message": " ".join(message_parts) if message_parts else "Missing values were detected in the dataset.",
                "details": {
                    "structural": structural,
                    "unexplained": unexplained,
                },
            }
        )

    duplicate_report = check_duplicates(df)
    duplicate_checks = generate_duplicate_quality_checks(df)
    if duplicate_checks:
        issues.extend(duplicate_checks)
        issues[-1]["details"] = {
            "row_count": duplicate_report["row_duplicates"]["count"],
            "identifier_columns": duplicate_report["identifier_columns"],
            "flagged_issues": duplicate_report["flagged_issues"],
        }

    if df.columns.duplicated().any():
        issues.append(
            {
                "type": "duplicate_columns",
                "message": "Duplicate column names were found.",
                "details": {"duplicate_columns": list(df.columns[df.columns.duplicated()])},
            }
        )

    return issues


def missingness_impact(
    df: pd.DataFrame,
    column: str,
    metric_col: str,
    aggregation: str = "mean",
) -> Dict[str, Any]:
    """Compare a metric for the records affected by a column's missingness.

    This is the deterministic comparison behind "does this missing field affect
    the KPI": it splits rows into those where ``column`` is missing and those
    where it is present, then compares the aggregated metric for each group.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' is not available.")
    if metric_col not in df.columns:
        raise ValueError(f"Metric column '{metric_col}' is not available.")
    if aggregation not in {"mean", "sum", "median", "min", "max"}:
        raise ValueError(f"Unsupported aggregation '{aggregation}'.")

    is_missing = df[column].isna()
    affected = df.loc[is_missing, metric_col].dropna()
    present = df.loc[~is_missing, metric_col].dropna()

    def _aggregate(series: pd.Series):
        if series.empty:
            return None
        return float(getattr(series, aggregation)())

    affected_value = _aggregate(affected)
    present_value = _aggregate(present)
    difference = (
        affected_value - present_value
        if affected_value is not None and present_value is not None
        else None
    )
    difference_pct = (
        (difference / present_value * 100)
        if difference is not None and present_value not in (None, 0)
        else None
    )

    return {
        "column": column,
        "metric": metric_col,
        "aggregation": aggregation,
        "affected_rows": int(is_missing.sum()),
        "present_rows": int((~is_missing).sum()),
        "affected_value": affected_value,
        "present_value": present_value,
        "difference": difference,
        "difference_pct": difference_pct,
    }