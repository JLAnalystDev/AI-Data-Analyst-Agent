from __future__ import annotations

import re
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


_SUGGESTED_FIXES = {
    "missing_values": (
        "Fill or impute the missing values, drop incomplete rows, "
        "or confirm the gaps are expected for those segments."
    ),
    "duplicate_rows": (
        "Remove exact duplicate rows (for example with drop_duplicates) "
        "after confirming which record is authoritative."
    ),
    "duplicate_ids": (
        "Investigate the identifier column for duplicate values and "
        "correct or deduplicate the source records."
    ),
    "duplicate_columns": (
        "Rename the duplicated column names so every field is uniquely addressable."
    ),
}
_DEFAULT_FIX = "Review the affected data and apply the appropriate cleaning step."


def _records_preview(frame: pd.DataFrame, limit: int = 100) -> List[Dict[str, Any]]:
    """Return up to ``limit`` rows as JSON-safe records for display."""
    if frame.empty:
        return []
    trimmed = frame.head(limit)
    data = trimmed.astype(object).where(pd.notna(trimmed), None)
    records = data.to_dict("records")
    for record in records:
        for key, value in record.items():
            if isinstance(value, str) and len(value) > 200:
                record[key] = value[:200] + "…"
    return records


def describe_issues(
    df: pd.DataFrame,
    issues: List[Dict[str, Any]],
    sample_limit: int = 100,
) -> List[Dict[str, Any]]:
    """Build display-ready detail for each detected issue.

    This only describes issues produced by :func:`run_quality_checks`; it does
    not run any additional detection. Each entry carries the affected columns,
    affected row count, a suggested fix, a missing-value breakdown where
    relevant, and a preview of up to ``sample_limit`` affected rows.
    """
    details: List[Dict[str, Any]] = []
    for issue in issues or []:
        issue_type = issue.get("type") or "unknown"
        message = issue.get("message") or ""
        extra = issue.get("details") or {}
        entry: Dict[str, Any] = {
            "type": issue_type,
            "affected_columns": [],
            "affected_rows": None,
            "suggested_fix": _SUGGESTED_FIXES.get(issue_type, _DEFAULT_FIX),
            "missing_breakdown": [],
            "sample": [],
        }

        if issue_type == "missing_values":
            breakdown = []
            for group in ("unexplained", "structural"):
                for col, info in (extra.get(group) or {}).items():
                    breakdown.append(
                        {
                            "column": col,
                            "missing_count": info.get("missing_count"),
                            "missing_pct": info.get("missing_pct"),
                            "explanation": info.get("explanation"),
                        }
                    )
            breakdown.sort(key=lambda item: -(item.get("missing_count") or 0))
            entry["missing_breakdown"] = breakdown
            columns = [item["column"] for item in breakdown]
            entry["affected_columns"] = columns
            if columns:
                mask = df[columns].isna().any(axis=1)
                entry["affected_rows"] = int(mask.sum())
                entry["sample"] = _records_preview(df.loc[mask], sample_limit)

        elif issue_type == "duplicate_rows":
            entry["affected_columns"] = [str(col) for col in df.columns]
            row_count = extra.get("row_count")
            entry["affected_rows"] = (
                int(row_count) if row_count is not None else int(df.duplicated().sum())
            )
            entry["sample"] = _records_preview(
                df.loc[df.duplicated(keep=False)], sample_limit
            )

        elif issue_type == "duplicate_ids":
            match = re.search(r"'([^']+)'", message)
            column = match.group(1) if match else None
            if column and column in df.columns:
                entry["affected_columns"] = [column]
                mask = df[column].duplicated(keep=False)
                entry["affected_rows"] = int(mask.sum())
                entry["sample"] = _records_preview(df.loc[mask], sample_limit)

        elif issue_type == "duplicate_columns":
            entry["affected_columns"] = [
                str(col) for col in (extra.get("duplicate_columns") or [])
            ]

        details.append(entry)

    return details


__all__ = [
    "check_duplicates",
    "describe_issues",
    "generate_duplicate_quality_checks",
    "missingness_impact",
    "run_quality_checks",
]