from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

IQR_FENCE_MULTIPLIER = 1.5
ROBUST_Z_THRESHOLD = 3.5
ROLLING_WINDOW = 4
ROLLING_THRESHOLD = 3.0
SEASONAL_PERIOD = 12
SEASONAL_THRESHOLD = 3.0
MIN_ROWS = 4
MIN_ROLLING_POINTS = ROLLING_WINDOW * 2
MIN_SEASONAL_POINTS = SEASONAL_PERIOD * 2
MAX_ANOMALIES_DEFAULT = 50
MAX_ANOMALIES_LIMIT = 500

ALLOWED_METHODS = ("iqr", "robust_zscore", "rolling", "seasonal_residual")

METHOD_EXPLANATIONS: Dict[str, str] = {
    "iqr": (
        "Flags observations beyond the 1.5x interquartile-range fences. It is "
        "univariate and assumes no ordering; the interquartile range is derived "
        "from the full column."
    ),
    "robust_zscore": (
        "Flags observations whose median/MAD-based robust z-score exceeds 3.5. "
        "It is robust to extreme values by construction but can miss anomalies "
        "when the median absolute deviation collapses."
    ),
    "rolling": (
        "Flags observations that diverge from the mean of the preceding "
        "4 observations by more than 3 times the standard deviation of that "
        "trailing window. It requires ordered time data; the earliest "
        "observations use fewer preceding points."
    ),
    "seasonal_residual": (
        "Flags observations that deviate sharply from their same-month-across-years "
        "baseline (median) on a robust residual scale. It assumes monthly "
        "seasonality and requires at least two full years of data."
    ),
}

_METHOD_SKIP_REASONS = {
    "rolling": "requires an ordered date column",
    "seasonal_residual": "requires an ordered date column",
}


@dataclass
class AnomalyFinding:
    """A single deterministically flagged observation.

    ``is_anomaly`` is intentionally distinct from "this value is an error":
    an anomalous value may be entirely legitimate, and only records-level
    review can determine whether it is wrong.
    """

    column: str
    method: str
    row_index: Any
    position: int
    date: Optional[str]
    value: float
    expected: Optional[float]
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    deviation: float
    severity: str
    is_anomaly: bool = True
    explanation: str = ""
    limitations: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "method": self.method,
            "row_index": None if self.row_index is None else str(self.row_index),
            "position": int(self.position),
            "date": self.date,
            "value": round(float(self.value), 4),
            "expected": None if self.expected is None else round(float(self.expected), 4),
            "lower_bound": None if self.lower_bound is None else round(float(self.lower_bound), 4),
            "upper_bound": None if self.upper_bound is None else round(float(self.upper_bound), 4),
            "deviation": round(float(self.deviation), 4),
            "severity": self.severity,
            "is_anomaly": self.is_anomaly,
            "explanation": self.explanation,
            "limitations": list(self.limitations),
        }


def _severity(deviation: float, ceiling: float) -> str:
    return "high" if deviation >= ceiling else "moderate"


def _date_at(dates: Optional[pd.Series], position: int) -> Optional[str]:
    if dates is None:
        return None
    return dates.iloc[position].isoformat()


def _detect_date_col(df: pd.DataFrame) -> Optional[str]:
    for column in df.columns:
        dtype = df[column].dtype
        if isinstance(dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_dtype(dtype):
            return str(column)
    return None


def _id_like_column(column: str) -> bool:
    return "id" in str(column).lower()


def _select_numeric(df: pd.DataFrame, requested: Optional[List[str]]) -> List[str]:
    if requested is not None:
        requested = [str(column) for column in requested]
        unknown = [column for column in requested if column not in df.columns]
        non_numeric = [
            column
            for column in requested
            if column in df.columns and not pd.api.types.is_numeric_dtype(df[column])
        ]
        if unknown or non_numeric:
            raise ValueError(
                "Value columns must exist and be numeric: "
                + ", ".join(unknown + [f"{column} (not numeric)" for column in non_numeric])
            )
        return requested

    numeric_cols: List[str] = []
    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            continue
        if _id_like_column(column):
            continue
        if int(df[column].notna().sum()) < MIN_ROWS:
            continue
        numeric_cols.append(str(column))
    return numeric_cols


def _prepare(df: pd.DataFrame, column: str, date_col: Optional[str]):
    """Return a clean, numeric-ordered series and its aligned date series."""
    values = pd.to_numeric(df[column], errors="coerce")
    mask = values.notna()
    series = values[mask]
    dates: Optional[pd.Series] = None
    if date_col is not None:
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        dates = parsed[mask]
        keep = dates.notna()
        series = series[keep]
        dates = dates[keep]
        order = dates.argsort()
        series = series.iloc[order]
        dates = dates.iloc[order]
    return series, dates


def _scan_iqr(series: pd.Series, column: str, dates: Optional[pd.Series]) -> tuple:
    if len(series) < MIN_ROWS:
        return [], f"needs at least {MIN_ROWS} numeric values"
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    if not math.isfinite(iqr) or iqr <= 0:
        return [], "no usable spread (constant or duplicate quartiles)"
    lower = q1 - IQR_FENCE_MULTIPLIER * iqr
    upper = q3 + IQR_FENCE_MULTIPLIER * iqr
    median = float(series.median())
    findings: List[AnomalyFinding] = []
    for position, (idx, value) in enumerate(series.items()):
        value = float(value)
        if value < lower:
            side = "below"
            deviation = (lower - value) / iqr
            reference = lower
        elif value > upper:
            side = "above"
            deviation = (value - upper) / iqr
            reference = upper
        else:
            continue
        deviation = min(abs(deviation), 999.0)
        findings.append(
            AnomalyFinding(
                column=column,
                method="iqr",
                row_index=idx,
                position=position,
                date=_date_at(dates, position),
                value=value,
                expected=median,
                lower_bound=lower,
                upper_bound=upper,
                deviation=deviation,
                severity=_severity(deviation, 2.0),
                explanation=(
                    f"{column} has an extreme value of {value:,.2f} {side} the "
                    f"1.5x IQR fence ({reference:,.2f}); it sits {deviation:.1f} "
                    f"IQRs beyond the fence."
                ),
                limitations=["IQR is univariate and does not use ordering."],
            )
        )
    return findings, None


def _scan_robust_zscore(series: pd.Series, column: str, dates: Optional[pd.Series]) -> tuple:
    if len(series) < MIN_ROWS:
        return [], f"needs at least {MIN_ROWS} numeric values"
    median = float(series.median())
    mad = float((series - median).abs().median())
    if not math.isfinite(mad) or mad <= 0:
        return [], "median absolute deviation is zero; method not applicable"
    scale = 1.4826 * mad
    findings: List[AnomalyFinding] = []
    for position, (idx, value) in enumerate(series.items()):
        value = float(value)
        robust_z = abs(0.6745 * (value - median) / scale)
        if robust_z < ROBUST_Z_THRESHOLD:
            continue
        deviation = min(robust_z, 999.0)
        findings.append(
            AnomalyFinding(
                column=column,
                method="robust_zscore",
                row_index=idx,
                position=position,
                date=_date_at(dates, position),
                value=value,
                expected=median,
                lower_bound=median - ROBUST_Z_THRESHOLD * scale / 0.6745,
                upper_bound=median + ROBUST_Z_THRESHOLD * scale / 0.6745,
                deviation=deviation,
                severity=_severity(deviation, 5.0),
                explanation=(
                    f"{column} has a value of {value:,.2f} that sits "
                    f"{robust_z:.1f} robust z-scores from the median "
                    f"({median:,.2f})."
                ),
                limitations=[
                    "Robust z-score uses median absolute deviation; it can miss anomalies when spread collapses."
                ],
            )
        )
    return findings, None


def _scan_rolling(series: pd.Series, column: str, dates: Optional[pd.Series]) -> tuple:
    if dates is None:
        return [], _METHOD_SKIP_REASONS["rolling"]
    if len(series) < MIN_ROLLING_POINTS:
        return [], f"needs at least {MIN_ROLLING_POINTS} ordered observations"
    trailing_mean = series.rolling(ROLLING_WINDOW, min_periods=2).mean().shift(1)
    trailing_std = series.rolling(ROLLING_WINDOW, min_periods=2).std().shift(1)
    values = series.tolist()
    means = trailing_mean.tolist()
    stds = trailing_std.tolist()
    findings: List[AnomalyFinding] = []
    for position, ((idx, value), roll_mean, roll_std) in enumerate(zip(series.items(), means, stds)):
        if roll_mean is None or roll_std is None or roll_std != roll_std or roll_std <= 0:
            continue
        z = abs((value - roll_mean) / roll_std)
        if z < ROLLING_THRESHOLD:
            continue
        deviation = min(z, 999.0)
        findings.append(
            AnomalyFinding(
                column=column,
                method="rolling",
                row_index=idx,
                position=position,
                date=_date_at(dates, position),
                value=float(value),
                expected=float(roll_mean),
                lower_bound=float(roll_mean - ROLLING_THRESHOLD * roll_std),
                upper_bound=float(roll_mean + ROLLING_THRESHOLD * roll_std),
                deviation=deviation,
                severity=_severity(deviation, 2 * ROLLING_THRESHOLD),
                explanation=(
                    f"{column} is {z:.1f} standard deviations from its trailing "
                    f"rolling mean of {roll_mean:,.2f} "
                    f"(value {value:,.2f}, window of {ROLLING_WINDOW} preceding observations)."
                ),
                limitations=[
                    "Requires ordered time data; the earliest observations use fewer preceding points.",
                ],
            )
        )
    return findings, None


def _scan_seasonal_residual(series: pd.Series, column: str, dates: Optional[pd.Series]) -> tuple:
    if dates is None:
        return [], _METHOD_SKIP_REASONS["seasonal_residual"]
    if len(series) < MIN_SEASONAL_POINTS:
        return [], f"needs at least {MIN_SEASONAL_POINTS} monthly observations (two full years)"
    months = dates.dt.month.to_numpy()
    baseline: Dict[int, float] = {}
    for month in range(1, SEASONAL_PERIOD + 1):
        month_values = series[months == month]
        if len(month_values) >= 2:
            baseline[month] = float(month_values.median())
    if not baseline:
        return [], "no month had enough repeated observations to form a baseline"

    residuals: List[float] = []
    positions: List[int] = []
    for position, month in enumerate(months):
        reference = baseline.get(int(month))
        if reference is None:
            continue
        residuals.append(float(series.iloc[position]) - reference)
        positions.append(position)
    if len(positions) < MIN_ROWS:
        return [], "too few baseline-comparable observations"
    mad = float(pd.Series([abs(value) for value in residuals]).median())
    if not math.isfinite(mad) or mad <= 0:
        return [], "residual spread collapsed; no reliable scale"
    scale = 1.4826 * mad

    findings: List[AnomalyFinding] = []
    for position in positions:
        month = int(months[position])
        reference = baseline[month]
        residual = residuals[position]
        robust_z = abs(0.6745 * residual / scale)
        if robust_z < SEASONAL_THRESHOLD:
            continue
        deviation = min(robust_z, 999.0)
        findings.append(
            AnomalyFinding(
                column=column,
                method="seasonal_residual",
                row_index=series.index[position],
                position=position,
                date=_date_at(dates, position),
                value=float(series.iloc[position]),
                expected=reference,
                lower_bound=reference - SEASONAL_THRESHOLD * scale / 0.6745,
                upper_bound=reference + SEASONAL_THRESHOLD * scale / 0.6745,
                deviation=deviation,
                severity=_severity(deviation, 5.0),
                explanation=(
                    f"{column} deviates from its month-{month} baseline "
                    f"({reference:,.2f}) by {residual:,.2f} "
                    f"({deviation:.1f}x the residual spread)."
                ),
                limitations=[
                    "Assumes monthly seasonality and requires at least two full years of data.",
                    "A flagged value may still be legitimate.",
                ],
            )
        )
    return findings, None


_SCANNERS: Dict[str, Any] = {
    "iqr": _scan_iqr,
    "robust_zscore": _scan_robust_zscore,
    "rolling": _scan_rolling,
    "seasonal_residual": _scan_seasonal_residual,
}


def detect_anomalies(
    df: pd.DataFrame,
    value_cols: Optional[List[str]] = None,
    date_col: Optional[str] = None,
    methods: Optional[List[str]] = None,
    max_anomalies: int = MAX_ANOMALIES_DEFAULT,
) -> Dict[str, Any]:
    """Determine and rank anomalies with deterministic, explainable methods.

    Every finding is derived from the DataFrame itself. Flagged observations are
    anomalies relative to a measured reference distribution; they are never
    asserted to be data errors.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("detect_anomalies expects a pandas DataFrame")
    if methods is None:
        methods = list(ALLOWED_METHODS)
    methods = [str(method) for method in methods]
    invalid_methods = [method for method in methods if method not in ALLOWED_METHODS]
    if invalid_methods:
        raise ValueError(
            "Unsupported anomaly methods: "
            + ", ".join(invalid_methods)
            + f". Supported methods: {', '.join(ALLOWED_METHODS)}."
        )
    max_anomalies = max(1, min(int(max_anomalies), MAX_ANOMALIES_LIMIT))

    numeric_cols = _select_numeric(df, value_cols)
    resolved_date = date_col or _detect_date_col(df)
    if resolved_date is not None and resolved_date not in df.columns:
        raise ValueError(f"Unknown date column: {resolved_date}")

    findings: List[AnomalyFinding] = []
    applied: List[str] = []
    skipped_methods: Dict[str, str] = {}

    if numeric_cols:
        for column in numeric_cols:
            series, dates = _prepare(df, column, resolved_date)
            for method in methods:
                method_findings, reason = _SCANNERS[method](series, column, dates)
                if reason is not None:
                    if method not in skipped_methods:
                        skipped_methods[method] = reason
                    continue
                if method not in applied:
                    applied.append(method)
                findings.extend(method_findings)
    else:
        for method in methods:
            skipped_methods[method] = "no numeric value columns available"

    before_cap = len(findings)
    findings.sort(key=lambda item: (item.severity != "high", -item.deviation, item.column, item.method, item.position))
    findings = findings[:max_anomalies]

    by_column: Dict[str, int] = {}
    by_method: Dict[str, int] = {}
    for finding in findings:
        by_column[finding.column] = by_column.get(finding.column, 0) + 1
        by_method[finding.method] = by_method.get(finding.method, 0) + 1

    limitations = [
        "Anomaly detection is heuristic: a flagged observation is not necessarily an error, "
        "and an unflagged value is not guaranteed correct.",
        "Anomalies reflect the reference distribution computed from the uploaded data only.",
        "Detection is deterministic and does not model causation or business context.",
    ]
    if before_cap > len(findings):
        limitations.append(
            f"Findings were capped at the top {len(findings)} because {before_cap} "
            "observations crossed the thresholds."
        )
    if not numeric_cols:
        limitations.append("No numeric value columns were available for anomaly detection.")

    if not numeric_cols:
        summary = "No numeric value columns were available for anomaly detection."
    elif not findings:
        summary = "No observations exceeded the anomaly thresholds for the applied methods."
    else:
        methods_text = ", ".join(applied) if applied else "none"
        summary = (
            f"Detected {len(findings)} anomalous value(s) across "
            f"{len(by_column)} numeric column(s) using {methods_text}."
        )

    return {
        "value_cols": numeric_cols,
        "date_col": resolved_date,
        "methods": {
            "submitted": list(methods),
            "applied": applied,
            "skipped": dict(skipped_methods),
        },
        "findings": [finding.as_dict() for finding in findings],
        "findings_by_column": by_column,
        "findings_by_method": by_method,
        "total_anomalies": len(findings),
        "summary": summary,
        "anomaly_vs_error": (
            "An anomaly is an observation that diverges from a measured reference "
            "distribution. It is not an error: anomalous values may be legitimate, "
            "and legitimate extremes can also be flagged. Records-level review is "
            "required before treating any flagged value as a data error."
        ),
        "method_explanations": {method: METHOD_EXPLANATIONS[method] for method in applied},
        "limitations": limitations,
    }