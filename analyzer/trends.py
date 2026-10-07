from __future__ import annotations

from typing import Any, Dict

import pandas as pd


def _monthly_series(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    parsed_dates: pd.Series | None = None,
) -> pd.Series:
    frame = df[[date_col, value_col]].dropna().copy()
    if parsed_dates is None:
        frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    else:
        frame[date_col] = parsed_dates.reindex(frame.index)
    frame = frame.dropna(subset=[date_col])
    return frame.set_index(date_col)[value_col].resample("ME").sum()


def detect_trend_periods(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    *,
    parsed_dates: pd.Series | None = None,
) -> Dict[str, Any]:
    """Detect the largest decline and increase between consecutive periods.

    ``parsed_dates`` optionally reuses a caller-created
    ``pd.to_datetime(df[date_col], errors="coerce")`` series so callers that
    analyze several metrics over the same date column parse it once. The
    returned data is identical in both cases.

    Returns structured period data so a downstream step can target the exact
    window where the metric moved most.
    """
    series = _monthly_series(df, date_col, value_col, parsed_dates)
    periods = [{"period": str(key.date()), "value": float(value)} for key, value in series.items()]

    changes = []
    for previous, current in zip(periods, periods[1:]):
        change = current["value"] - previous["value"]
        change_pct = (change / abs(previous["value"]) * 100) if previous["value"] else None
        changes.append(
            {
                "start": previous["period"],
                "end": current["period"],
                "start_value": previous["value"],
                "end_value": current["value"],
                "change": change,
                "change_pct": change_pct,
            }
        )

    largest_decline = min(changes, key=lambda item: item["change"]) if changes else None
    if largest_decline is not None and largest_decline["change"] >= 0:
        largest_decline = None
    largest_increase = max(changes, key=lambda item: item["change"]) if changes else None
    if largest_increase is not None and largest_increase["change"] <= 0:
        largest_increase = None

    return {
        "date_col": date_col,
        "value_col": value_col,
        "periods": periods,
        "changes": changes,
        "largest_decline": largest_decline,
        "largest_increase": largest_increase,
    }


def contribution_analysis(
    df: pd.DataFrame,
    dimension_col: str,
    value_col: str,
    date_col: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> Dict[str, Any]:
    """Rank each group's contribution to a total, or to a period-to-period change.

    When a ``date_col`` and a ``start``/``end`` window are supplied the result
    compares each group's value at the first and last period in the window and
    attributes the overall change to specific groups. Without a window it falls
    back to each group's share of the total.
    """
    if dimension_col not in df.columns:
        raise ValueError(f"Dimension column '{dimension_col}' is not available.")
    if value_col not in df.columns:
        raise ValueError(f"Value column '{value_col}' is not available.")

    use_window = bool(date_col and date_col in df.columns and start and end)
    if use_window:
        dates = pd.to_datetime(df[date_col], errors="coerce")
        periods = dates.dt.to_period("M")
        start_period = pd.Period(pd.Timestamp(start), freq="M")
        end_period = pd.Period(pd.Timestamp(end), freq="M")
        windowed = df.assign(__period=periods)
        windowed = windowed[(periods >= start_period) & (periods <= end_period)]
        if len(windowed) and windowed["__period"].nunique() >= 2:
            pivot = windowed.pivot_table(
                index=dimension_col,
                columns="__period",
                values=value_col,
                aggfunc="sum",
                fill_value=0,
            )
            first_period = min(pivot.columns)
            last_period = max(pivot.columns)
            contributions = []
            for group, row in pivot.iterrows():
                start_value = float(row[first_period])
                end_value = float(row[last_period])
                contributions.append(
                    {
                        "group": str(group),
                        "start_value": start_value,
                        "end_value": end_value,
                        "change": end_value - start_value,
                    }
                )
            total_change = sum(item["change"] for item in contributions)
            for item in contributions:
                item["contribution_pct"] = (item["change"] / total_change * 100) if total_change else 0.0
            contributions.sort(key=lambda item: abs(item["change"]), reverse=True)
            return {
                "basis": "period_comparison",
                "dimension": dimension_col,
                "metric": value_col,
                "window": {"start": str(first_period), "end": str(last_period)},
                "total_change": total_change,
                "contributions": contributions,
            }

    grouped = df.groupby(dimension_col, dropna=False)[value_col].sum().sort_values(ascending=False)
    total = float(grouped.sum())
    contributions = [
        {
            "group": str(group),
            "value": float(value),
            "contribution_pct": (float(value) / total * 100) if total else 0.0,
        }
        for group, value in grouped.items()
    ]
    return {
        "basis": "total_share",
        "dimension": dimension_col,
        "metric": value_col,
        "total": total,
        "contributions": contributions,
    }
