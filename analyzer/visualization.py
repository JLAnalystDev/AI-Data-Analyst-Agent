from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from analyzer.statistics import identify_id_like_columns

# Keyword hints used to rank columns by how likely they are to be a meaningful business
# metric/dimension, so auto-picked charts favor "Profit by Category" over "Row ID" or
# whatever happens to be the first column in the file. Generic fallback (original column
# order) still applies when nothing matches, so this works on datasets without these names.
_METRIC_NAME_HINTS = ["profit", "sales", "revenue", "amount", "total", "cost", "price", "value"]
_RATE_NAME_HINTS = ["discount", "margin", "rate", "score"]
_DIMENSION_NAME_HINTS = ["category", "region", "segment", "priority", "state", "country", "market", "type", "class"]
_BREAKDOWN_NAME_HINTS = ["priority", "status", "mode", "segment", "type", "class"]


def _rank_by_hints(columns: List[str], hints: List[str]) -> List[str]:
    """Sort columns by the earliest hint keyword found in the (lowercased) name; columns
    matching nothing keep their relative order at the end."""

    def score(column: str) -> int:
        lowered = column.lower()
        for index, hint in enumerate(hints):
            if hint in lowered:
                return index
        return len(hints)

    return sorted(columns, key=score)


def _is_related_dimension(candidate: str, already_used: str) -> bool:
    """True if candidate is basically the same dimension as one already picked
    (e.g. 'Sub-Category' vs 'Category'), so we don't chart the same axis twice."""
    candidate_lower, used_lower = candidate.lower(), already_used.lower()
    return candidate_lower in used_lower or used_lower in candidate_lower


def build_visualizations(df: pd.DataFrame, max_charts: int = 4) -> List[Dict[str, Any]]:
    """Build metadata describing suitable charts for the dataset.

    Favors charts that answer real analytical questions (a metric broken down by a
    business dimension, a relationship between two metrics, a categorical breakdown)
    over blindly charting whichever columns happen to come first in the file — which
    tends to surface useless defaults like "Distribution of Row ID".
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("build_visualizations expects a pandas DataFrame")

    charts: List[Dict[str, Any]] = []
    used_dimensions: List[str] = []

    id_like = set(identify_id_like_columns(df))
    numeric_columns = [
        col for col in df.columns if pd.api.types.is_numeric_dtype(df[col]) and col not in id_like
    ]
    all_categorical = [col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])]

    # Avoid ID-like / free-text columns for frequency/group charts (too many unique values
    # to be a meaningful dimension).
    n_rows = max(len(df), 1)
    categorical_columns = [
        col
        for col in all_categorical
        if df[col].nunique(dropna=True) <= min(50, 0.5 * n_rows)
    ] or all_categorical

    metrics_ranked = _rank_by_hints(numeric_columns, _METRIC_NAME_HINTS)
    dimensions_ranked = _rank_by_hints(categorical_columns, _DIMENSION_NAME_HINTS)

    # Chart 1: primary metric summed by primary dimension, e.g. "Profit by Category".
    if metrics_ranked and dimensions_ranked:
        metric, dimension = metrics_ranked[0], dimensions_ranked[0]
        charts.append(_build_agg_bar_chart(df, metric, dimension))
        used_dimensions.append(dimension)

    # Chart 2: a different metric by a different dimension, e.g. "Sales by Region".
    if len(metrics_ranked) >= 2:
        remaining_dimensions = [
            dim
            for dim in dimensions_ranked
            if not any(_is_related_dimension(dim, used) for used in used_dimensions)
        ]
        if remaining_dimensions:
            metric, dimension = metrics_ranked[1], remaining_dimensions[0]
            charts.append(_build_agg_bar_chart(df, metric, dimension))
            used_dimensions.append(dimension)

    # Chart 3: relationship between a rate-like column (discount, margin...) and the
    # primary metric, e.g. "Discount vs Profit" — falls back to the top two metrics.
    if metrics_ranked:
        rate_candidates = _rank_by_hints(numeric_columns, _RATE_NAME_HINTS)
        rate_column = next(
            (col for col in rate_candidates if col != metrics_ranked[0] and col.lower() != metrics_ranked[0].lower()),
            None,
        )
        has_real_rate_match = rate_column is not None and any(
            hint in rate_column.lower() for hint in _RATE_NAME_HINTS
        )
        if has_real_rate_match:
            x_col, y_col = rate_column, metrics_ranked[0]
        elif len(metrics_ranked) >= 2:
            x_col, y_col = metrics_ranked[0], metrics_ranked[1]
        else:
            x_col = y_col = None

        if x_col and y_col:
            charts.append(
                {
                    "type": "scatter",
                    "title": f"{x_col} vs {y_col}",
                    "x": x_col,
                    "y": y_col,
                    "data": df[[x_col, y_col]].dropna().head(2_000).to_dict("records"),
                }
            )

    # Chart 4: a categorical breakdown not already used as a dimension above, preferring
    # process/status-like fields (Order Priority, Ship Mode...), e.g. "Order Priority breakdown".
    remaining_categorical = [
        col
        for col in categorical_columns
        if not any(_is_related_dimension(col, used) for used in used_dimensions)
    ]
    breakdown_ranked = _rank_by_hints(remaining_categorical, _BREAKDOWN_NAME_HINTS)
    if breakdown_ranked:
        column = breakdown_ranked[0]
        counts = df[column].value_counts(dropna=False)
        charts.append(
            {
                "type": "bar",
                "title": f"{column} breakdown",
                "labels": [str(value) for value in counts.index.tolist()],
                "values": [int(value) for value in counts.tolist()],
            }
        )

    # Fallback for sparse datasets (e.g. only one metric and one dimension, so charts 2-4
    # above had nothing left to work with) — still surface at least a second chart rather
    # than returning just one.
    if len(charts) < 2:
        existing_titles = {chart["title"] for chart in charts}
        fallback_dimension = next(
            (col for col in categorical_columns if f"{col} breakdown" not in existing_titles), None
        )
        if fallback_dimension:
            counts = df[fallback_dimension].value_counts(dropna=False)
            charts.append(
                {
                    "type": "bar",
                    "title": f"{fallback_dimension} breakdown",
                    "labels": [str(value) for value in counts.index.tolist()],
                    "values": [int(value) for value in counts.tolist()],
                }
            )
        elif numeric_columns:
            fallback_metric = numeric_columns[0]
            charts.append(
                {
                    "type": "histogram",
                    "title": f"Distribution of {fallback_metric}",
                    "x": fallback_metric,
                    "data": df[fallback_metric].dropna().head(2_000).tolist(),
                }
            )

    return charts[:max_charts] + _build_correlation_heatmap_chart(df, id_like)


def _build_agg_bar_chart(df: pd.DataFrame, metric: str, dimension: str) -> Dict[str, Any]:
    totals = df.groupby(dimension)[metric].sum().sort_values(ascending=False)
    return {
        "type": "agg_bar",
        "title": f"{metric} by {dimension}",
        "x": dimension,
        "y": metric,
        "agg": "sum",
        "labels": [str(value) for value in totals.index.tolist()],
        "values": [float(value) for value in totals.tolist()],
    }


def _build_correlation_heatmap_chart(df: pd.DataFrame, id_like: Optional[set] = None) -> List[Dict[str, Any]]:
    """A correlation heatmap across all real numeric columns (Sales, Quantity, Discount,
    Profit, Shipping Cost, ...). Appended in addition to max_charts, since it's a single
    distinct view (the whole numeric-column relationship picture) rather than one more
    alternative to the 4 metric/dimension charts above."""
    if id_like is None:
        id_like = set(identify_id_like_columns(df))
    numeric_columns = [
        col for col in df.columns if pd.api.types.is_numeric_dtype(df[col]) and col not in id_like
    ]
    if len(numeric_columns) < 2:
        return []

    corr = df[numeric_columns].corr().round(3)
    return [
        {
            "type": "heatmap",
            "title": "Correlation Matrix",
            "columns": numeric_columns,
            "matrix": corr.values.tolist(),
        }
    ]
