from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from .type_inference import get_carried_inference_report, infer_column_types


def _is_datetime_series(series: pd.Series) -> bool:
    dtype = series.dtype
    return isinstance(dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_dtype(dtype)


def analyze_missing_values(
    df: pd.DataFrame,
    missing_values_dict: Dict[str, Any],
    categorical_candidates: List[str] | None = None,
    local_missing_threshold: float = 0.9,
    min_group_size: int = 20,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Enrich nonzero missing counts with percentages and structural explanations.

    A column's missingness is "structural" for a candidate grouping column when
    some groups almost always have the value present and other (large enough)
    groups almost always have it missing. This avoids false positives from a
    dominant group's sheer size (e.g. "Market == US" looking like an explanation
    just because most rows are US, even for missingness unrelated to Market).
    """
    if categorical_candidates is None:
        categorical_candidates = ["Market", "Region", "Country", "Segment", "Category"]

    total_rows = len(df)
    explained: Dict[str, Dict[str, Any]] = {}
    unexplained: Dict[str, Dict[str, Any]] = {}

    for col, missing_count in missing_values_dict.items():
        missing_count = int(missing_count)
        if missing_count == 0:
            continue

        missing_pct = round(missing_count / total_rows * 100, 1) if total_rows else 0.0
        explanation = None

        for candidate in categorical_candidates:
            if candidate not in df.columns or candidate == col:
                continue

            group_sizes = df.groupby(candidate).size()
            local_missing_rate = df.groupby(candidate)[col].apply(lambda s: s.isna().mean())

            bad_groups = [
                val for val in local_missing_rate.index
                if group_sizes[val] >= min_group_size and local_missing_rate[val] >= local_missing_threshold
            ]
            good_groups = [
                val for val in local_missing_rate.index
                if group_sizes[val] >= min_group_size and local_missing_rate[val] < (1 - local_missing_threshold)
            ]

            if bad_groups and good_groups:
                explanation = (
                    f"{col} is missing for {missing_count} rows ({missing_pct}%) — "
                    f"present for {candidate} in {', '.join(map(str, good_groups))}, "
                    f"but essentially absent for {', '.join(map(str, bad_groups))}."
                )
                break

        entry = {
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "explanation": explanation,
        }
        if explanation:
            explained[col] = entry
        else:
            unexplained[col] = entry

    return {"structural": explained, "unexplained": unexplained}


def profile_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a structured profile for a DataFrame.

    Classification is value-driven: columns that pandas left as text but that
    hold numbers or dates (``"1,234.56"``, ``"16-04-2013"``) are resolved by
    :func:`analyzer.type_inference.infer_column_types` before the numeric /
    datetime / categorical split. Text that does not clear the documented
    confidence threshold stays categorical, so genuinely mixed columns are not
    mislabelled. The caller's frame is never mutated; the caller's own dtype
    view is not assumed either.

    When the frame already carries the report of an earlier inference run (the
    loader applies inference at read time), that report is reused so the
    conversion decisions and their parse-failure counts reach the profile and
    the AI prompt instead of being lost.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("profile_dataset expects a pandas DataFrame")

    inference_report = get_carried_inference_report(df)
    if inference_report is not None:
        inferred = df
    else:
        inferred, inference_report = infer_column_types(df)

    missing_values = inferred.isna().sum().to_dict()
    numeric_columns = [col for col in inferred.columns if pd.api.types.is_numeric_dtype(inferred[col])]
    datetime_columns = [col for col in inferred.columns if _is_datetime_series(inferred[col])]
    categorical_columns = [
        col for col in inferred.columns if col not in numeric_columns and col not in datetime_columns
    ]

    return {
        "rows": int(len(inferred)),
        "columns": int(len(inferred.columns)),
        "column_names": list(inferred.columns),
        "data_types": {col: str(dtype) for col, dtype in inferred.dtypes.items()},
        "missing_values": missing_values,
        "missing_analysis": analyze_missing_values(inferred, missing_values),
        "duplicate_rows": int(inferred.duplicated().sum()),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "datetime_columns": datetime_columns,
        "type_inference": inference_report,
    }