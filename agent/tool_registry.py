from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import pandas as pd

from analyzer.anomaly import ALLOWED_METHODS
from analyzer.forecast import BASELINE_METHODS
from analyzer.profiler import profile_dataset
from analyzer.quality import missingness_impact, run_quality_checks
from analyzer.statistics import describe_numeric_columns
from analyzer.trends import contribution_analysis, detect_trend_periods
from analyzer.visualization import build_visualizations
from analyzer.inferential import discover_statistical_opportunities, correlation_significance


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    preconditions: List[str]
    estimated_cost: str
    failure_conditions: List[str]
    handler: Any

    def public_metadata(self) -> Dict[str, Any]:
        metadata = asdict(self)
        metadata.pop("handler", None)
        return metadata


class ToolRegistry:
    """Registry for deterministic analytical tools exposed to the AI agent."""

    def __init__(self) -> None:
        self._tools = {
            definition.name: definition
            for definition in (
                ToolDefinition("profile_dataset", "Return row, column, dtype, and missing-value profile for a dataset.", {"type": "object", "properties": {}}, {"type": "object"}, ["pandas DataFrame input"], "low", ["invalid DataFrame"], self._profile_dataset),
                ToolDefinition("quality_check", "Run data quality checks for missing values, duplicates, and invalid structure.", {"type": "object", "properties": {}}, {"type": "object", "required": ["issues"]}, ["pandas DataFrame input"], "low", ["invalid DataFrame"], self._quality_check),
                ToolDefinition("describe_statistics", "Return descriptive statistics for numeric data.", {"type": "object", "properties": {}}, {"type": "object"}, ["at least one numeric column"], "low", ["no numeric columns"], self._describe_statistics),
                ToolDefinition("aggregate_metric", "Calculate one aggregate value for a requested numeric metric.", {"type": "object", "required": ["metric_col"], "properties": {"metric_col": {"type": "string"}, "aggregation": {"enum": ["sum", "mean", "median", "min", "max", "count"]}},}, {"type": "object", "required": ["value"]}, ["metric_col exists and is numeric"], "low", ["missing metric", "unsupported aggregation"], self._aggregate_metric),
                ToolDefinition("aggregate_by_category", "Aggregate numeric values by a category column.", {"type": "object", "required": ["category_col", "value_col"], "properties": {"category_col": {"type": "string"}, "value_col": {"type": "string"}, "aggregation": {"enum": ["sum", "mean", "median", "min", "max"]}},}, {"type": "object"}, ["category_col exists", "value_col exists and is numeric"], "low", ["missing columns", "unsupported aggregation"], self._aggregate_by_category),
                ToolDefinition("build_visualizations", "Recommend chart metadata for the dataset.", {"type": "object", "properties": {}}, {"type": "array"}, ["pandas DataFrame input"], "medium", ["unsupported data shape"], self._build_visualizations),
                ToolDefinition("correlation_analysis", "Measure relationships between numeric variables.", {"type": "object", "properties": {"method": {"enum": ["pearson", "spearman"]}},}, {"type": "object", "required": ["pairs"]}, ["at least two numeric columns"], "medium", ["insufficient numeric data"], self._correlation_analysis),
                ToolDefinition("inferential_analysis", "Test whether differences or relationships are statistically significant.", {"type": "object", "properties": {}}, {"type": "object", "required": ["findings"]}, ["SciPy installed", "sufficient categorical and numeric data"], "high", ["insufficient sample size", "statistical dependency unavailable"], self._inferential_analysis),
                ToolDefinition("time_series_analysis", "Summarize numeric values over a detected date or time column.", {"type": "object", "required": ["date_col", "value_col"], "properties": {"date_col": {"type": "string"}, "value_col": {"type": "string"}},}, {"type": "object", "required": ["monthly_totals"]}, ["date_col is datetime-compatible", "value_col is numeric"], "medium", ["missing date or value column"], self._time_series_analysis),
                ToolDefinition("detect_trend_periods", "Locate the periods with the largest movement in a metric over time.", {"type": "object", "required": ["date_col", "value_col"], "properties": {"date_col": {"type": "string"}, "value_col": {"type": "string"}},}, {"type": "object", "required": ["periods"]}, ["date_col is datetime-compatible", "value_col is numeric"], "medium", ["fewer than two periods"], self._detect_trend_periods),
                ToolDefinition("contribution_analysis", "Rank how much each group contributes to a total or to a period-to-period change.", {"type": "object", "required": ["dimension_col", "value_col"], "properties": {"dimension_col": {"type": "string"}, "value_col": {"type": "string"}, "date_col": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}},}, {"type": "object", "required": ["contributions"]}, ["dimension_col exists", "value_col exists and is numeric"], "medium", ["missing columns"], self._contribution_analysis),
                ToolDefinition("missingness_impact", "Compare a metric for records affected by a column's missingness against records where it is present.", {"type": "object", "required": ["column", "metric_col"], "properties": {"column": {"type": "string"}, "metric_col": {"type": "string"}, "aggregation": {"enum": ["sum", "mean", "median", "min", "max"]}},}, {"type": "object", "required": ["affected_rows", "present_rows"]}, ["column exists", "metric_col exists and is numeric"], "low", ["missing columns"], self._missingness_impact),
                ToolDefinition("insight_discovery", "Discover and rank evidence-backed insights (changes, associations, outliers, missingness, segments, concentration, distributions, quality risks) autonomously.", {"type": "object", "properties": {"top_k": {"type": "integer", "minimum": 1, "maximum": 20}, "business_context": {"type": "string"}}}, {"type": "object", "required": ["insights", "summary"]}, ["pandas DataFrame input"], "medium", ["invalid DataFrame", "top_k out of range"], self._insight_discovery),
                ToolDefinition("anomaly_detection", "Flag values that deviate from expected behaviour using deterministic methods (IQR, robust z-score, rolling, seasonal residual) and explain each method and limitation.", {"type": "object", "properties": {"value_cols": {"type": "array", "items": {"type": "string"}}, "date_col": {"type": "string"}, "methods": {"type": "array", "items": {"type": "string", "enum": list(ALLOWED_METHODS)}}, "max_anomalies": {"type": "integer", "minimum": 1, "maximum": 500}}}, {"type": "object", "required": ["findings", "summary"]}, ["at least one numeric value column"], "medium", ["no numeric columns", "invalid methods", "max_anomalies out of range"], self._anomaly_detection),
                ToolDefinition("forecast_analysis", "Forecast a numeric value column over future periods using strong deterministic baselines (naive, seasonal naive, moving average), with backtested validation and uncertainty intervals.", {"type": "object", "required": ["value_col"], "properties": {"value_col": {"type": "string"}, "date_col": {"type": "string"}, "horizon": {"type": "integer", "minimum": 1, "maximum": 24}, "method": {"type": "string", "enum": list(BASELINE_METHODS)}, "moving_average_window": {"type": "integer", "minimum": 2, "maximum": 12}}}, {"type": "object", "required": ["forecast", "summary"]}, ["value_col exists and is numeric", "date_col is datetime-compatible"], "medium", ["missing value column", "non-numeric value column", "horizon out of range"], self._forecast_analysis),
            )
        }

    def list_tools(self) -> List[Dict[str, Any]]:
        return [tool.public_metadata() for tool in self._tools.values()]

    def get_tool(self, name: str):
        tool = self._tools.get(name)
        return {**tool.public_metadata(), "handler": tool.handler} if tool else None

    def execute(self, name: str, df: pd.DataFrame, arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            return {"status": "error", "tool": name, "data": {}, "metadata": {}, "errors": [f"Unknown analytical tool: {name}"]}
        arguments = arguments or {}
        validation_errors = self._validate_arguments(tool, df, arguments)
        if validation_errors:
            return {"status": "error", "tool": name, "data": {}, "metadata": {"validation_errors": validation_errors}, "errors": ["Tool arguments failed validation."]}
        return tool.handler(df, **arguments)

    def _validate_arguments(self, tool: ToolDefinition, df: pd.DataFrame, arguments: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        for field in tool.input_schema.get("required", []):
            if not arguments.get(field):
                errors.append(field)
        for field in ("metric_col", "value_col", "category_col", "dimension_col", "date_col", "column"):
            column = arguments.get(field)
            if column is not None and column not in df.columns:
                errors.append(field)
        aggregation = arguments.get("aggregation")
        if aggregation and aggregation not in {"sum", "mean", "median", "min", "max", "count"}:
            errors.append("aggregation")
        return errors

    def _profile_dataset(self, df, **kwargs):
        return {
            "status": "success",
            "tool": "profile_dataset",
            "data": profile_dataset(df),
            "metadata": {"source": "deterministic_python"},
            "errors": [],
        }

    def _quality_check(self, df, **kwargs):
        return {
            "status": "success",
            "tool": "quality_check",
            "data": {"issues": run_quality_checks(df)},
            "metadata": {"source": "deterministic_python"},
            "errors": [],
        }

    def _describe_statistics(self, df, **kwargs):
        return {
            "status": "success",
            "tool": "describe_statistics",
            "data": describe_numeric_columns(df),
            "metadata": {"source": "deterministic_python"},
            "errors": [],
        }

    def _aggregate_metric(self, df, **kwargs):
        metric = kwargs.get("metric_col")
        if metric not in df.columns:
            return {"status": "error", "tool": "aggregate_metric", "data": {}, "metadata": kwargs.get("metadata", {}), "errors": ["The requested metric is not available."]}
        aggregation = kwargs.get("aggregation", "mean")
        series = df[metric].dropna()
        if aggregation == "count":
            value = int(series.count())
        else:
            value = float(getattr(series, aggregation)())
        metadata = dict(kwargs.get("metadata", {}))
        metadata.update({"metric": metric, "aggregation": aggregation, "records_analyzed": int(len(series))})
        return {"status": "success", "tool": "aggregate_metric", "data": {"value": value}, "metadata": metadata, "errors": []}

    def _aggregate_by_category(self, df, **kwargs):
        category_col = kwargs.get("category_col")
        value_col = kwargs.get("value_col")
        if category_col not in df.columns or value_col not in df.columns:
            return {"status": "error", "tool": "aggregate_by_category", "data": {}, "metadata": kwargs.get("metadata", {}), "errors": ["The requested grouping or measure column is not available."]}
        aggregation = kwargs.get("aggregation", "sum")
        grouped = getattr(df.groupby(category_col, dropna=False)[value_col], aggregation)()
        grouped = grouped.sort_values(ascending=kwargs.get("sort_order") == "ascending")
        limit = kwargs.get("limit")
        result = grouped
        metadata = dict(kwargs.get("metadata", {}))
        metadata.update({"dimension": category_col, "metric": value_col, "aggregation": aggregation, "groups": int(len(grouped)), "groups_analyzed": int(len(grouped)), "sort": "Ascending" if kwargs.get("sort_order") == "ascending" else "Descending", "limit": limit})
        return {
            "status": "success",
            "tool": "aggregate_by_category",
            "data": result.to_dict(),
            "metadata": metadata,
            "errors": [],
        }

    def _correlation_analysis(self, df, **kwargs):
        numeric = df.select_dtypes(include="number")
        correlations = numeric.corr()
        pairs = []
        for index, left in enumerate(correlations.columns):
            for right in correlations.columns[index + 1:]:
                value = correlations.loc[left, right]
                if pd.notna(value):
                    pairs.append({"left": left, "right": right, "r": float(value), "direction": "positive" if value > 0 else "negative", "strong": bool(abs(value) >= 0.60)})
        pairs.sort(key=lambda pair: abs(pair["r"]), reverse=True)
        return {
            "status": "success",
            "tool": "correlation_analysis",
            "data": {"pairs": pairs, "interpretation": "Ranked Pearson correlations excluding self-correlations."},
            "metadata": {"numeric_columns": numeric.columns.tolist(), "visualizations": [{"type": "scatter_regression", "x": pair["left"], "y": pair["right"], "r": pair["r"]} for pair in pairs if pair["strong"]]},
            "errors": [],
        }

    def _inferential_analysis(self, df, **kwargs):
        return {
            "status": "success",
            "tool": "inferential_analysis",
            "data": {"findings": discover_statistical_opportunities(df)},
            "metadata": {"source": "deterministic_python"},
            "errors": [],
        }

    def _time_series_analysis(self, df, **kwargs):
        date_col = kwargs.get("date_col") or next(
            (col for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col])), None
        )
        value_col = kwargs.get("value_col") or next(
            (col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])), None
        )
        if not date_col or not value_col:
            return {
                "status": "error",
                "tool": "time_series_analysis",
                "data": {},
                "metadata": {},
                "errors": ["A date column and numeric measure are required for time-series analysis."],
            }
        series = df[[date_col, value_col]].dropna().copy()
        series[date_col] = pd.to_datetime(series[date_col], errors="coerce")
        grouped = series.dropna().set_index(date_col)[value_col].resample("ME").sum()
        return {
            "status": "success",
            "tool": "time_series_analysis",
            "data": {"monthly_totals": {str(key.date()): float(value) for key, value in grouped.items()}},
            "metadata": {"date_col": date_col, "value_col": value_col, "records": int(len(series))},
            "errors": [],
        }

    def _detect_trend_periods(self, df, **kwargs):
        date_col = kwargs.get("date_col")
        value_col = kwargs.get("value_col")
        if not date_col or not value_col or date_col not in df.columns or value_col not in df.columns:
            return {"status": "error", "tool": "detect_trend_periods", "data": {}, "metadata": {}, "errors": ["A date column and numeric measure are required for trend detection."]}
        return {
            "status": "success",
            "tool": "detect_trend_periods",
            "data": detect_trend_periods(df, date_col, value_col),
            "metadata": {"date_col": date_col, "value_col": value_col, "source": "deterministic_python"},
            "errors": [],
        }

    def _contribution_analysis(self, df, **kwargs):
        dimension_col = kwargs.get("dimension_col")
        value_col = kwargs.get("value_col")
        if not dimension_col or not value_col or dimension_col not in df.columns or value_col not in df.columns:
            return {"status": "error", "tool": "contribution_analysis", "data": {}, "metadata": {}, "errors": ["The requested grouping or measure column is not available."]}
        data = contribution_analysis(
            df,
            dimension_col=dimension_col,
            value_col=value_col,
            date_col=kwargs.get("date_col"),
            start=kwargs.get("start"),
            end=kwargs.get("end"),
        )
        return {
            "status": "success",
            "tool": "contribution_analysis",
            "data": data,
            "metadata": {"dimension": dimension_col, "metric": value_col, "basis": data["basis"], "source": "deterministic_python"},
            "errors": [],
        }

    def _missingness_impact(self, df, **kwargs):
        column = kwargs.get("column")
        metric = kwargs.get("metric_col")
        if not column or not metric or column not in df.columns or metric not in df.columns:
            return {"status": "error", "tool": "missingness_impact", "data": {}, "metadata": {}, "errors": ["The affected column and metric column must both exist."]}
        data = missingness_impact(df, column=column, metric_col=metric, aggregation=kwargs.get("aggregation", "mean"))
        metadata = dict(kwargs.get("metadata", {}))
        metadata.update({"column": column, "metric": metric, "source": "deterministic_python"})
        return {
            "status": "success",
            "tool": "missingness_impact",
            "data": data,
            "metadata": metadata,
            "errors": [],
        }

    def _build_visualizations(self, df, **kwargs):
        return {
            "status": "success",
            "tool": "build_visualizations",
            "data": build_visualizations(df),
            "metadata": {"source": "deterministic_python"},
            "errors": [],
        }

    def _insight_discovery(self, df, **kwargs):
        top_k_arg = kwargs.get("top_k")
        top_k = 10 if top_k_arg is None else int(top_k_arg)
        if top_k < 1 or top_k > 20:
            return {
                "status": "error",
                "tool": "insight_discovery",
                "data": {},
                "metadata": {},
                "errors": ["top_k must be between 1 and 20."],
            }
        from .insights import InsightEngine

        engine = InsightEngine(top_k=top_k, business_context=kwargs.get("business_context") or "")
        result = engine.discover(df, top_k=top_k)
        return {
            "status": "success",
            "tool": "insight_discovery",
            "data": {"insights": result["insights"], "summary": result["summary"]},
            "metadata": {
                "run_id": result.get("run_id"),
                "dataset_id": result.get("dataset_id"),
                "top_k": top_k,
                "source": "deterministic_python",
            },
            "errors": [],
        }

    def _anomaly_detection(self, df, **kwargs):
        methods = kwargs.get("methods")
        if methods is not None:
            methods = [str(method) for method in methods]
            invalid = [method for method in methods if method not in ALLOWED_METHODS]
            if not methods or invalid:
                return {
                    "status": "error",
                    "tool": "anomaly_detection",
                    "data": {},
                    "metadata": {},
                    "errors": [
                        "methods must be a non-empty subset of: " + ", ".join(ALLOWED_METHODS) + "."
                    ],
                }
        value_cols = kwargs.get("value_cols")
        if value_cols is not None:
            value_cols = [str(column) for column in value_cols]
            unknown = [column for column in value_cols if column not in df.columns]
            non_numeric = [
                column
                for column in value_cols
                if column in df.columns and not pd.api.types.is_numeric_dtype(df[column])
            ]
            if unknown or non_numeric:
                problems = unknown + [f"{column} (not numeric)" for column in non_numeric]
                return {
                    "status": "error",
                    "tool": "anomaly_detection",
                    "data": {},
                    "metadata": {},
                    "errors": ["Invalid value columns requested: " + ", ".join(problems) + "."],
                }
        max_anomalies = kwargs.get("max_anomalies")
        if max_anomalies is not None:
            max_anomalies = int(max_anomalies)
            if max_anomalies < 1 or max_anomalies > 500:
                return {
                    "status": "error",
                    "tool": "anomaly_detection",
                    "data": {},
                    "metadata": {},
                    "errors": ["max_anomalies must be between 1 and 500."],
                }
        from .anomaly import AnomalyEngine

        engine = AnomalyEngine(
            max_anomalies=max_anomalies if max_anomalies is not None else 50,
            methods=methods,
        )
        result = engine.detect(
            df,
            value_cols=value_cols,
            date_col=kwargs.get("date_col"),
            methods=methods,
            max_anomalies=max_anomalies,
        )
        return {
            "status": "success",
            "tool": "anomaly_detection",
            "data": {
                "findings": result["findings"],
                "summary": result["summary"],
                "methods": result["methods"],
                "anomaly_vs_error": result["anomaly_vs_error"],
                "method_explanations": result["method_explanations"],
            },
            "metadata": {
                "run_id": result.get("run_id"),
                "dataset_id": result.get("dataset_id"),
                "value_cols": result.get("value_cols"),
                "date_col": result.get("date_col"),
                "methods_applied": result["methods"]["applied"],
                "total_anomalies": result["total_anomalies"],
                "source": "deterministic_python",
            },
            "errors": [],
        }

    def _forecast_analysis(self, df, **kwargs):
        value_col = kwargs.get("value_col")
        if not value_col or value_col not in df.columns:
            return {
                "status": "error",
                "tool": "forecast_analysis",
                "data": {},
                "metadata": {},
                "errors": ["A value_col that exists in the dataset is required for forecasting."],
            }
        if not pd.api.types.is_numeric_dtype(df[value_col]):
            return {
                "status": "error",
                "tool": "forecast_analysis",
                "data": {},
                "metadata": {},
                "errors": [f"Column '{value_col}' must be numeric for forecasting."],
            }
        date_col = kwargs.get("date_col")
        if date_col:
            if date_col not in df.columns:
                return {
                    "status": "error",
                    "tool": "forecast_analysis",
                    "data": {},
                    "metadata": {},
                    "errors": [f"Column '{date_col}' does not exist."],
                }
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(df[date_col], errors="coerce")
            if int(parsed.notna().sum()) == 0:
                return {
                    "status": "error",
                    "tool": "forecast_analysis",
                    "data": {},
                    "metadata": {},
                    "errors": [f"Column '{date_col}' is not datetime-compatible."],
                }
        method = kwargs.get("method")
        if method is not None and str(method) not in BASELINE_METHODS:
            return {
                "status": "error",
                "tool": "forecast_analysis",
                "data": {},
                "metadata": {},
                "errors": [
                    "method must be one of: " + ", ".join(BASELINE_METHODS) + "."
                ],
            }
        horizon = kwargs.get("horizon")
        if horizon is not None and (int(horizon) < 1 or int(horizon) > 24):
            return {
                "status": "error",
                "tool": "forecast_analysis",
                "data": {},
                "metadata": {},
                "errors": ["horizon must be between 1 and 24."],
            }
        moving_average_window = kwargs.get("moving_average_window")
        if moving_average_window is not None and (int(moving_average_window) < 2 or int(moving_average_window) > 12):
            return {
                "status": "error",
                "tool": "forecast_analysis",
                "data": {},
                "metadata": {},
                "errors": ["moving_average_window must be between 2 and 12."],
            }
        from .forecast import ForecastEngine

        engine = ForecastEngine(
            horizon=int(horizon) if horizon is not None else 1,
            method=method,
            moving_average_window=int(moving_average_window) if moving_average_window is not None else 4,
        )
        result = engine.forecast(
            df,
            value_col=value_col,
            date_col=date_col,
            horizon=int(horizon) if horizon is not None else None,
            method=method,
            moving_average_window=int(moving_average_window) if moving_average_window is not None else None,
        )
        return {
            "status": "success",
            "tool": "forecast_analysis",
            "data": {
                "forecast": result["forecast"],
                "summary": result["summary"],
                "validation": result["validation"],
                "best_model": result["best_model"],
                "time_checks": result["time_checks"],
                "missing_periods": result["missing_periods"],
                "uncertainty": result["uncertainty"],
            },
            "metadata": {
                "run_id": result.get("run_id"),
                "dataset_id": result.get("dataset_id"),
                "value_col": result.get("value_col"),
                "date_col": result.get("date_col"),
                "frequency": result.get("frequency"),
                "season_length": result.get("season_length"),
                "horizon": result.get("horizon"),
                "gap_count": result.get("gap_count"),
                "source": "deterministic_python",
            },
            "errors": [],
        }
