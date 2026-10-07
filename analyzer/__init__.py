"""Deterministic analysis utilities for the AI data analyst application."""

from .profiler import analyze_missing_values, profile_dataset
from .quality import check_duplicates, generate_duplicate_quality_checks, run_quality_checks
from .statistics import build_stats_table, describe_numeric_columns, profit_metrics
from .type_inference import (
    DATETIME_INFERENCE_THRESHOLD,
    NUMERIC_INFERENCE_THRESHOLD,
    get_carried_inference_report,
    infer_column_types,
)
from .visualization import build_visualizations
from .loader import DatasetSafetyConfig, build_ai_context, load_dataset, validate_uploaded_file
from .progress import AnalysisProgress

__all__ = [
    "profile_dataset",
    "analyze_missing_values",
    "NUMERIC_INFERENCE_THRESHOLD",
    "DATETIME_INFERENCE_THRESHOLD",
    "infer_column_types",
    "get_carried_inference_report",
    "run_quality_checks",
    "check_duplicates",
    "generate_duplicate_quality_checks",
    "describe_numeric_columns",
    "build_stats_table",
    "profit_metrics",
    "build_visualizations",
    "DatasetSafetyConfig",
    "load_dataset",
    "validate_uploaded_file",
    "build_ai_context",
    "AnalysisProgress",
]
