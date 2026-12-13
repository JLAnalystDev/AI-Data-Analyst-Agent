from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from analyzer.loader import DatasetSafetyConfig, build_ai_context, load_dataset
from analyzer.profiler import profile_dataset
from analyzer.quality import describe_issues, run_quality_checks
from analyzer.statistics import describe_numeric_columns, profit_metrics
from analyzer.visualization import build_visualizations
from domain.models import AnalysisProject, AnalysisResult

SAFETY_CONFIG = DatasetSafetyConfig()


def load_dataset_file(uploaded_file: Any, config: DatasetSafetyConfig | None = None) -> pd.DataFrame:
    return load_dataset(uploaded_file, config=config or SAFETY_CONFIG)


def analyze_dataframe(df: pd.DataFrame, config: DatasetSafetyConfig | None = None) -> AnalysisResult:
    profile = profile_dataset(df)
    issues = run_quality_checks(df)
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    stats = describe_numeric_columns(df) if numeric_columns else {}
    stats.update(profit_metrics(df))
    charts = build_visualizations(df, max_charts=(config or SAFETY_CONFIG).max_auto_charts)
    return AnalysisResult(profile=profile, issues=issues, stats=stats, charts=charts)


def build_analysis_context(df: pd.DataFrame, analysis: AnalysisResult) -> Dict[str, Any]:
    return build_ai_context(df, analysis.profile, {"issues": analysis.issues}, analysis.stats, analysis.charts)


def create_analysis_project(filename: str, df: pd.DataFrame, analysis: AnalysisResult, insights: str) -> Dict[str, Any]:
    project = AnalysisProject(
        name=Path(filename).stem.replace("_", " ").replace("-", " ") or "Analysis",
        filename=filename,
        created_at=datetime.now().astimezone().isoformat(),
        rows=len(df),
        columns=len(df.columns),
        status="complete",
        profile=analysis.profile,
        issues=analysis.issues,
        issue_details=describe_issues(df, analysis.issues),
        stats=analysis.stats,
        charts=analysis.charts,
        insights=insights,
    )
    return project.to_dict()
