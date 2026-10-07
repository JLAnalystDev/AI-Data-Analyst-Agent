from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from .agent import DataAgent
from .semantic import SemanticResolver


_DIMENSION_HINTS = (
    "region", "territory", "category", "sub-category", "subcategory", "segment",
    "market", "country", "state", "city", "product", "department", "channel",
    "priority", "mode", "class", "type",
)


@dataclass
class StepContext:
    """Structured view of everything produced so far in a running plan.

    Later steps read earlier tool results from here instead of parsing
    natural-language output, which keeps chaining deterministic.
    """

    df: pd.DataFrame
    goal: str
    results: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def result(self, step_id: str) -> Dict[str, Any]:
        return self.results.get(step_id) or {}

    def data(self, step_id: str) -> Dict[str, Any]:
        return self.result(step_id).get("data") or {}

    def metadata(self, step_id: str) -> Dict[str, Any]:
        return self.result(step_id).get("metadata") or {}

    def succeeded(self, step_id: str) -> bool:
        return self.result(step_id).get("status") == "success"


@dataclass(frozen=True)
class PlanStep:
    """A single bounded tool call within an analysis plan.

    ``arguments`` supplies static arguments. ``resolver``, when present, is
    called with the current :class:`StepContext` to derive arguments from
    earlier structured results; returning ``None`` means the step is skipped.
    """

    tool: str
    arguments: Dict[str, Any]
    rationale: str
    optional: bool = False
    step_id: str = ""
    resolver: Optional[Callable[[StepContext], Optional[Dict[str, Any]]]] = None
    depends_on: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalysisPlan:
    """An ordered, bounded set of tool calls that address a goal."""

    goal: str
    kind: str
    steps: List[PlanStep] = field(default_factory=list)
    metric: Optional[str] = None
    metric_concept: Optional[str] = None


class Planner:
    """Turn a natural-language goal into a deterministic, bounded analysis plan.

    The planner is intentionally conservative. It builds a chained diagnostic
    plan only when a metric concept and a usable analytical path (time dimension
    or business dimension) are present, builds a quality-impact plan when the
    goal is about missing data, and otherwise falls back to the existing
    single-step router so ordinary questions behave exactly as before.
    """

    DIAGNOSTIC_TERMS = (
        "why", "root cause", "reason for", "what caused", "driver",
        "contributed to", "contribution to", "which dimensions",
        "declined", "decline", "dropped", "drop", "decreased", "decrease",
        "increased", "increase", "fell", "rose", "changed over time",
    )
    MISSINGNESS_TERMS = ("missing", "missingness", "null", "incomplete", "blank", "nan")

    def __init__(self, agent: DataAgent | None = None, max_dimensions: int = 2) -> None:
        self.agent = agent or DataAgent()
        self.max_dimensions = max(0, int(max_dimensions))

    def plan(self, df: pd.DataFrame, goal: str) -> AnalysisPlan:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Planner expects a pandas DataFrame")
        lowered = goal.lower()
        metric_concept = self.agent._requested_metric(lowered)

        if metric_concept:
            if self._is_missingness_goal(lowered):
                missingness_plan = self._missingness_plan(df, goal, metric_concept)
                if missingness_plan is not None:
                    return missingness_plan
            if self._is_diagnostic(lowered):
                trend_plan = self._trend_plan(df, goal, metric_concept)
                if trend_plan is not None:
                    return trend_plan
                dimension_plan = self._dimension_plan(df, goal, metric_concept)
                if dimension_plan is not None:
                    return dimension_plan
        return AnalysisPlan(goal=goal, kind="single")

    def _is_diagnostic(self, goal: str) -> bool:
        return any(term in goal for term in self.DIAGNOSTIC_TERMS)

    def _is_missingness_goal(self, goal: str) -> bool:
        return any(term in goal for term in self.MISSINGNESS_TERMS)

    def _resolve_metric_column(self, df: pd.DataFrame, goal: str, metric_concept: str) -> Optional[str]:
        try:
            return SemanticResolver(df).resolve_metric(metric_concept, goal).column
        except ValueError:
            return None

    # ------------------------------------------------------------------
    # Chained diagnostic plan: trend -> decline window -> contributors
    # ------------------------------------------------------------------

    def _trend_plan(self, df: pd.DataFrame, goal: str, metric_concept: str) -> Optional[AnalysisPlan]:
        metric = self._resolve_metric_column(df, goal, metric_concept)
        if metric is None:
            return None
        time_match = SemanticResolver(df).resolve_time_dimension(goal)
        if time_match is None:
            return None
        date_col = time_match.column

        dimensions = self._candidate_dimensions(df, metric)
        dimension = dimensions[0] if dimensions else None

        steps: List[PlanStep] = [
            PlanStep(
                tool="time_series_analysis",
                arguments={"date_col": date_col, "value_col": metric},
                rationale=f"Summarize {metric} over {date_col} to establish the time shape.",
                step_id="trend",
            ),
            PlanStep(
                tool="detect_trend_periods",
                arguments={},
                rationale="Read the time-series output to locate the sharpest decline window.",
                step_id="periods",
                resolver=self._resolve_periods,
                depends_on=("trend",),
            ),
        ]
        if dimension is not None:
            steps.append(
                PlanStep(
                    tool="contribution_analysis",
                    arguments={},
                    rationale=f"Use the detected decline window to attribute the change across {dimension}.",
                    step_id="contribution",
                    resolver=self._resolve_contribution(dimension, metric, date_col),
                    depends_on=("periods",),
                )
            )
        steps.append(
            PlanStep(
                tool="correlation_analysis",
                arguments={},
                rationale="Check relationships between numeric measures for competing explanations.",
                optional=True,
                step_id="correlation",
            )
        )
        return AnalysisPlan(goal=goal, kind="diagnostic", steps=steps, metric=metric, metric_concept=metric_concept)

    @staticmethod
    def _resolve_periods(context: StepContext) -> Optional[Dict[str, Any]]:
        metadata = context.metadata("trend")
        date_col = metadata.get("date_col")
        value_col = metadata.get("value_col")
        if not date_col or not value_col:
            return None
        return {"date_col": date_col, "value_col": value_col}

    def _resolve_contribution(
        self, dimension: str, metric: str, date_col: str
    ) -> Callable[[StepContext], Optional[Dict[str, Any]]]:
        def resolver(context: StepContext) -> Optional[Dict[str, Any]]:
            value_col = context.metadata("trend").get("value_col", metric)
            arguments: Dict[str, Any] = {"dimension_col": dimension, "value_col": value_col}
            decline = context.data("periods").get("largest_decline")
            if decline:
                arguments.update({"date_col": date_col, "start": decline["start"], "end": decline["end"]})
            return arguments

        return resolver

    # ------------------------------------------------------------------
    # Chained quality plan: quality scan -> missingness -> KPI comparison
    # ------------------------------------------------------------------

    def _missingness_plan(self, df: pd.DataFrame, goal: str, metric_concept: str) -> Optional[AnalysisPlan]:
        metric = self._resolve_metric_column(df, goal, metric_concept)
        if metric is None:
            return None
        steps = [
            PlanStep(
                tool="quality_check",
                arguments={},
                rationale="Scan the dataset for quality issues, including missingness.",
                step_id="quality",
            ),
            PlanStep(
                tool="missingness_impact",
                arguments={},
                rationale="Compare the requested metric for records affected by the highest-missingness field.",
                step_id="impact",
                resolver=self._resolve_missingness(metric),
                depends_on=("quality",),
            ),
        ]
        return AnalysisPlan(goal=goal, kind="diagnostic", steps=steps, metric=metric, metric_concept=metric_concept)

    def _resolve_missingness(self, metric: str) -> Callable[[StepContext], Optional[Dict[str, Any]]]:
        def resolver(context: StepContext) -> Optional[Dict[str, Any]]:
            column = self._highest_missing_column(context.data("quality"))
            if not column:
                return None
            return {"column": column, "metric_col": metric}

        return resolver

    @staticmethod
    def _highest_missing_column(quality_data: Dict[str, Any]) -> Optional[str]:
        best_column: Optional[str] = None
        best_pct = -1.0
        for issue in quality_data.get("issues", []) or []:
            if issue.get("type") != "missing_values":
                continue
            details = issue.get("details", {}) or {}
            for group in ("structural", "unexplained"):
                for column, info in (details.get(group) or {}).items():
                    pct = float(info.get("missing_pct", 0.0) or 0.0)
                    if pct > best_pct:
                        best_column, best_pct = column, pct
        return best_column

    # ------------------------------------------------------------------
    # Fallback dimension-only plan (no usable time column)
    # ------------------------------------------------------------------

    def _dimension_plan(self, df: pd.DataFrame, goal: str, metric_concept: str) -> Optional[AnalysisPlan]:
        metric = self._resolve_metric_column(df, goal, metric_concept)
        if metric is None:
            return None
        dimensions = self._candidate_dimensions(df, metric)
        if not dimensions:
            return None
        steps: List[PlanStep] = [
            PlanStep(
                tool="aggregate_by_category",
                arguments={
                    "category_col": dimension,
                    "value_col": metric,
                    "aggregation": "sum",
                    "sort_order": "descending",
                    "limit": None,
                },
                rationale=f"Break {metric} down by {dimension} to identify contributing groups.",
                step_id=f"group_{index}",
            )
            for index, dimension in enumerate(dimensions, start=1)
        ]
        steps.append(
            PlanStep(
                tool="correlation_analysis",
                arguments={},
                rationale="Check relationships between numeric measures for competing explanations.",
                optional=True,
                step_id="correlation",
            )
        )
        return AnalysisPlan(goal=goal, kind="diagnostic", steps=steps, metric=metric, metric_concept=metric_concept)

    def _candidate_dimensions(self, df: pd.DataFrame, metric: str) -> List[str]:
        if self.max_dimensions == 0:
            return []
        n_rows = max(len(df), 1)
        upper_bound = max(50, int(n_rows * 0.2))
        candidates: List[str] = []
        for column in df.columns:
            if str(column) == str(metric):
                continue
            if pd.api.types.is_numeric_dtype(df[column]) or pd.api.types.is_datetime64_any_dtype(df[column]):
                continue
            if DataAgent._is_identifier_like(str(column), df[column]):
                continue
            cardinality = int(df[column].nunique(dropna=True))
            if 2 <= cardinality <= upper_bound:
                candidates.append(str(column))

        def score(column: str) -> int:
            lowered = column.lower()
            for index, hint in enumerate(_DIMENSION_HINTS):
                if hint in lowered:
                    return index
            return len(_DIMENSION_HINTS)

        return sorted(candidates, key=score)[: self.max_dimensions]
