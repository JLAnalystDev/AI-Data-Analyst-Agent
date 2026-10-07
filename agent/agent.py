from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .tool_registry import ToolRegistry
from .query_intent import QueryIntent
from .semantic import SemanticResolver


class DataAgent:
    """Natural-language router that chooses a deterministic analytical tool."""

    def __init__(self) -> None:
        self.registry = ToolRegistry()

    def run_query(self, df: pd.DataFrame, query: str) -> Dict[str, Any]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("DataAgent expects a pandas DataFrame")

        started = time.perf_counter()
        intent = self._detect_intent(query)
        tool_name = self._tool_name(intent)
        tool = self._select_tool(tool_name, df)

        if tool is None:
            return {
                "status": "error",
                "tool": None,
                "data": {},
                "metadata": {"intent": intent.value},
                "errors": ["No matching analytical tool was found for the request."],
            }

        params = self._extract_parameters(df, query, intent)
        if intent in {QueryIntent.AGGREGATE_METRIC, QueryIntent.GROUPED_ANALYSIS} and params.get("validation_error"):
            return {
                "status": "error",
            "tool": tool_name,
                "data": {},
                "metadata": params["metadata"],
                "errors": [params["validation_error"]],
            }
        result = tool["handler"](df, **params)
        result.setdefault("metadata", {})
        result["metadata"].update({"intent": intent.value, "execution_time": time.perf_counter() - started})
        return result

    def _detect_intent(self, query: str) -> QueryIntent:
        lowered = query.lower()
        if any(word in lowered for word in ("correlat", "relationship between variables", "related")):
            return QueryIntent.CORRELATION_ANALYSIS
        if "affect" in lowered and self._requested_dimension(lowered) is None:
            return QueryIntent.CORRELATION_ANALYSIS
        if any(word in lowered for word in ("significant", "significance", "anova", "t-test", "difference between", "affect")) or ("compare" in lowered and " across " in f" {lowered} "):
            return QueryIntent.INFERENTIAL_ANALYSIS
        if any(word in lowered for word in ("monthly", "quarter", "time series", "growth over time", "trend")):
            return QueryIntent.TIME_SERIES_ANALYSIS
        if "profile" in lowered or "overview" in lowered:
            return QueryIntent.DATA_PROFILE
        if "quality" in lowered or "missing" in lowered or "duplicate" in lowered:
            return QueryIntent.DATA_QUALITY
        has_aggregation = any(word in lowered for word in ("average", "mean", "total", "sum", "maximum", "minimum", "median", "count"))
        has_dimension = self._requested_dimension(lowered) is not None
        has_group_language = any(word in lowered for word in ("highest", "lowest", "top", "best", "worst", "group", "state", "higher", "compare"))
        if has_aggregation and not has_dimension and not has_group_language:
            return QueryIntent.AGGREGATE_METRIC
        if has_dimension and (has_group_language or has_aggregation):
            return QueryIntent.GROUPED_ANALYSIS
        if "stat" in lowered or "summary" in lowered or "descriptive" in lowered:
            return QueryIntent.AGGREGATE_METRIC
        if "chart" in lowered or "visual" in lowered or "plot" in lowered:
            return QueryIntent.DATA_PROFILE
        return QueryIntent.DATA_PROFILE

    @staticmethod
    def _tool_name(intent: QueryIntent) -> str:
        return {
            QueryIntent.DATA_PROFILE: "profile_dataset",
            QueryIntent.DATA_QUALITY: "quality_check",
            QueryIntent.AGGREGATE_METRIC: "aggregate_metric",
            QueryIntent.GROUPED_ANALYSIS: "aggregate_by_category",
            QueryIntent.CORRELATION_ANALYSIS: "correlation_analysis",
            QueryIntent.INFERENTIAL_ANALYSIS: "inferential_analysis",
            QueryIntent.TIME_SERIES_ANALYSIS: "time_series_analysis",
        }[intent]

    def _select_tool(self, intent: str, df: pd.DataFrame):
        return self.registry.get_tool(intent)

    def _extract_parameters(self, df: pd.DataFrame, query: str, intent: str) -> Dict[str, Any]:
        params: Dict[str, Any] = {}

        if intent == QueryIntent.AGGREGATE_METRIC:
            return self._resolve_metric_query(df, query)
        if intent == QueryIntent.GROUPED_ANALYSIS:
            return self._resolve_group_query(df, query)

        if intent == QueryIntent.TIME_SERIES_ANALYSIS:
            time_match = SemanticResolver(df).resolve_time_dimension(query)
            params["date_col"] = time_match.column if time_match else None
            params["value_col"] = next((col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])), None)

        return params

    def _resolve_metric_query(self, df: pd.DataFrame, query: str) -> Dict[str, Any]:
        lowered = query.lower()
        metric_concept = self._requested_metric(lowered)
        aggregation = self._requested_aggregation(lowered)
        metric, matched = self._select_metric(df, metric_concept, lowered)
        metadata = {"metric": metric, "aggregation": aggregation, "records_analyzed": int(len(df))}
        if not matched or not metric:
            return {"validation_error": f"I cannot determine the requested {metric_concept or 'numeric metric'} because the dataset does not contain a matching numeric field.", "metadata": metadata}
        return {"metric_col": metric, "aggregation": aggregation, "metadata": metadata}

    def _resolve_group_query(self, df: pd.DataFrame, query: str) -> Dict[str, Any]:
        """Resolve and validate dimension, metric, aggregation, ordering, and limit."""
        lowered = query.lower()
        dimension_concept = self._requested_dimension(lowered)
        metric_concept = self._requested_metric(lowered)
        aggregation = "mean" if "average" in lowered or "mean" in lowered else "sum"
        sort_order = "ascending" if "lowest" in lowered or "smallest" in lowered else "descending"
        metadata: Dict[str, Any] = {
            "dimension": dimension_concept,
            "metric": metric_concept,
            "aggregation": aggregation,
            "sort": "Ascending" if sort_order == "ascending" else "Descending",
            "limit": 1 if any(word in lowered for word in ("highest", "lowest", "top", "best", "worst")) else None,
        }

        if not dimension_concept:
            metadata["validation"] = {"dimension_match": False, "metric_match": False, "reasonable_group_count": False, "high_cardinality_warning": False}
            return {"validation_error": "I cannot determine the requested grouping dimension from the question. Please name a business dimension such as region, category, or customer.", "metadata": metadata}

        dimension, dimension_match = self._select_dimension(df, dimension_concept, lowered)
        metric, metric_match = self._select_metric(df, metric_concept, lowered)
        metadata.update({"dimension": dimension, "metric": metric})
        if not dimension_match:
            metadata["validation"] = {"dimension_match": False, "metric_match": metric_match, "reasonable_group_count": False, "high_cardinality_warning": False}
            return {"validation_error": f"I cannot determine the requested {dimension_concept} because the dataset does not contain a matching field.", "metadata": metadata}
        if not metric_match:
            metadata["validation"] = {"dimension_match": True, "metric_match": False, "reasonable_group_count": False, "high_cardinality_warning": False}
            return {"validation_error": f"I cannot determine the requested {metric_concept} because the dataset does not contain a matching numeric field.", "metadata": metadata}

        group_count = int(df[dimension].nunique(dropna=False))
        high_cardinality = self._is_identifier_like(dimension, df[dimension])
        reasonable = group_count > 0 and (group_count <= max(50, int(len(df) * 0.2)) or dimension_concept in {"country", "customer"})
        metadata.update({"groups": group_count, "groups_analyzed": group_count})
        metadata["validation"] = {"dimension_match": True, "metric_match": True, "reasonable_group_count": reasonable, "high_cardinality_warning": high_cardinality}
        if high_cardinality and not self._explicit_column_request(lowered, dimension):
            return {"validation_error": f"The selected dimension '{dimension}' looks like an identifier and is not suitable for this business grouping. Please name the intended business dimension.", "metadata": metadata}
        if not reasonable:
            return {"validation_error": f"The selected dimension '{dimension}' produces {group_count:,} groups, which is suspicious for this query. Please name a lower-cardinality business dimension.", "metadata": metadata}

        return {
            "category_col": dimension,
            "value_col": metric,
            "aggregation": aggregation,
            "sort_order": sort_order,
            "limit": metadata["limit"],
            "metadata": metadata,
        }

    @staticmethod
    def _requested_aggregation(query: str) -> str:
        mappings = (
            ("average", "mean"), ("mean", "mean"), ("total", "sum"), ("sum", "sum"),
            ("maximum", "max"), ("highest", "max"), ("minimum", "min"), ("lowest", "min"),
            ("median", "median"), ("count", "count"),
        )
        for phrase, aggregation in mappings:
            if phrase in query:
                return aggregation
        return "sum"

    @staticmethod
    def _normalise(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    def _requested_dimension(self, query: str) -> Optional[str]:
        concepts = {
            "region": ("region", "territory", "area", "geography"),
            "category": ("category", "class"),
            "segment": ("segment",),
            "market": ("market",),
            "country": ("country", "nation"),
            "department": ("department", "division"),
            "state": ("state", "province"),
            "customer": ("customer", "client", "account"),
            "product": ("product", "item", "sku"),
        }
        matches = [(match.start(), concept) for concept, aliases in concepts.items() for alias in aliases for match in re.finditer(rf"\b{alias}s?\b", query)]
        return min(matches)[1] if matches else None

    def _requested_metric(self, query: str) -> Optional[str]:
        concepts = {
            "profit": ("profit", "earnings", "margin"),
            "sales": ("sales", "revenue", "turnover"),
            "quantity": ("quantity", "units", "volume"),
            "discount": ("discount", "markdown", "rebate"),
            "cost": ("cost", "expense"),
            "amount": ("amount", "value"),
        }
        matches = [(match.start(), concept) for concept, aliases in concepts.items() for alias in aliases for match in re.finditer(rf"\b{alias}s?\b", query)]
        return min(matches)[1] if matches else None

    def _select_dimension(self, df: pd.DataFrame, concept: str, query: str) -> Tuple[Optional[str], bool]:
        try:
            match = SemanticResolver(df).resolve_dimension(concept, query)
            if self._explicit_column_request(query, match.column):
                return match.column, True
            if not self._is_identifier_like(match.column, df[match.column]):
                return match.column, True
        except ValueError:
            return None, False

        candidates: List[Tuple[int, str]] = []
        for column in df.columns:
            normalized = self._normalise(str(column))
            if concept == normalized or concept in normalized.split():
                score = 100 if normalized == concept else 80
                if self._is_identifier_like(str(column), df[column]):
                    score -= 40
                candidates.append((score, str(column)))
        if concept == "state":
            candidates.extend((75, str(column)) for column in df.columns if "state" in self._normalise(str(column)) and not self._is_identifier_like(str(column), df[column]))
        if concept == "customer":
            candidates.extend((70, str(column)) for column in df.columns if "customer" in self._normalise(str(column)))
        if concept == "product":
            candidates.extend((70, str(column)) for column in df.columns if "product" in self._normalise(str(column)))
        explicit = [column for _, column in candidates if self._explicit_column_request(query, column)]
        if explicit:
            return explicit[0], True
        return (max(candidates, default=(0, None))[1], True) if candidates else (None, False)

    def _select_metric(self, df: pd.DataFrame, concept: Optional[str], query: str) -> Tuple[Optional[str], bool]:
        if not concept:
            return None, False
        try:
            match = SemanticResolver(df).resolve_metric(concept, query)
            return match.column, True
        except ValueError:
            return None, False

        candidates = []
        for column in df.select_dtypes(include="number").columns:
            normalized = self._normalise(str(column))
            if concept == normalized or concept in normalized.split() or (concept == "revenue" and "sales" in normalized) or (concept == "cost" and "cost" in normalized):
                candidates.append((100 if normalized == concept else 80, str(column)))
        explicit = [column for _, column in candidates if self._explicit_column_request(query, column)]
        if explicit:
            return explicit[0], True
        return (max(candidates, default=(0, None))[1], True) if candidates else (None, False)

    def _explicit_column_request(self, query: str, column: str) -> bool:
        return self._normalise(str(column)) in self._normalise(query)

    @staticmethod
    def _is_identifier_like(column: str, series: pd.Series) -> bool:
        normalized = re.sub(r"[^a-z0-9]+", " ", column.lower()).strip()
        identifier_words = ("id", "identifier", "postal code", "zip", "invoice", "transaction", "order", "row")
        return any(word in normalized.split() or word == normalized for word in identifier_words) or (len(series) > 20 and series.nunique(dropna=True) / len(series) > 0.98)
