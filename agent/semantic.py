from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass(frozen=True)
class SemanticMatch:
    concept: str
    column: str
    kind: str
    match_type: str
    confidence: float
    notes: str = ""


class SemanticResolver:
    """Resolve user concepts against a dataset schema without assuming synonyms are identical."""

    METRIC_SYNONYMS = {
        "sales": {"sales", "revenue", "gross sales", "net sales", "turnover"},
        "revenue": {"revenue", "sales", "gross sales", "net sales", "turnover"},
        "profit": {"profit", "earnings", "net profit", "margin"},
        "quantity": {"quantity", "units", "volume"},
        "discount": {"discount", "markdown", "rebate"},
        "cost": {"cost", "expense", "shipping cost"},
        "amount": {"amount", "value", "total"},
    }
    DIMENSION_SYNONYMS = {
        "region": {"region", "territory", "area", "geography"},
        "category": {"category", "product category", "class"},
        "segment": {"segment", "customer segment"},
        "market": {"market"},
        "country": {"country", "nation"},
        "department": {"department", "division"},
        "state": {"state", "province", "region/state"},
        "customer": {"customer", "client", "account"},
        "product": {"product", "item", "sku"},
    }

    def __init__(self, df: pd.DataFrame):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("SemanticResolver expects a pandas DataFrame")
        self.df = df

    @staticmethod
    def normalise(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()

    def schema(self) -> Dict[str, List[str]]:
        numeric = [str(column) for column in self.df.select_dtypes(include="number").columns]
        time_dimensions = [
            str(column)
            for column in self.df.columns
            if pd.api.types.is_datetime64_any_dtype(self.df[column])
        ]
        dimensions = [
            str(column)
            for column in self.df.columns
            if str(column) not in numeric and str(column) not in time_dimensions
        ]
        return {"metrics": numeric, "dimensions": dimensions, "time_dimensions": time_dimensions}

    def resolve_metric(self, concept: str, query: str = "") -> SemanticMatch:
        return self._resolve(concept, query, self.METRIC_SYNONYMS, "metric", numeric_only=True)

    def resolve_dimension(self, concept: str, query: str = "") -> SemanticMatch:
        return self._resolve(concept, query, self.DIMENSION_SYNONYMS, "dimension", numeric_only=False)

    def resolve_time_dimension(self, query: str = "") -> Optional[SemanticMatch]:
        candidates = [str(column) for column in self.df.columns if pd.api.types.is_datetime64_any_dtype(self.df[column])]
        if not candidates:
            return None
        explicit = [column for column in candidates if self.normalise(column) in self.normalise(query)]
        column = explicit[0] if explicit else candidates[0]
        return SemanticMatch("time", column, "time_dimension", "exact" if explicit else "inferred", 1.0 if explicit else 0.7)

    def _resolve(self, concept: str, query: str, synonyms: Dict[str, set[str]], kind: str, numeric_only: bool) -> SemanticMatch:
        concept_normalised = self.normalise(concept)
        canonical = next((key for key, aliases in synonyms.items() if concept_normalised in {self.normalise(alias) for alias in aliases}), concept_normalised)
        columns = self.schema()["metrics"] if numeric_only else self.schema()["dimensions"]
        query_normalised = self.normalise(query)

        exact = [column for column in columns if self.normalise(column) == concept_normalised]
        if exact:
            return SemanticMatch(concept, exact[0], kind, "exact", 1.0)

        candidates = []
        aliases = synonyms.get(canonical, {concept_normalised})
        for column in columns:
            normalized_column = self.normalise(column)
            for alias in aliases:
                normalized_alias = self.normalise(alias)
                if normalized_column == normalized_alias or normalized_alias in normalized_column.split():
                    candidates.append(column)
                    break

        candidates = list(dict.fromkeys(candidates))
        if not candidates:
            raise ValueError(f"No matching {kind} was found for concept '{concept}'.")
        if len(candidates) > 1:
            explicit = [column for column in candidates if self.normalise(column) in query_normalised]
            if len(explicit) == 1:
                return SemanticMatch(concept, explicit[0], kind, "explicit_related", 0.9, f"Explicitly requested {explicit[0]}; related concepts were also available.")
            raise ValueError(f"The {kind} concept '{concept}' is ambiguous across columns: {', '.join(candidates)}.")

        column = candidates[0]
        return SemanticMatch(concept, column, kind, "related_synonym", 0.75, f"Resolved '{concept}' to related column '{column}'; confirm the business definition before treating them as identical.")
