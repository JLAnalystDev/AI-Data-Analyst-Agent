from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from analyzer.insights import RANKING_WEIGHTS, discover_insights
from .evidence import EvidenceLedger, dataset_id, new_run_id


class InsightEngine:
    """Deterministic autonomous insight discovery with evidence-based ranking."""

    def __init__(
        self,
        top_k: int = 10,
        weights: Dict[str, float] | None = None,
        business_context: str = "",
    ) -> None:
        self.top_k = max(1, min(20, int(top_k)))
        self.weights = dict(weights or RANKING_WEIGHTS)
        self.business_context = business_context

    def discover(
        self,
        df: pd.DataFrame,
        top_k: Optional[int] = None,
        business_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("InsightEngine.discover expects a pandas DataFrame")
        effective_top_k = max(1, min(20, int(top_k or self.top_k)))
        effective_context = business_context or self.business_context

        insights = discover_insights(
            df,
            business_context=effective_context,
            top_k=effective_top_k,
            weights=self.weights,
        )

        run_identifier = new_run_id()
        dataset_identifier = dataset_id(df)
        ledger = EvidenceLedger(dataset_id=dataset_identifier, run_id=run_identifier)
        timestamp = datetime.now(timezone.utc).isoformat()
        summary_lines = []
        for insight in insights:
            columns = [column for column in (insight.get("metric"), insight.get("dimension")) if column]
            rows = (
                insight.get("evidence", {}).get("rows_analyzed")
                or insight.get("evidence", {}).get("n")
                or insight.get("evidence", {}).get("n_rows")
                or int(len(df))
            )
            ledger.record(
                claim=insight["finding"],
                tool="insight_discovery",
                parameters={
                    "rank": insight["rank"],
                    "class": insight["class"],
                    "metric": insight["metric"],
                    "dimension": insight["dimension"],
                },
                columns=columns,
                rows_analyzed=int(rows),
                result={**insight["evidence"], "factors": insight["factors"]},
                statistics={
                    "score": insight["score"],
                    "magnitude": insight["factors"].get("magnitude"),
                    "confidence": insight["factors"].get("confidence"),
                },
                timestamp=timestamp,
                limitations=["Findings are observational associations computed from the uploaded data.",
                             "Ranking reflects the evidence-based factors; it does not assert business causality."],
                step_id=f"insight-{insight['rank']}",
            )
            summary_lines.append(f"{insight['rank']}. {insight['finding']}")

        return {
            "status": "success",
            "run_id": run_identifier,
            "dataset_id": dataset_identifier,
            "generated_at": timestamp,
            "method": "deterministic_discovery",
            "top_k": int(effective_top_k),
            "insights": insights,
            "summary": "\n".join(summary_lines) if summary_lines else "No evidence-backed insights met the ranking threshold.",
            "ranking_factors": {
                "weights": dict(self.weights),
                "minimum_score": 0.20,
            },
            "limitations": [
                "Insights are generated deterministically from the dataset and ranked on evidence-based factors.",
                "An insight ranked higher is a stronger observed pattern, not a confirmed business cause.",
            ],
            "evidence_ledger": ledger.as_dicts(),
        }