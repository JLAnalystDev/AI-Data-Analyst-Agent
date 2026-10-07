from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from .planner import AnalysisPlan


_COLUMN_ARGS = ("date_col", "category_col", "dimension_col", "column", "metric_col", "value_col")


def dataset_id(df: pd.DataFrame) -> str:
    """Return a stable, deterministic fingerprint for a DataFrame.

    Uses shape, dtypes, and a bounded per-column sample so the identifier is
    cheap to compute and does not require embedding the full dataset.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("dataset_id expects a pandas DataFrame")
    hasher = hashlib.sha256()
    hasher.update(repr(df.shape).encode("utf-8"))
    for column in df.columns:
        try:
            sample = "|".join(str(value)[:64] for value in df[column].head(200).tolist())
        except Exception:
            sample = ""
        hasher.update(repr((str(column), str(df[column].dtype), sample)).encode("utf-8"))
    return hasher.hexdigest()[:16]


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class EvidenceRecord:
    """A single analytical claim paired with the deterministic evidence behind it."""

    claim: str
    tool: str
    parameters: Dict[str, Any]
    columns: List[str]
    rows_analyzed: int
    dataset_id: str
    run_id: str
    result: Dict[str, Any]
    statistics: Dict[str, Any]
    timestamp: str
    limitations: List[str]
    source: str = "deterministic_python"
    step_id: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            field_name: getattr(self, field_name)
            for field_name in (
                "claim", "tool", "parameters", "columns", "rows_analyzed",
                "dataset_id", "run_id", "result", "statistics", "timestamp",
                "limitations", "source", "step_id",
            )
        }


@dataclass
class EvidenceLedger:
    """Ordered collection of every claim produced by a run and its evidence."""

    dataset_id: str
    run_id: str
    records: List[EvidenceRecord] = field(default_factory=list)

    def record(
        self,
        claim: str,
        tool: str,
        parameters: Dict[str, Any],
        columns: List[str],
        rows_analyzed: int,
        result: Dict[str, Any],
        statistics: Dict[str, Any],
        timestamp: str,
        limitations: List[str],
        step_id: Optional[str] = None,
    ) -> None:
        self.records.append(
            EvidenceRecord(
                claim=claim,
                tool=tool,
                parameters=parameters,
                columns=columns,
                rows_analyzed=rows_analyzed,
                dataset_id=self.dataset_id,
                run_id=self.run_id,
                result=result,
                statistics=statistics,
                timestamp=timestamp,
                limitations=limitations,
                step_id=step_id,
            )
        )

    def as_dicts(self) -> List[Dict[str, Any]]:
        return [record.as_dict() for record in self.records]

    def to_prompt_block(self) -> str:
        """Render the ledger for an LLM so it interprets claims, not raw data."""
        lines = ["Each claim below is paired with its deterministic evidence. Do not invent numbers.",
                 "Claims must be derived only from the evidence lines provided."]
        for index, record in enumerate(self.records, start=1):
            lines.append(f"{index}) CLAIM: {record.claim}")
            lines.append(f"   - tool: {record.tool}")
            lines.append(f"   - parameters: {record.parameters}")
            lines.append(f"   - columns: {record.columns}")
            lines.append(f"   - rows analyzed: {record.rows_analyzed}")
            lines.append(f"   - result: {record.result}")
            lines.append(f"   - statistics: {record.statistics}")
            lines.append(f"   - source: {record.source}")
            if record.limitations:
                lines.append(f"   - limitations: {record.limitations}")
        return "\n".join(lines)


def build_evidence_ledger(
    df: pd.DataFrame,
    goal: str,
    plan: AnalysisPlan,
    steps: List[Dict[str, Any]],
    dataset_id: str,
    run_id: str,
) -> EvidenceLedger:
    """Distil structured evidence for every successful, evidence-bearing step."""
    ledger = EvidenceLedger(dataset_id=dataset_id, run_id=run_id)
    timestamp = datetime.now(timezone.utc).isoformat()
    for step in steps:
        evidence = step.get("evidence")
        if step.get("status") != "success" or evidence is None:
            continue
        arguments = step.get("arguments") or {}
        columns = [arguments[arg] for arg in _COLUMN_ARGS if arguments.get(arg)]
        metadata = step.get("result_metadata") or {}
        for key in ("dimension", "metric", "metric_col"):
            value = metadata.get(key)
            if value and value not in columns and value in df.columns:
                columns.append(value)
        ledger.record(
            claim=evidence.get("summary", ""),
            tool=step.get("tool"),
            parameters={key: value for key, value in arguments.items() if key != "metadata"},
            columns=columns,
            rows_analyzed=_rows_analyzed(step, df),
            result=step.get("result_data") or {},
            statistics=_statistics(step.get("tool"), step.get("result_data") or {}),
            timestamp=timestamp,
            limitations=list(evidence.get("limitations") or []),
            step_id=step.get("step_id"),
        )
    return ledger


def _rows_analyzed(step: Dict[str, Any], df: pd.DataFrame) -> int:
    tool = step.get("tool")
    data = step.get("result_data") or {}
    metadata = step.get("result_metadata") or {}

    if tool == "missingness_impact":
        return int((data.get("affected_rows") or 0) + (data.get("present_rows") or 0))
    if tool == "profile_dataset":
        rows = data.get("rows")
        return int(rows) if rows is not None else int(len(df))
    if tool in {"aggregate_by_category", "contribution_analysis"}:
        return int(len(df))
    for key in ("records_analyzed", "records"):
        if metadata.get(key) is not None:
            return int(metadata[key])
    return int(len(df))


def _statistics(tool: Optional[str], data: Dict[str, Any]) -> Dict[str, Any]:
    if tool == "time_series_analysis":
        totals = data.get("monthly_totals") or {}
        if len(totals) >= 2:
            periods = list(totals.keys())
            first_value = float(totals[periods[0]])
            last_value = float(totals[periods[-1]])
            change = last_value - first_value
            change_pct = (change / abs(first_value) * 100) if first_value else None
            return {"first_period": periods[0], "last_period": periods[-1], "first_value": first_value, "last_value": last_value, "change": change, "change_pct": change_pct}
        return {}
    if tool == "detect_trend_periods":
        return {"largest_decline": data.get("largest_decline") or {}, "largest_increase": data.get("largest_increase") or {}}
    if tool == "contribution_analysis":
        contributions = data.get("contributions") or []
        top = contributions[0] if contributions else {}
        stats: Dict[str, Any] = {
            "basis": data.get("basis"),
            "top_contributor": top,
        }
        # Surface ranking/share fields at the top level so claim validation
        # can adjudicate ranking and percentage statements directly.
        if isinstance(top, dict):
            if top.get("group") is not None:
                stats["top_group"] = top.get("group")
            for key in ("contribution_pct", "change_pct", "share_pct", "value", "change"):
                if top.get(key) is not None:
                    stats[key] = top.get(key)
        if isinstance(top, dict) and top.get("contribution_pct") is not None:
            stats["top_share_pct"] = top.get("contribution_pct")
        for key in ("total_change", "change_pct", "window"):
            if data.get(key) is not None:
                stats[key] = data.get(key)
        return stats
    if tool == "missingness_impact":
        return {key: data.get(key) for key in ("affected_rows", "present_rows", "difference", "difference_pct")}
    if tool == "correlation_analysis":
        pairs = data.get("pairs") or []
        bounded = [
            {key: pair.get(key) for key in ("left", "right", "r", "direction", "p_value", "n")}
            for pair in pairs[:25]
            if isinstance(pair, dict)
        ]
        stats = {"pairs_count": len(pairs), "top_pair": pairs[0] if pairs else None, "pairs": bounded}
        if bounded and bounded[0].get("r") is not None:
            stats["r"] = bounded[0].get("r")
        return stats
    if tool == "aggregate_metric":
        return {"aggregation": data.get("aggregation"), "value": data.get("value")}
    if tool == "aggregate_by_category":
        ordered = list((data or {}).items())
        if ordered:
            total = sum(float(value) for _, value in ordered)
            top_value = float(ordered[0][1])
            return {
                "groups": len(ordered),
                "top_group": ordered[0][0],
                "top_value": top_value,
                "total": total,
                "top_share_pct": (top_value / total * 100) if total else 0.0,
            }
        return {}
    return {}