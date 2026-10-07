from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from numbers import Number
from typing import Any, Dict, List, Optional, Sequence

from .config import get_logger

_DEFAULT_MAX_STRING = 120
_DEFAULT_MAX_ITEMS = 10
_MAX_DEPTH = 6
_REDACTED = "[REDACTED]"

_SENSITIVE_PATTERN = re.compile(
    r"|".join(
        (
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            r"\b\d{3}-\d{2}-\d{4}\b",
            r"\bsk-[A-Za-z0-9]{8,}",
            r"\bapi[_-]?key[=:\s].{6,}",
            r"\bBearer\s+[A-Za-z0-9._~+/=-]{10,}",
            r"\b[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
        )
    ),
    re.IGNORECASE,
)


def dataset_summary(df: Any, *, max_items: int = _DEFAULT_MAX_ITEMS) -> Dict[str, Any]:
    """Project a DataFrame into a log-safe description without any cell values."""
    try:
        shape = list(df.shape)
        columns = [str(column) for column in df.columns][:max_items]
        dtypes = {str(column): str(dtype) for column, dtype in df.dtypes.items()}
    except Exception:
        return {"kind": "dataframe", "shape": None}
    return {
        "kind": "dataframe",
        "shape": shape,
        "row_count": int(shape[0]) if shape else 0,
        "column_count": len(df.columns),
        "columns": columns,
        "dtypes": dtypes,
    }


def _redact_string(text: str, max_string: int) -> str:
    masked = _SENSITIVE_PATTERN.sub(_REDACTED, text)
    if len(masked) > max_string:
        masked = masked[:max_string] + "..."
    return masked


def redact_value(
    value: Any,
    *,
    max_string: int = _DEFAULT_MAX_STRING,
    max_items: int = _DEFAULT_MAX_ITEMS,
    _depth: int = 0,
) -> Any:
    """Return a log-safe, truncated form of ``value`` with sensitive tokens masked."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Number):
        return value
    if isinstance(value, str):
        return _redact_string(value, max_string)
    if _depth >= _MAX_DEPTH:
        return "[TRUNCATED]"
    try:
        import pandas as pd

        if isinstance(value, pd.DataFrame):
            return dataset_summary(value, max_items=max_items)
    except Exception:
        pass
    if isinstance(value, Mapping):
        items = list(value.items())
        if len(items) > max_items:
            out = {str(key)[:64]: redact_value(val, max_string=max_string, max_items=max_items, _depth=_depth + 1) for key, val in items[:max_items]}
            out["__omitted_keys__"] = len(items) - max_items
            return out
        return {str(key)[:64]: redact_value(val, max_string=max_string, max_items=max_items, _depth=_depth + 1) for key, val in items}
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        redacted = [redact_value(item, max_string=max_string, max_items=max_items, _depth=_depth + 1) for item in items[:max_items]]
        if len(items) > max_items:
            redacted.append({"__omitted_items__": len(items) - max_items})
        return redacted
    text = str(value)
    return _redact_string(text, max_string) if text else ""


def default_trace_logger() -> Optional[logging.Logger]:
    """Return the rotating trace logger only when the rotating handlers are active."""
    root = logging.getLogger("ai_data_analyst")
    if any(isinstance(handler, RotatingFileHandler) for handler in root.handlers):
        return get_logger("trace")
    return None


class TraceRecorder:
    """Accumulate structured analysis-run events and write them as JSON lines.

    Every event is kept in an in-memory ``events`` list (so callers and tests can
    inspect a run) and additionally written through the rotating handlers from
    ``logs.config`` when a logger is available. Payloads are redacted on write.
    """

    def __init__(self, logger: Optional[logging.Logger] = None, *, enabled: bool = True, write_events: bool = True) -> None:
        self._enabled = bool(enabled)
        self._write_events = bool(write_events)
        self._logger = logger if logger is not None else default_trace_logger()
        self.events: List[Dict[str, Any]] = []

    def emit(self, event_type: str, **payload: Any) -> Dict[str, Any]:
        if not self._enabled:
            return {}
        event: Dict[str, Any] = {
            "event": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        event.update(payload)
        self.events.append(event)
        if self._write_events and self._logger is not None:
            try:
                self._logger.info(json.dumps(event, sort_keys=True, default=str))
            except Exception:
                pass
        return event

    def start(self, run_id: str, dataset_id: str, goal: str) -> Dict[str, Any]:
        return self.emit(
            "analysis_start",
            run_id=run_id,
            dataset_id=dataset_id,
            goal=redact_value(goal, max_string=500),
        )

    def request(self, *, dataset_id: str, goal: str, route: str, tool: str | None = None, status: str | None = None, run_id: str | None = None) -> Dict[str, Any]:
        return self.emit(
            "request_routed",
            dataset_id=dataset_id,
            goal=redact_value(goal, max_string=500),
            route=route,
            tool=tool,
            status=status,
            run_id=run_id,
        )

    def plan(self, run_id: str, kind: str, steps: Sequence[Mapping[str, Any]], metric: Any = None) -> Dict[str, Any]:
        return self.emit(
            "plan",
            run_id=run_id,
            kind=kind,
            metric=metric,
            steps=[
                {
                    "step_id": step.get("step_id"),
                    "tool": step.get("tool"),
                    "rationale": redact_value(step.get("rationale"), max_string=500),
                    "optional": step.get("optional"),
                    "depends_on": list(step.get("depends_on") or []),
                }
                for step in steps
            ],
        )

    def tool_selected(self, run_id: str, step_id: str, tool: str | None, arguments: Dict[str, Any], rationale: str | None = None, index: int | None = None) -> Dict[str, Any]:
        return self.emit(
            "tool_selected",
            run_id=run_id,
            step_id=step_id,
            tool=tool,
            arguments=redact_value(arguments),
            rationale=redact_value(rationale, max_string=500),
            index=index,
        )

    def tool_result(self, run_id: str, step_id: str, tool: str | None, index: int | None, status: str, execution_time: float, errors: Sequence[str] | None = None, result_summary: Any = None) -> Dict[str, Any]:
        return self.emit(
            "tool_result",
            run_id=run_id,
            step_id=step_id,
            tool=tool,
            index=index,
            status=status,
            execution_time=round(float(execution_time or 0.0), 4),
            errors=list(errors or []),
            result_summary=redact_value(result_summary),
        )

    def validation(self, run_id: str, issues: Sequence[Any] | None = None, contradictions: Sequence[Any] | None = None, revised: bool = False) -> Dict[str, Any]:
        issues = list(issues or [])
        contradictions = list(contradictions or [])
        return self.emit(
            "validation",
            run_id=run_id,
            issue_count=len(issues),
            contradiction_count=len(contradictions),
            revised=bool(revised),
            issues=redact_value(issues),
            contradictions=redact_value(contradictions),
        )

    def self_correction(self, run_id: str, step_id: str, tool: str | None, corrections: Sequence[Mapping[str, Any]] | None = None) -> Dict[str, Any]:
        return self.emit(
            "self_correction",
            run_id=run_id,
            step_id=step_id,
            tool=tool,
            corrections=redact_value([dict(correction) for correction in corrections or []]),
        )

    def replan(
        self,
        run_id: str,
        attempt: int,
        reason: str,
        added: Sequence[str] | None = None,
        dropped: Sequence[str] | None = None,
        changed: Sequence[str] | None = None,
        trigger_codes: Sequence[str] | None = None,
    ) -> Dict[str, Any]:
        """Record a bounded replanning decision with the resulting plan diff."""
        return self.emit(
            "replan",
            run_id=run_id,
            attempt=int(attempt),
            reason=redact_value(reason, max_string=500),
            added=list(added or []),
            dropped=list(dropped or []),
            changed=list(changed or []),
            trigger_codes=list(trigger_codes or []),
        )

    def evidence(self, run_id: str, evidence: Sequence[Mapping[str, Any]] | None = None) -> Dict[str, Any]:
        evidence = [item for item in evidence or [] if isinstance(item, Mapping)]
        tools = sorted({str(item.get("tool")) for item in evidence if item.get("tool")})
        summaries = [redact_value(item.get("summary"), max_string=500) for item in evidence if item.get("summary")]
        return self.emit(
            "evidence",
            run_id=run_id,
            evidence_count=len(evidence),
            tools=tools,
            summaries=summaries[:5],
        )

    def finish(self, run_id: str, status: str, elapsed: float, steps_executed: int, max_steps: int, truncated: bool, errors: Sequence[str] | None = None, answer: str | None = None, rca_summary: str | None = None) -> Dict[str, Any]:
        return self.emit(
            "analysis_finish",
            run_id=run_id,
            status=status,
            elapsed=round(float(elapsed), 4),
            steps_executed=steps_executed,
            max_steps=max_steps,
            truncated=bool(truncated),
            errors=list(errors or []),
            answer=redact_value(answer, max_string=500) if answer else None,
            rca_summary=redact_value(rca_summary, max_string=500) if rca_summary else None,
        )

    def usage(self, usage: Mapping[str, Any]) -> Dict[str, Any]:
        return self.emit("llm_usage", **dict(usage))