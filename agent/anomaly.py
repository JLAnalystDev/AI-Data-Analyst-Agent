from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from analyzer.anomaly import (
    ALLOWED_METHODS,
    MAX_ANOMALIES_DEFAULT,
    detect_anomalies,
)
from .evidence import EvidenceLedger, dataset_id, new_run_id


class AnomalyEngine:
    """Deterministic anomaly detection with an evidence-backed reporting envelope."""

    def __init__(
        self,
        max_anomalies: int = MAX_ANOMALIES_DEFAULT,
        methods: Optional[List[str]] = None,
    ) -> None:
        self.max_anomalies = max(1, int(max_anomalies))
        self.methods = [str(method) for method in (methods or ALLOWED_METHODS)]

    def detect(
        self,
        df: pd.DataFrame,
        value_cols: Optional[List[str]] = None,
        date_col: Optional[str] = None,
        methods: Optional[List[str]] = None,
        max_anomalies: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("AnomalyEngine.detect expects a pandas DataFrame")
        effective_methods = [str(method) for method in (methods or self.methods)]
        effective_max = max(1, int(max_anomalies if max_anomalies is not None else self.max_anomalies))

        result = detect_anomalies(
            df,
            value_cols=value_cols,
            date_col=date_col,
            methods=effective_methods,
            max_anomalies=effective_max,
        )

        run_identifier = new_run_id()
        dataset_identifier = dataset_id(df)
        timestamp = datetime.now(timezone.utc).isoformat()
        ledger = EvidenceLedger(dataset_id=dataset_identifier, run_id=run_identifier)
        summary_lines = []
        for number, finding in enumerate(result["findings"], start=1):
            ledger.record(
                claim=finding["explanation"],
                tool="anomaly_detection",
                parameters={
                    "position": finding["position"],
                    "method": finding["method"],
                    "column": finding["column"],
                    "date": finding["date"],
                },
                columns=[finding["column"]],
                rows_analyzed=int(len(df)),
                result={**finding},
                statistics={
                    "deviation": finding["deviation"],
                    "severity": finding["severity"],
                },
                timestamp=timestamp,
                limitations=list(finding["limitations"]),
                step_id=f"anomaly-{number}",
            )
            summary_lines.append(f"{number}. {finding['explanation']}")

        summary = (
            "\n".join(summary_lines)
            if summary_lines
            else result["summary"]
        )

        return {
            "status": "success",
            "run_id": run_identifier,
            "dataset_id": dataset_identifier,
            "generated_at": timestamp,
            "method": "deterministic_anomaly_detection",
            "value_cols": result["value_cols"],
            "date_col": result["date_col"],
            "methods": result["methods"],
            "findings": result["findings"],
            "findings_by_column": result["findings_by_column"],
            "findings_by_method": result["findings_by_method"],
            "total_anomalies": result["total_anomalies"],
            "summary": summary,
            "anomaly_vs_error": result["anomaly_vs_error"],
            "method_explanations": result["method_explanations"],
            "limitations": list(result["limitations"]),
            "evidence_ledger": ledger.as_dicts(),
        }