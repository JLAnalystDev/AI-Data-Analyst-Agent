from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from analyzer.forecast import DEFAULT_HORIZON, run_forecast
from .evidence import EvidenceLedger, dataset_id, new_run_id


class ForecastEngine:
    """Deterministic forecasting with validation, uncertainty, and evidence."""

    def __init__(
        self,
        horizon: int = DEFAULT_HORIZON,
        method: Optional[str] = None,
        moving_average_window: int = 4,
    ) -> None:
        self.horizon = max(1, min(int(horizon), 24))
        self.method = method
        self.moving_average_window = moving_average_window

    def forecast(
        self,
        df: pd.DataFrame,
        value_col: Optional[str] = None,
        date_col: Optional[str] = None,
        horizon: Optional[int] = None,
        method: Optional[str] = None,
        moving_average_window: Optional[int] = None,
    ) -> Dict[str, Any]:
        result = run_forecast(
            df,
            value_col=value_col,
            date_col=date_col,
            horizon=max(1, min(int(horizon if horizon is not None else self.horizon), 24)),
            method=method if method is not None else self.method,
            moving_average_window=int(
                moving_average_window
                if moving_average_window is not None
                else self.moving_average_window
            ),
        )

        run_identifier = new_run_id()
        dataset_identifier = dataset_id(df)
        timestamp = datetime.now(timezone.utc).isoformat()
        ledger = EvidenceLedger(dataset_id=dataset_identifier, run_id=run_identifier)
        for point in result["forecast"]:
            ledger.record(
                claim=(
                    f"{result['value_col']} is forecast to be {point['value']:,.2f} "
                    f"at {point['date']} (95% interval {point['lower']:,.2f} to "
                    f"{point['upper']:,.2f}) using the {result['best_model']} baseline."
                ),
                tool="forecast_analysis",
                parameters={
                    "step": point["step"],
                    "date": point["date"],
                    "value_col": result["value_col"],
                },
                columns=[result["value_col"]] if result["value_col"] else [],
                rows_analyzed=int(result.get("n_series") or result.get("n_observed") or len(df)),
                result={
                    "value": point["value"],
                    "lower": point["lower"],
                    "upper": point["upper"],
                },
                statistics={
                    "best_model": result["best_model"],
                    "validation": result["validation"]["note"],
                },
                timestamp=timestamp,
                limitations=list(result["limitations"]),
                step_id=f"forecast-{point['step']}",
            )

        return {
            "status": "success",
            "run_id": run_identifier,
            "dataset_id": dataset_identifier,
            "generated_at": timestamp,
            "method": "deterministic_forecasting",
            "value_col": result["value_col"],
            "date_col": result["date_col"],
            "frequency": result["frequency"],
            "season_length": result["season_length"],
            "horizon": result["horizon"],
            "time_checks": result["time_checks"],
            "missing_periods": result["missing_periods"],
            "gap_count": result["gap_count"],
            "filled_missing": result["filled_missing"],
            "baselines": result["baselines"],
            "best_model": result["best_model"],
            "model_selection": result["model_selection"],
            "validation": result["validation"],
            "forecast": result["forecast"],
            "summary": result["summary"],
            "uncertainty": result["uncertainty"],
            "limitations": list(result["limitations"]),
            "evidence_ledger": ledger.as_dicts(),
        }