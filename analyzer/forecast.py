from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

MIN_PERIODS = 4
MIN_BACKTEST_PERIODS = 6
DEFAULT_MOVING_AVG_WINDOW = 4
DEFAULT_HORIZON = 1
MAX_HORIZON = 24
MAX_MOVING_AVG_WINDOW = 12

BASELINE_METHODS = ("naive", "seasonal_naive", "moving_average")

_BAND_RULES = {
    "daily": (1, 1),
    "weekly": (6, 8),
    "monthly": (28, 31),
    "quarterly": (89, 92),
    "yearly": (359, 367),
}
_SEASON_LENGTHS = {
    "daily": 7,
    "weekly": 52,
    "monthly": 12,
    "quarterly": 4,
    "yearly": None,
}
_FREQ_OFFSETS = {
    "daily": "D",
    "weekly": "W",
    "monthly": "ME",
    "quarterly": "QE",
    "yearly": "YE",
}

TREND_CORRELATION_THRESHOLD = 0.5
SEASONAL_AUTOCORRELATION_THRESHOLD = 0.3


def _detect_date_col(df: pd.DataFrame) -> Optional[str]:
    for column in df.columns:
        dtype = df[column].dtype
        if isinstance(dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_dtype(dtype):
            return str(column)
    return None


def _id_like_column(column: str) -> bool:
    return "id" in str(column).lower()


def _auto_value_col(df: pd.DataFrame, date_col: Optional[str]) -> Optional[str]:
    for column in df.columns:
        if column == date_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            continue
        if _id_like_column(column):
            continue
        if int(df[column].notna().sum()) < MIN_PERIODS:
            continue
        return str(column)
    return None


def _prepare(df: pd.DataFrame, value_col: str, date_col: Optional[str]) -> tuple:
    values = pd.to_numeric(df[value_col], errors="coerce")
    mask = values.notna()
    series = values[mask]
    dates: Optional[pd.Series] = None
    if date_col is not None:
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        dates = parsed[mask]
        keep = dates.notna()
        series = series[keep]
        dates = dates[keep]
        if dates.empty:
            raise ValueError(f"Date column '{date_col}' contains no parseable dates.")
        order = dates.argsort()
        series = series.iloc[order]
        dates = dates.iloc[order].reset_index(drop=True)
    return (
        [float(value) for value in series.tolist()],
        None if dates is None else pd.Series([value.normalize() for value in dates]),
    )


def _detect_frequency(dates: pd.Series) -> tuple:
    if len(dates) < 2:
        return None, None
    day_gaps = (
        dates.iloc[1:].reset_index(drop=True) - dates.iloc[:-1].reset_index(drop=True)
    ).dt.days.astype(int).tolist()
    if not day_gaps:
        return None, None
    counts = Counter()
    for gap in day_gaps:
        for label, (low, high) in _BAND_RULES.items():
            if low <= gap <= high:
                counts[label] = counts.get(label, 0) + 1
                break
    if not counts:
        return None, None
    best, best_count = max(counts.items(), key=lambda item: item[1])
    if best_count < max(1, int(0.5 * len(day_gaps))):
        return None, None
    return best, _SEASON_LENGTHS[best]


def _expected_range(dates: pd.Series, freq: str) -> pd.DatetimeIndex:
    offset = _FREQ_OFFSETS[freq]
    return pd.date_range(start=dates.iloc[0], end=dates.iloc[-1], freq=offset)


def _build_complete_series(values: List[float], dates: pd.Series, freq: Optional[str]):
    if freq is None:
        observed = pd.Series(values, index=dates)
        return observed, [], False
    expected = _expected_range(dates, freq)
    observed_set = set(dates.tolist())
    missing = []
    for position, stamp in enumerate(expected):
        if stamp not in observed_set:
            missing.append({"date": stamp.isoformat(), "position": int(position)})
    observed = pd.Series(values, index=dates)
    complete = observed.reindex(expected)
    if missing:
        complete = complete.interpolate(method="linear", limit_direction="both")
        complete = complete.ffill().bfill()
    return complete, missing, bool(missing)


def _trend_check(values: List[float]) -> Dict[str, Any]:
    if len(values) < 2:
        return {"detected": False, "direction": None, "correlation": None}
    arr = np.asarray(values, dtype=float)
    positions = np.arange(len(arr))
    if float(np.std(arr)) == 0:
        return {"detected": False, "direction": "stable", "correlation": 0.0}
    correlation = float(np.corrcoef(positions, arr)[0, 1])
    if correlation >= TREND_CORRELATION_THRESHOLD:
        direction = "increasing"
    elif correlation <= -TREND_CORRELATION_THRESHOLD:
        direction = "decreasing"
    else:
        direction = "stable"
    return {"detected": abs(correlation) >= TREND_CORRELATION_THRESHOLD, "direction": direction, "correlation": round(correlation, 4)}


def _seasonality_check(values: List[float], season: Optional[int]) -> Dict[str, Any]:
    if season is None or len(values) < season * 2:
        detected = bool(season)
        return {"detected": detected, "lag_autocorrelation": None, "note": None if detected else "history is too short or the period is yearly"}
    arr = np.asarray(values, dtype=float)
    left = arr[:-season]
    right = arr[season:]
    if float(np.std(left)) == 0 or float(np.std(right)) == 0:
        return {"detected": False, "lag_autocorrelation": None, "note": "the lag-to-lag series is constant"}
    autocorr = float(np.corrcoef(left, right)[0, 1])
    detected = autocorr > SEASONAL_AUTOCORRELATION_THRESHOLD
    return {
        "detected": detected,
        "lag_autocorrelation": round(autocorr, 4),
        "note": None,
    }


def _predict(method: str, train: List[float], horizon: int, season: Optional[int], window: int) -> Optional[List[float]]:
    if not train:
        return None
    if method == "naive":
        return [train[-1]] * horizon
    if method == "seasonal_naive":
        if season is None or len(train) < season:
            return None
        pattern = train[-season:]
        return [pattern[(step - 1) % season] for step in range(1, horizon + 1)]
    if method == "moving_average":
        window = max(1, min(window, len(train)))
        return [float(np.mean(train[-window:]))] * horizon
    return None


def _backtest(values: List[float], season: Optional[int], window: int, horizon: int) -> Optional[Dict[str, Any]]:
    n = len(values)
    min_train = max(MIN_PERIODS, season if season else MIN_PERIODS)
    max_origin = n - horizon
    if max_origin < min_train:
        return None
    num_origins = min(max(1, n // 4), max_origin - min_train + 1)
    origins = list(range(max_origin - num_origins + 1, max_origin + 1))
    per_model: Dict[str, Dict[str, Any]] = {}
    for method in BASELINE_METHODS:
        per_model[method] = {
            "squared": [[] for _ in range(horizon)],
            "absolute": [[] for _ in range(horizon)],
            "percentage": [[] for _ in range(horizon)],
            "valid_folds": 0,
        }
    for origin in origins:
        actuals = values[origin:origin + horizon]
        for method in BASELINE_METHODS:
            predictions = _predict(method, values[:origin], horizon, season, window)
            if predictions is None:
                continue
            per_model[method]["valid_folds"] += 1
            for step, (prediction, actual) in enumerate(zip(predictions, actuals), start=1):
                error = actual - prediction
                per_model[method]["squared"][step - 1].append(error * error)
                per_model[method]["absolute"][step - 1].append(abs(error))
                if actual != 0:
                    per_model[method]["percentage"][step - 1].append(abs(error) / abs(actual))
    models: Dict[str, Any] = {}
    for method, data in per_model.items():
        if data["valid_folds"] == 0:
            models[method] = {"valid": False, "reason": "insufficient history"}
            continue
        squared_all = [value for step in data["squared"] for value in step]
        absolute_all = [value for step in data["absolute"] for value in step]
        percentage_all = [value for step in data["percentage"] for value in step]
        per_step_rmse = [
            math.sqrt(float(np.mean(step_squared))) if step_squared else None
            for step_squared in data["squared"]
        ]
        models[method] = {
            "valid": True,
            "rmse": float(math.sqrt(float(np.mean(squared_all)))) if squared_all else None,
            "mae": float(float(np.mean(absolute_all))) if absolute_all else None,
            "mape": float(float(np.mean(percentage_all))) if percentage_all else None,
            "per_step_rmse": per_step_rmse,
            "origins": data["valid_folds"],
        }
    return {"origins": len(origins), "models": models}


def _select_model(
    backtest: Optional[Dict[str, Any]],
    requested: Optional[str],
    seasonality: Dict[str, Any],
    season: Optional[int],
    n: int,
) -> tuple:
    if requested is not None:
        if requested not in BASELINE_METHODS:
            raise ValueError(
                "Unsupported forecast method: "
                + requested
                + ". Supported methods: "
                + ", ".join(BASELINE_METHODS)
                + "."
            )
        return requested, "requested by the caller"
    if backtest is not None:
        available = [
            method
            for method, model in backtest["models"].items()
            if model.get("valid") and model.get("rmse") is not None
        ]
        if available:
            ranked = sorted(
                available,
                key=lambda method: (
                    backtest["models"][method]["rmse"] or math.inf,
                    backtest["models"][method]["mae"] or math.inf,
                    list(BASELINE_METHODS).index(method),
                ),
            )
            return ranked[0], "lowest backtest RMSE across expanding-origin walk-forward"
    if seasonality.get("detected") and season and n >= season:
        return "seasonal_naive", "seasonality detected; seasonal naive chosen as the safe baseline (no backtest available)"
    if n >= 1:
        return "naive", "no backtest available; naive is the minimax-safe baseline"
    raise ValueError("At least one numeric value is required to forecast.")


def _future_dates(
    last_date: pd.Timestamp,
    freq: Optional[str],
    horizon: int,
    median_gap_days: Optional[int] = None,
) -> List[str]:
    if freq and freq in _FREQ_OFFSETS:
        offset = _FREQ_OFFSETS[freq]
        stamps = list(pd.date_range(start=last_date, periods=horizon + 1, freq=offset))[1:]
    else:
        gap = max(1, int(median_gap_days or 1))
        stamps = [last_date + pd.Timedelta(days=gap * step) for step in range(1, horizon + 1)]
    return [stamp.isoformat() for stamp in stamps]


def _mad(values: List[float]) -> float:
    values = [value for value in values if value is not None]
    if not values:
        return 0.0
    median = float(np.median(values))
    return float(np.median([abs(value - median) for value in values]))


def run_forecast(
    df: pd.DataFrame,
    value_col: Optional[str] = None,
    date_col: Optional[str] = None,
    horizon: int = DEFAULT_HORIZON,
    method: Optional[str] = None,
    moving_average_window: int = DEFAULT_MOVING_AVG_WINDOW,
) -> Dict[str, Any]:
    """Produce baseline-based forecasts with backtested uncertainty and validation.

    Only strong, deterministic baselines are used (naive, seasonal naive, and a
    moving average). Every forecast is accompanied by an uncertainty interval
    and validation information derived from the uploaded data itself.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("run_forecast expects a pandas DataFrame")
    if method is not None:
        method = str(method)
    if method not in (None, *BASELINE_METHODS):
        raise ValueError(
            "Unsupported forecast method: "
            + method
            + ". Supported methods: "
            + ", ".join(BASELINE_METHODS)
            + "."
        )
    horizon = int(horizon)
    if horizon < 1 or horizon > MAX_HORIZON:
        raise ValueError(f"horizon must be between 1 and {MAX_HORIZON}.")
    moving_average_window = int(moving_average_window)
    if moving_average_window < 2 or moving_average_window > MAX_MOVING_AVG_WINDOW:
        raise ValueError(f"moving_average_window must be between 2 and {MAX_MOVING_AVG_WINDOW}.")

    resolved_date = date_col
    if resolved_date is None:
        resolved_date = _detect_date_col(df)
    if resolved_date is not None and resolved_date not in df.columns:
        raise ValueError(f"Unknown date column: {resolved_date}")

    if value_col is None:
        value_col = _auto_value_col(df, resolved_date)
    if value_col is None:
        return {
            "status": "success",
            "value_col": None,
            "date_col": resolved_date,
            "frequency": None,
            "season_length": None,
            "n_observed": int(len(df)),
            "horizon": horizon,
            "time_checks": {"trend": _trend_check([]), "seasonality": {"detected": False, "lag_autocorrelation": None, "note": "no numeric column"}},
            "missing_periods": [],
            "gap_count": 0,
            "filled_missing": False,
            "baselines": {method_name: {"valid": False, "reason": "no numeric value column"} for method_name in BASELINE_METHODS},
            "best_model": None,
            "model_selection": "No numeric value column was available, so no forecast was produced.",
            "validation": {"origins": 0, "steps": horizon, "method": "expanding-origin walk-forward", "note": "unavailable"},
            "forecast": [],
            "summary": "No numeric value column was available for forecasting.",
            "uncertainty": "No forecast was produced, so no uncertainty interval is available.",
            "limitations": ["A numeric value column is required for forecasting."],
        }
    if value_col not in df.columns:
        raise ValueError(f"Unknown value column: {value_col}")
    if not pd.api.types.is_numeric_dtype(df[value_col]):
        raise ValueError(f"Value column '{value_col}' must be numeric.")

    raw_values, date_series = _prepare(df, value_col, resolved_date)
    if len(raw_values) < MIN_PERIODS:
        return {
            "status": "success",
            "value_col": value_col,
            "date_col": resolved_date,
            "frequency": None,
            "season_length": None,
            "n_observed": len(raw_values),
            "horizon": horizon,
            "time_checks": {"trend": _trend_check(raw_values), "seasonality": {"detected": False, "lag_autocorrelation": None, "note": "too few observations"}},
            "missing_periods": [],
            "gap_count": 0,
            "filled_missing": False,
            "baselines": {method_name: {"valid": False, "reason": "too few observations"} for method_name in BASELINE_METHODS},
            "best_model": "naive" if raw_values else None,
            "model_selection": "Too few observations to backtest; using naive as the safe baseline.",
            "validation": {"origins": 0, "steps": horizon, "method": "expanding-origin walk-forward", "note": "insufficient history"},
            "forecast": [],
            "summary": "Too few observations were available for a defensible forecast.",
            "uncertainty": "No forecast interval is provided because there is too little history.",
            "limitations": ["At least four observations are required to fit any baseline."],
        }

    freq, season = (None, None)
    raw_dates: Optional[pd.Series] = date_series
    if raw_dates is not None:
        freq, season = _detect_frequency(raw_dates)

    complete, missing, filled = _build_complete_series(raw_values, raw_dates, freq) if raw_dates is not None else (pd.Series(raw_values, index=pd.RangeIndex(len(raw_values))), [], False)
    values = complete.tolist()
    n_series = len(values)
    n_observed = len(raw_values)

    trend = _trend_check(values)
    seasonality = _seasonality_check(values, season)

    backtest = _backtest(values, season if seasonality.get("detected") else season, moving_average_window, horizon)
    best_model, selection_reason = _select_model(backtest, method, seasonality, season if season else None, n_series)

    if backtest is not None and backtest["models"].get(best_model, {}).get("per_step_rmse"):
        per_step_rmse = backtest["models"][best_model]["per_step_rmse"]
    else:
        per_step_rmse = None

    last_date = raw_dates.iloc[-1] if raw_dates is not None else None
    median_gap_days = None
    if raw_dates is not None and freq is None:
        day_gaps = (
            raw_dates.iloc[1:].reset_index(drop=True) - raw_dates.iloc[:-1].reset_index(drop=True)
        ).dt.days.astype(int).tolist()
        if day_gaps:
            median_gap_days = int(float(np.median(day_gaps)))
    next_dates = (
        _future_dates(pd.Timestamp(last_date), freq, horizon, median_gap_days=median_gap_days)
        if last_date is not None
        else [None] * horizon
    )
    forecast_points: List[Dict[str, Any]] = []
    for step in range(1, horizon + 1):
        value = float(0.0)
        if best_model:
            prediction = _predict(best_model, values, horizon, season if season else None, moving_average_window)
            if prediction is None:
                break
            value = float(prediction[step - 1])
        if per_step_rmse and per_step_rmse[step - 1] is not None:
            spread = per_step_rmse[step - 1]
        else:
            spread = _mad(values)
        half_width = 1.96 * spread * math.sqrt(step)
        forecast_points.append(
            {
                "step": step,
                "date": next_dates[step - 1],
                "value": round(value, 4),
                "lower": round(value - half_width, 4),
                "upper": round(value + half_width, 4),
            }
        )

    model_meta = backtest["models"].get(best_model, {}) if backtest else {}
    rmse = model_meta.get("rmse") if model_meta else None
    mae = model_meta.get("mae") if model_meta else None
    mape = model_meta.get("mape") if model_meta else None

    baselines_out: Dict[str, Any] = {}
    if backtest:
        for method_name, model in backtest["models"].items():
            if model.get("valid"):
                baselines_out[method_name] = {
                    "rmse": model.get("rmse"),
                    "mae": model.get("mae"),
                    "mape": model.get("mape"),
                    "origins": model.get("origins"),
                    "selected": method_name == best_model,
                }
            else:
                baselines_out[method_name] = {"valid": False, "reason": model.get("reason"), "selected": method_name == best_model}
    else:
        for method_name in BASELINE_METHODS:
            baselines_out[method_name] = {"valid": False, "reason": "no backtest available", "selected": method_name == best_model}

    if mape is not None:
        validation_line = f"Best baseline: {best_model} (RMSE {rmse:.2f}, MAE {mae:.2f}, MAPE {mape:.1f}%)."
    elif rmse is not None:
        validation_line = f"Best baseline: {best_model} (RMSE {rmse:.2f}, MAE {mae:.2f})."
    elif best_model:
        validation_line = f"Best baseline: {best_model} (not backtest-validated; insufficient history)."
    else:
        validation_line = "No baseline could be fitted."

    if forecast_points:
        latest = forecast_points[-1]
        if best_model:
            summary = (
                f"{value_col} is forecast to be {latest['value']:,.2f} at {latest['date']} "
                f"using the {best_model} baseline, with a 95% interval of "
                f"{latest['lower']:,.2f} to {latest['upper']:,.2f}. {validation_line}"
            )
        else:
            summary = "No defensible forecast could be produced."
    else:
        summary = "No forecast could be produced from the available history."

    limitations = [
        "Forecasts are based on strong deterministic baselines only (naive, seasonal naive, moving average); they do not model causal drivers or exogenous factors.",
        "Uncertainty intervals reflect historical backtest error and widen with the horizon; they are not guarantees.",
        "Forecasts assume the historical pattern continues and are reliable only within the tested range.",
    ]
    if filled:
        limitations.append(
            f"{len(missing)} missing period(s) were filled by linear interpolation before forecasting; the intervals do not add error for interpolation."
        )
    if freq is None and raw_dates is not None:
        limitations.append("The date column was not recognized as a regular frequency, so seasonal aspects were not estimated and future dates use the median gap.")

    uncertainty = (
        f"Each step shows a 95% interval of {1.96:.2f}x the {best_model or 'baseline'} step error, "
        "scaled by the square root of the horizon to reflect growing uncertainty further out."
        if per_step_rmse
        else "Intervals are estimated from the historical spread because no backtest could be run."
    )

    return {
        "status": "success",
        "value_col": value_col,
        "date_col": resolved_date,
        "frequency": freq,
        "season_length": season,
        "n_observed": n_observed,
        "n_series": n_series,
        "horizon": horizon,
        "time_checks": {"trend": trend, "seasonality": seasonality},
        "missing_periods": missing,
        "gap_count": len(missing),
        "filled_missing": filled,
        "baselines": baselines_out,
        "best_model": best_model,
        "model_selection": selection_reason,
        "validation": {
            "origins": backtest["origins"] if backtest else 0,
            "steps": horizon,
            "method": "expanding-origin walk-forward",
            "note": validation_line,
        },
        "forecast": forecast_points,
        "summary": summary,
        "uncertainty": uncertainty,
        "limitations": limitations,
    }