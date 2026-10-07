import pandas as pd
import pytest

from agent.anomaly import AnomalyEngine
from agent.chat_analyst import ChatAnalyst
from agent.forecast import ForecastEngine
from agent.tool_registry import ToolRegistry
from analyzer.forecast import BASELINE_METHODS, run_forecast


def _trend_df() -> pd.DataFrame:
    values = [100.0 + 4.0 * i + (i % 3) for i in range(36)]
    return pd.DataFrame(
        {"Date": pd.date_range("2022-01-31", periods=36, freq="ME"), "Sales": values}
    )


def _seasonal_df() -> pd.DataFrame:
    values = [100.0 + 10.0 * (i % 12) for i in range(36)]
    return pd.DataFrame(
        {"Date": pd.date_range("2022-01-31", periods=36, freq="ME"), "Sales": values}
    )


def _gapped_df() -> pd.DataFrame:
    dates = pd.date_range("2024-01-31", periods=12, freq="ME")
    dates = [stamp for index, stamp in enumerate(dates) if index != 3]
    values = [100.0 + i for i in range(len(dates))]
    return pd.DataFrame({"Date": dates, "Sales": values})


def _irregular_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=20, freq="5D"),
            "Sales": [100.0 + 3.0 * i for i in range(20)],
        }
    )


def _loop_df() -> pd.DataFrame:
    months = ["2024-01-05", "2024-02-05", "2024-03-05"] * 10
    sales = [200.0, 150.0, 110.0] * 10
    region = ["West"] * 20 + ["East"] * 5 + ["North"] * 5
    return pd.DataFrame(
        {
            "Order Date": pd.to_datetime(months),
            "Region": region,
            "Sales": sales,
            "Profit": [value * 0.2 for value in sales],
            "Units": [value + 2.0 for value in sales],
            "Bonus": [100.0] * 10 + [220.0] * 19 + [10000.0],
            "Notes": [None] * 5 + ["ok"] * 25,
        }
    )


def test_naive_forecast_equals_last_value():
    df = _trend_df()
    result = run_forecast(df, method="naive", horizon=2)

    last = float(df["Sales"].iloc[-1])
    assert result["forecast"][0]["value"] == pytest.approx(last)
    assert result["forecast"][1]["value"] == pytest.approx(last)
    assert result["best_model"] == "naive"


def test_moving_average_forecast_equals_trailing_mean():
    df = _trend_df()
    result = run_forecast(df, method="moving_average", moving_average_window=4, horizon=1)

    expected = float(df["Sales"].tail(4).mean())
    assert result["forecast"][0]["value"] == pytest.approx(expected)
    assert result["best_model"] == "moving_average"


def test_seasonal_naive_forecast_matches_last_year_same_month():
    df = _seasonal_df()
    result = run_forecast(df, method="seasonal_naive", horizon=2)

    assert result["forecast"][0]["value"] == pytest.approx(float(df["Sales"].iloc[-12]))
    assert result["forecast"][1]["value"] == pytest.approx(float(df["Sales"].iloc[-11]))
    assert result["best_model"] == "seasonal_naive"


def test_auto_columns_detect_frequency_and_seasonality():
    result = run_forecast(_seasonal_df())

    assert result["value_col"] == "Sales"
    assert result["date_col"] == "Date"
    assert result["frequency"] == "monthly"
    assert result["season_length"] == 12
    assert result["time_checks"]["seasonality"]["detected"] is True


def test_trend_check_detects_increasing_series():
    result = run_forecast(_trend_df())

    assert result["time_checks"]["trend"]["detected"] is True
    assert result["time_checks"]["trend"]["direction"] == "increasing"


def test_backtest_validation_is_reported():
    result = run_forecast(_seasonal_df())

    assert result["validation"]["origins"] > 0
    assert result["validation"]["steps"] >= 1
    assert result["best_model"] in BASELINE_METHODS
    assert result["baselines"][result["best_model"]]["selected"] is True
    for method in BASELINE_METHODS:
        assert "rmse" in result["baselines"][method]


def test_intervals_widen_with_horizon():
    result = run_forecast(_seasonal_df(), horizon=6)

    widths = [point["upper"] - point["lower"] for point in result["forecast"]]
    assert len(widths) == 6
    assert widths[-1] > widths[0]
    for point in result["forecast"]:
        assert point["lower"] < point["value"] < point["upper"]


def test_missing_period_is_detected_and_filled():
    result = run_forecast(_gapped_df())

    assert result["gap_count"] == 1
    assert result["missing_periods"][0]["date"].startswith("2024-04")
    assert result["filled_missing"] is True
    assert result["n_series"] == 12
    assert result["n_observed"] == 11
    assert any("interpolation" in limitation for limitation in result["limitations"])


def test_irregular_spacing_is_handled():
    result = run_forecast(_irregular_df())

    assert result["frequency"] is None
    assert result["season_length"] is None
    assert result["forecast"]
    assert any("regular frequency" in limitation for limitation in result["limitations"])


def test_forecast_includes_uncertainty():
    result = run_forecast(_seasonal_df(), horizon=1)

    point = result["forecast"][0]
    assert point["date"]
    assert point["lower"] is not None
    assert point["upper"] is not None
    assert result["uncertainty"]


def test_determinism():
    first = run_forecast(_seasonal_df(), horizon=4)
    second = run_forecast(_seasonal_df(), horizon=4)

    assert [p for p in first["forecast"]] == [p for p in second["forecast"]]
    assert first["best_model"] == second["best_model"]


def test_engine_envelope_ties_to_evidence_ledger():
    result = ForecastEngine(horizon=3).forecast(_seasonal_df())

    assert result["status"] == "success"
    assert result["run_id"]
    assert result["dataset_id"]
    assert result["method"] == "deterministic_forecasting"
    assert len(result["forecast"]) == 3
    assert len(result["evidence_ledger"]) == 3
    record = result["evidence_ledger"][0]
    assert record["tool"] == "forecast_analysis"
    assert record["step_id"] == "forecast-1"
    assert "interval" in record["claim"]
    assert record["result"]

    assert result["frequency"] == "monthly"
    assert result["season_length"] == 12


def test_registry_tool_runs_forecast():
    outcome = ToolRegistry().execute(
        "forecast_analysis", _seasonal_df(), {"value_col": "Sales", "date_col": "Date"}
    )

    assert outcome["status"] == "success"
    assert outcome["data"]["forecast"]
    assert outcome["data"]["best_model"] in BASELINE_METHODS
    assert outcome["metadata"]["frequency"] == "monthly"
    assert outcome["metadata"]["value_col"] == "Sales"
    assert outcome["metadata"]["source"] == "deterministic_python"


def test_registry_tool_validates_arguments():
    registry = ToolRegistry()
    df = _seasonal_df()

    outcome = registry.execute("forecast_analysis", df, {})
    assert outcome["status"] == "error"

    outcome = registry.execute("forecast_analysis", df, {"value_col": "Missing"})
    assert outcome["status"] == "error"

    text_df = pd.DataFrame({"Date": df["Date"], "Sales": df["Sales"].astype(str)})
    outcome = registry.execute("forecast_analysis", text_df, {"value_col": "Sales"})
    assert outcome["status"] == "error"

    outcome = registry.execute(
        "forecast_analysis", df, {"value_col": "Sales", "date_col": "Missing"}
    )
    assert outcome["status"] == "error"

    outcome = registry.execute(
        "forecast_analysis", df, {"value_col": "Sales", "method": "not_a_method"}
    )
    assert outcome["status"] == "error"

    outcome = registry.execute("forecast_analysis", df, {"value_col": "Sales", "horizon": 0})
    assert outcome["status"] == "error"

    outcome = registry.execute("forecast_analysis", df, {"value_col": "Sales", "horizon": 25})
    assert outcome["status"] == "error"

    outcome = registry.execute(
        "forecast_analysis", df, {"value_col": "Sales", "moving_average_window": 1}
    )
    assert outcome["status"] == "error"


def test_registry_listing_contains_forecast_tool():
    tools = ToolRegistry().list_tools()
    metadata = next(tool for tool in tools if tool["name"] == "forecast_analysis")

    assert "value_col" in metadata["input_schema"]["required"]
    assert "horizon" in metadata["input_schema"]["properties"]


def test_chat_routes_forecast_question_to_forecaster():
    card = ChatAnalyst().ask_goal(_seasonal_df(), "What will sales be next month?")

    assert card["trace"]["tool"] == "forecast_analysis"
    assert card["forecast"]
    assert card["best_model"] in BASELINE_METHODS
    assert card["validation"]["note"]
    assert card["uncertainty"]


def test_chat_routes_prediction_question_to_forecaster():
    card = ChatAnalyst().ask_goal(_trend_df(), "Predict sales for the next period.")

    assert card["trace"]["tool"] == "forecast_analysis"
    assert card["forecast"]


def test_chat_forecast_with_text_only_data_is_safe():
    df = pd.DataFrame({"Name": ["a", "b", "c"], "Tag": ["x", "y", "z"]})

    card = ChatAnalyst().ask_goal(df, "Forecast sales.")

    assert card["trace"]["tool"] == "forecast_analysis"
    assert card["forecast"] == []
    assert "No numeric value column" in card["answer"]


def test_chat_regressions_still_route_correctly():
    chat = ChatAnalyst()

    anomaly = chat.ask_goal(_loop_df(), "Are there any anomalies in Profit?")
    assert anomaly["trace"]["tool"] == "anomaly_detection"
    assert anomaly["findings"]

    insights = chat.ask_goal(_loop_df(), "What are the most interesting insights?")
    assert insights["trace"]["tool"] == "insight_discovery"
    assert insights["insights"]

    diagnosis = chat.ask_goal(_loop_df(), "Why did sales decline?")
    assert diagnosis["trace"]["tool"] == "agent_loop"
    assert diagnosis["plan"]