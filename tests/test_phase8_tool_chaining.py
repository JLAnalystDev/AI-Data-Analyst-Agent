import pandas as pd
import pytest

from agent.agent_loop import AgentLoop
from agent.chat_analyst import ChatAnalyst
from agent.planner import Planner
from agent.tool_registry import ToolRegistry
from analyzer.quality import missingness_impact
from analyzer.trends import contribution_analysis, detect_trend_periods


def _trend_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Region": ["West", "East", "West", "East", "West", "East"],
            "Category": ["A", "B", "A", "B", "A", "B"],
            "Sales": [100.0, 80.0, 90.0, 70.0, 60.0, 50.0],
            "Profit": [10.0, 5.0, 8.0, 4.0, 3.0, 1.0],
            "Order Date": pd.to_datetime(
                ["2024-01-05", "2024-01-20", "2024-02-05", "2024-02-20", "2024-03-05", "2024-03-20"]
            ),
        }
    )


def _missingness_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Region": ["West", "East", "West", "East", "West", "East", "West", "East"],
            "Segment": ["A", "A", None, None, "A", None, None, "A"],
            "Sales": [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0],
            "Profit": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0],
        }
    )


def test_detect_trend_periods_finds_largest_decline():
    data = detect_trend_periods(_trend_df(), "Order Date", "Sales")

    decline = data["largest_decline"]
    assert decline is not None
    assert decline["change"] == pytest.approx(-50.0)
    assert decline["start"] == "2024-02-29"
    assert decline["end"] == "2024-03-31"


def test_contribution_analysis_attributes_change_within_window():
    data = contribution_analysis(
        _trend_df(),
        dimension_col="Region",
        value_col="Sales",
        date_col="Order Date",
        start="2024-02-01",
        end="2024-03-31",
    )

    assert data["basis"] == "period_comparison"
    assert data["total_change"] == pytest.approx(-50.0)
    top = data["contributions"][0]
    assert top["group"] == "West"
    assert top["change"] == pytest.approx(-30.0)
    assert top["contribution_pct"] == pytest.approx(60.0)


def test_contribution_analysis_falls_back_to_total_share_without_window():
    data = contribution_analysis(_trend_df(), dimension_col="Region", value_col="Sales")

    assert data["basis"] == "total_share"
    assert data["total"] == pytest.approx(450.0)


def test_missingness_impact_compares_affected_and_present_records():
    data = missingness_impact(_missingness_df(), column="Segment", metric_col="Sales")

    assert data["affected_rows"] == 4
    assert data["present_rows"] == 4
    assert data["affected_value"] != data["present_value"]
    assert data["difference"] is not None


def test_registry_executes_chained_tools():
    registry = ToolRegistry()

    trend = registry.execute("detect_trend_periods", _trend_df(), {"date_col": "Order Date", "value_col": "Sales"})
    contribution = registry.execute(
        "contribution_analysis",
        _trend_df(),
        {"dimension_col": "Region", "value_col": "Sales", "date_col": "Order Date", "start": "2024-02-01", "end": "2024-03-31"},
    )
    impact = registry.execute("missingness_impact", _missingness_df(), {"column": "Segment", "metric_col": "Sales"})

    assert trend["status"] == "success"
    assert contribution["status"] == "success"
    assert impact["status"] == "success"


def test_registry_validates_new_tool_columns():
    registry = ToolRegistry()

    result = registry.execute("contribution_analysis", _trend_df(), {"dimension_col": "Nope", "value_col": "Sales"})

    assert result["status"] == "error"
    assert "dimension_col" in result["metadata"]["validation_errors"]


def test_loop_chains_decline_window_into_contribution_step():
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")

    assert run["status"] == "success"
    tools = [step["tool"] for step in run["steps"]]
    assert tools == ["time_series_analysis", "detect_trend_periods", "contribution_analysis", "correlation_analysis"]

    contribution_step = next(step for step in run["steps"] if step["tool"] == "contribution_analysis")
    assert contribution_step["arguments"]["start"] == "2024-02-29"
    assert contribution_step["arguments"]["end"] == "2024-03-31"
    assert contribution_step["arguments"]["dimension_col"] == "Region"

    trend_evidence = next(item for item in run["evidence"] if item["tool"] == "detect_trend_periods")
    contribution_evidence = next(item for item in run["evidence"] if item["tool"] == "contribution_analysis")
    assert "2024-02-29" in trend_evidence["summary"]
    assert "60.0%" in contribution_evidence["summary"]


def test_loop_chains_quality_output_into_missingness_comparison():
    run = AgentLoop().run(_missingness_df(), "Does missing data affect sales?")

    assert run["status"] == "success"
    tools = [step["tool"] for step in run["steps"]]
    assert tools == ["quality_check", "missingness_impact"]

    impact_step = next(step for step in run["steps"] if step["tool"] == "missingness_impact")
    assert impact_step["arguments"] == {"column": "Segment", "metric_col": "Sales"}
    assert any(item["tool"] == "missingness_impact" for item in run["evidence"])


def test_loop_skips_missingness_step_when_no_missing_data():
    clean = pd.DataFrame({"Region": ["A", "B", "A", "B"], "Sales": [1.0, 2.0, 3.0, 4.0]})

    run = AgentLoop().run(clean, "Does missing data affect sales?")

    assert run["status"] == "error"
    assert "missingness_impact" in run["metadata"]["skipped"]
    assert any("skipped" in limitation for limitation in run["limitations"])


def test_loop_handles_increasing_series_without_a_decline_window():
    df = pd.DataFrame(
        {
            "Region": ["West", "East", "West", "East", "West", "East"],
            "Sales": [100.0, 90.0, 120.0, 110.0, 150.0, 140.0],
            "Profit": [10.0, 9.0, 12.0, 11.0, 15.0, 14.0],
            "Order Date": pd.to_datetime(["2024-01-05", "2024-01-20", "2024-02-05", "2024-02-20", "2024-03-05", "2024-03-20"]),
        }
    )

    run = AgentLoop().run(df, "Why did sales decline?")

    contribution_step = next(step for step in run["steps"] if step["tool"] == "contribution_analysis")
    assert "start" not in contribution_step["arguments"]
    assert run["status"] == "success"


def test_planner_selects_missingness_plan_for_missing_data_goals():
    plan = Planner().plan(_missingness_df(), "Does missing data affect sales?")

    assert plan.kind == "diagnostic"
    assert [step.tool for step in plan.steps] == ["quality_check", "missingness_impact"]


def test_chat_analyst_ask_goal_routes_missingness_goal_through_loop():
    card = ChatAnalyst().ask_goal(_missingness_df(), "Does missing data affect sales?")

    assert card["trace"]["tool"] == "agent_loop"
    assert card["trace"]["status"] == "success"
    assert any("quality_check" == step["tool"] for step in card["plan"])
