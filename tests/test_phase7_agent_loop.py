import pandas as pd
import pytest

import agent.agent_loop as loop_module
from agent.agent_loop import AgentLoop
from agent.chat_analyst import ChatAnalyst
from agent.planner import AnalysisPlan, PlanStep, Planner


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


def test_planner_builds_bounded_diagnostic_plan():
    plan = Planner().plan(_trend_df(), "Why did sales decline?")

    assert plan.kind == "diagnostic"
    assert plan.metric == "Sales"
    tools = [step.tool for step in plan.steps]
    assert tools[0] == "time_series_analysis"
    assert "detect_trend_periods" in tools
    assert "contribution_analysis" in tools
    assert tools[-1] == "correlation_analysis"
    assert plan.steps[-1].optional is True
    assert len(plan.steps) <= 4


def test_planner_falls_back_to_single_step_for_ordinary_questions():
    plan = Planner().plan(_trend_df(), "Which region has the highest sales?")

    assert plan.kind == "single"
    assert plan.steps == []


def test_planner_requires_a_resolvable_metric():
    plan = Planner().plan(_trend_df(), "Why did customer churn increase?")

    assert plan.kind == "single"


def test_loop_executes_multi_step_plan_and_returns_evidence():
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")

    assert run["status"] == "success"
    assert run["plan"]["kind"] == "diagnostic"
    assert run["metadata"]["steps_executed"] >= 2
    assert run["metadata"]["truncated"] is False
    assert any(item["tool"] == "time_series_analysis" for item in run["evidence"])
    assert any(item["tool"] == "contribution_analysis" for item in run["evidence"])
    assert "declined" in run["answer"].lower()
    assert "does not establish causation" in run["answer"]


def test_loop_respects_max_steps_bound():
    run = AgentLoop(max_steps=1).run(_trend_df(), "Why did sales decline?")

    assert run["metadata"]["steps_executed"] == 1
    assert run["metadata"]["truncated"] is True
    assert len(run["steps"]) == 1


def test_loop_timeout_stops_before_executing(monkeypatch):
    calls = {"count": 0}

    def fake_perf_counter() -> float:
        calls["count"] += 1
        return 0.0 if calls["count"] == 1 else 100.0

    monkeypatch.setattr(loop_module.time, "perf_counter", fake_perf_counter)

    run = AgentLoop(timeout=5.0).run(_trend_df(), "Why did sales decline?")

    assert run["metadata"]["truncated"] is True
    assert run["metadata"]["steps_executed"] == 0
    assert run["status"] == "error"


def test_loop_handles_missing_time_column_with_dimensions_only():
    df = _trend_df().drop(columns=["Order Date"])

    run = AgentLoop().run(df, "Why did sales decline?")

    assert run["status"] == "success"
    assert all(item["tool"] != "time_series_analysis" for item in run["evidence"])
    assert any(item["tool"] == "aggregate_by_category" for item in run["evidence"])


def test_loop_records_failed_steps_as_limitations():
    # Truly unrecoverable: the bad column has no categorical alternate and
    # the numeric-only frame offers no ranking pivot, so the run terminates
    # with the failure recorded as a limitation.
    numeric_only = pd.DataFrame({"Sales": [100.0, 80.0, 90.0], "Profit": [10.0, 5.0, 8.0]})

    class StubPlanner:
        def plan(self, df, goal):
            return AnalysisPlan(
                goal=goal,
                kind="diagnostic",
                metric="Sales",
                steps=[
                    PlanStep(
                        tool="aggregate_by_category",
                        arguments={"category_col": "NotAColumn", "value_col": "Sales", "aggregation": "sum"},
                        rationale="invalid on purpose",
                    )
                ],
            )

    run = AgentLoop(planner=StubPlanner()).run(numeric_only, "Why did sales decline?")

    assert run["status"] == "error"
    assert run["replan_count"] == 0
    assert any("aggregate_by_category" in limitation for limitation in run["limitations"])
    assert run["metadata"]["errors"]


def test_loop_single_step_wraps_existing_router_result():
    run = AgentLoop().run(_trend_df(), "Which region has the highest sales?")

    assert run["plan"]["kind"] == "single"
    assert run["status"] == "success"
    assert run["metadata"]["steps_executed"] == 1
    assert run["metadata"]["result"]["tool"] == "aggregate_by_category"


def test_chat_analyst_ask_goal_uses_loop_for_diagnostic_questions():
    card = ChatAnalyst().ask_goal(_trend_df(), "Why did sales decline?")

    assert card["trace"]["tool"] == "agent_loop"
    assert card["trace"]["status"] == "success"
    assert card["confidence"] == "High"
    assert card["plan"]
    assert card["limitations"]


def test_chat_analyst_ask_goal_preserves_single_step_behavior():
    df = pd.DataFrame({"Sales": [1, 2, 3], "Profit": [2, 4, 6], "Quantity": [3, 2, 1]})

    card = ChatAnalyst().ask_goal(df, "What affects profit the most?")

    assert card["trace"]["tool"] == "correlation_analysis"


def test_chat_analyst_ask_goal_rejects_empty_question():
    card = ChatAnalyst().ask_goal(_trend_df(), "  ")

    assert card["confidence"] == "Low"
    assert card["trace"]["status"] == "error"
