import pandas as pd

from agent.agent_loop import AgentLoop
from agent.chat_analyst import ChatAnalyst
from agent.planner import Planner
from agent.rca import build_rca_report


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


def _increasing_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Region": ["West", "East", "West", "East", "West", "East"],
            "Sales": [100.0, 90.0, 120.0, 110.0, 150.0, 140.0],
            "Profit": [10.0, 9.0, 12.0, 11.0, 15.0, 14.0],
            "Order Date": pd.to_datetime(
                ["2024-01-05", "2024-01-20", "2024-02-05", "2024-02-20", "2024-03-05", "2024-03-20"]
            ),
        }
    )


def test_rca_report_has_all_workflow_sections():
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")
    rca = run["rca"]

    assert rca is not None
    assert rca["change_detection"]["direction"] == "declined"
    assert rca["affected_period"]["start"] == "2024-02-29"
    assert rca["affected_period"]["end"] == "2024-03-31"
    assert rca["segments"]
    assert rca["segments"][0]["dimension"] == "Region"
    assert rca["segments"][0]["top_group"] == "West"
    assert rca["segments"][0]["contribution_pct"] == 60.0
    assert rca["alternatives_compared"]
    assert rca["data_quality"]["issue_groups"] == 0
    assert rca["confounders"]
    assert rca["findings"]
    assert rca["summary"]
    assert any("establish causation" in finding for finding in rca["findings"])


def test_rca_uses_guarded_causal_language():
    rca = AgentLoop().run(_trend_df(), "Why did sales decline?")["rca"]
    text = " ".join(rca["findings"]).lower()

    assert "strongest observed driver" in text
    assert "contributed" in text
    assert "associated" in text or "coincided" in text
    assert "caused by" not in text
    assert "proves" not in text


def test_rca_reports_when_no_decline_observed():
    rca = AgentLoop().run(_increasing_df(), "Why did sales decline?")["rca"]

    assert rca is not None
    assert rca["change_detection"]["direction"] == "increased"
    assert rca["affected_period"]["type"] == "increase"


def test_missingness_plan_does_not_produce_trend_rca():
    df = pd.DataFrame(
        {
            "Region": ["West", "East", "West", "East", "West", "East", "West", "East"],
            "Segment": ["A", "A", None, None, "A", None, None, "A"],
            "Sales": [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0],
            "Profit": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0],
        }
    )

    run = AgentLoop().run(df, "Does missing data affect sales?")

    assert run["rca"] is None


def test_dimension_contribution_question_triggers_rca():
    run = AgentLoop().run(_trend_df(), "Which dimensions contributed to the decline in sales?")

    assert run["plan"]["kind"] == "diagnostic"
    assert run["rca"] is not None
    assert run["rca"]["segments"][0]["dimension"] == "Region"


def test_planner_routes_contribution_question_to_diagnostic():
    plan = Planner().plan(_trend_df(), "Which dimensions contributed to the decline in sales?")

    assert plan.kind == "diagnostic"
    assert "contribution_analysis" in [step.tool for step in plan.steps]


def test_chat_card_includes_rca_and_uses_summary():
    card = ChatAnalyst().ask_goal(_trend_df(), "Why did sales decline?")

    assert card["rca"] is not None
    assert card["interpretation"] == card["rca"]["summary"]


def test_build_rca_report_returns_none_without_trend_steps():
    df = _trend_df()
    from agent.planner import AnalysisPlan

    report = build_rca_report(
        df,
        "Why did sales decline?",
        AnalysisPlan(goal="g", kind="diagnostic"),
        [{"tool": "quality_check", "status": "success", "result_data": {}}],
        [],
        {"issues": []},
        AgentLoop().registry,
    )

    assert report is None