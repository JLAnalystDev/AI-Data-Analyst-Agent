import pandas as pd
import pytest

from agent.agent_loop import AgentLoop
from agent.chat_analyst import ChatAnalyst
from agent.planner import AnalysisPlan, PlanStep, StepContext
from agent.validation import ResultValidator, SelfCorrector, detect_contradictions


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


class _StubPlanner:
    def __init__(self, steps):
        self._steps = steps

    def plan(self, df, goal):
        return AnalysisPlan(goal=goal, kind="diagnostic", steps=self._steps, metric="Sales", metric_concept="sales")


def test_validator_flags_unknown_and_non_numeric_columns():
    report = ResultValidator().validate_arguments(
        "aggregate_by_category", _trend_df(), {"category_col": "Nope", "value_col": "Region"}
    )

    codes = {issue.code for issue in report.issues}
    assert "unknown_column" in codes
    assert "non_numeric_column" in codes
    assert report.has_errors()


def test_validator_flags_invalid_date_and_aggregation():
    report = ResultValidator().validate_arguments(
        "time_series_analysis", _trend_df(), {"date_col": "Region", "value_col": "Sales"}
    )
    codes = {issue.code for issue in report.issues}
    assert "invalid_date_column" in codes

    aggregation_report = ResultValidator().validate_arguments(
        "aggregate_by_category",
        _trend_df(),
        {"category_col": "Region", "value_col": "Sales", "aggregation": "mode"},
    )
    assert any(issue.code == "unsupported_aggregation" for issue in aggregation_report.issues)


def test_validator_flags_insufficient_groups_as_warning():
    df = pd.DataFrame({"Region": ["West", "West", "West"], "Sales": [1.0, 2.0, 3.0]})

    report = ResultValidator().validate_arguments(
        "aggregate_by_category", df, {"category_col": "Region", "value_col": "Sales"}
    )

    assert not report.has_errors()
    assert any(issue.code == "insufficient_groups" and issue.severity == "warning" for issue in report.issues)


def test_validator_flags_impossible_and_non_finite_outputs():
    validator = ResultValidator()

    share = validator.validate_result(
        "contribution_analysis",
        {"status": "success", "data": {"basis": "total_share", "contributions": [{"group": "A", "contribution_pct": 150.0}]}},
    )
    assert any(issue.code == "impossible_value" for issue in share.issues)

    non_finite = validator.validate_result(
        "time_series_analysis",
        {"status": "success", "data": {"monthly_totals": {"2024-01-31": float("nan"), "2024-02-29": 1.0}}},
    )
    assert any(issue.code == "non_finite_output" for issue in non_finite.issues)


def test_validator_flags_missing_comparison_groups():
    report = ResultValidator().validate_result(
        "missingness_impact",
        {"status": "success", "data": {"affected_rows": 0, "present_rows": 5}},
    )

    assert any(issue.code == "insufficient_sample" for issue in report.issues)


def test_self_corrector_matches_case_and_tokens():
    corrector = SelfCorrector()
    df = _trend_df()
    report = ResultValidator().validate_arguments(
        "time_series_analysis", df, {"date_col": "order date", "value_col": "Sales"}
    )

    corrected = corrector.correct_arguments("time_series_analysis", df, {"date_col": "order date", "value_col": "Sales"}, report)

    assert corrected is not None
    assert corrected["date_col"] == "Order Date"


def test_self_corrector_returns_none_when_not_correctable():
    corrector = SelfCorrector()
    df = _trend_df()
    report = ResultValidator().validate_arguments(
        "time_series_analysis", df, {"date_col": "NotAColumn", "value_col": "Sales"}
    )

    assert corrector.correct_arguments("time_series_analysis", df, {"date_col": "NotAColumn", "value_col": "Sales"}, report) is None


def test_loop_self_corrects_column_name_and_records_retry():
    planner = _StubPlanner(
        [
            PlanStep(
                tool="time_series_analysis",
                arguments={"date_col": "order date", "value_col": "Sales"},
                rationale="exercise correction",
                step_id="trend",
            )
        ]
    )

    run = AgentLoop(planner=planner).run(_trend_df(), "Why did sales change?")

    assert run["status"] == "success"
    assert len(run["validation"]["retries"]) == 1
    assert run["validation"]["retries"][0]["to"]["date_col"] == "Order Date"
    assert run["steps"][0]["arguments"]["date_col"] == "Order Date"


def test_loop_reports_uncorrectable_failure_clearly():
    # Truly unrecoverable: no datetime column exists for an alternate, and no
    # categorical dimension exists for a ranking pivot, so the bounded replan
    # finds no alternate path and the run terminates with a controlled error.
    numeric_only = pd.DataFrame({"Sales": [10.0, 20.0, 30.0, 40.0], "Profit": [1.0, 2.0, 3.0, 4.0]})
    planner = _StubPlanner(
        [
            PlanStep(
                tool="time_series_analysis",
                arguments={"date_col": "NotAColumn", "value_col": "Sales"},
                rationale="force failure",
                step_id="trend",
            )
        ]
    )

    run = AgentLoop(planner=planner).run(numeric_only, "Why did sales change?")

    assert run["status"] == "error"
    assert run["steps"][0]["status"] == "invalid"
    assert run["metadata"]["errors"]
    assert run["replan_count"] == 0
    assert run["metadata"]["replan_count"] == 0
    assert any("does not exist" in limitation or "did not complete" in limitation for limitation in run["limitations"])
    assert run["evidence"] == []


def test_loop_replans_uncorrectable_column_with_alternate_dimension():
    # Recoverable variant of the failure above: an alternate categorical
    # dimension exists, so the agent replans with different parameters and
    # the second execution path differs from the first.
    planner = _StubPlanner(
        [
            PlanStep(
                tool="aggregate_by_category",
                arguments={"category_col": "NotAColumn", "value_col": "Sales", "aggregation": "sum"},
                rationale="force failure",
                step_id="group",
            )
        ]
    )

    run = AgentLoop(planner=planner).run(_trend_df(), "Why did sales change?")

    assert run["status"] == "success"
    assert run["replan_count"] == 1
    assert len(run["validation"]["replans"]) == 1
    assert run["validation"]["replans"][0]["outcome"] == "executed"
    assert run["validation"]["replans"][0]["changed"] == ["aggregate_by_category"]
    first_args = run["steps"][0]["arguments"]
    replan_args = run["steps"][-1]["arguments"]
    assert replan_args != first_args
    assert replan_args.get("category_col") in ("Region", "Category")


def test_loop_marks_invalid_result_from_insufficient_periods():
    # Truly unrecoverable: a single period cannot support a trend and no
    # categorical dimension exists for a ranking pivot.
    single_month = pd.DataFrame(
        {
            "Sales": [10.0, 20.0, 30.0, 40.0],
            "Order Date": pd.to_datetime(["2024-01-05", "2024-01-10", "2024-01-15", "2024-01-20"]),
        }
    )
    planner = _StubPlanner(
        [
            PlanStep(
                tool="time_series_analysis",
                arguments={"date_col": "Order Date", "value_col": "Sales"},
                rationale="only one period",
                step_id="trend",
            )
        ]
    )

    run = AgentLoop(planner=planner).run(single_month, "Why did sales change?")

    assert run["status"] == "error"
    assert run["steps"][0]["status"] == "invalid"
    assert run["replan_count"] == 0
    assert any(issue["code"] == "insufficient_periods" for issue in run["validation"]["issues"])


def test_loop_pivots_to_ranking_breakdown_when_trend_is_impossible():
    # Recoverable variant: the same single-period failure, but a categorical
    # dimension exists, so the agent executes a genuinely different tool and
    # still answers from deterministic evidence.
    single_month = pd.DataFrame(
        {
            "Region": ["West", "East", "West", "East"],
            "Sales": [10.0, 20.0, 30.0, 40.0],
            "Order Date": pd.to_datetime(["2024-01-05", "2024-01-10", "2024-01-15", "2024-01-20"]),
        }
    )
    planner = _StubPlanner(
        [
            PlanStep(
                tool="time_series_analysis",
                arguments={"date_col": "Order Date", "value_col": "Sales"},
                rationale="only one period",
                step_id="trend",
            )
        ]
    )

    run = AgentLoop(planner=planner).run(single_month, "Why did sales change?")

    assert run["status"] == "success"
    assert run["replan_count"] == 1
    tools = [step["tool"] for step in run["steps"]]
    assert tools[0] == "time_series_analysis"
    assert "aggregate_by_category" in tools[1:]
    assert any(item["tool"] == "aggregate_by_category" for item in run["evidence"])


def test_contradiction_detection_between_trend_and_contribution():
    df = _trend_df()
    mismatched = StepContext(
        df=df,
        goal="g",
        results={
            "periods": {"status": "success", "data": {"largest_decline": {"change": -50.0}}, "metadata": {}},
            "contribution": {"status": "success", "data": {"basis": "period_comparison", "total_change": -10.0}, "metadata": {}},
        },
    )
    consistent = StepContext(
        df=df,
        goal="g",
        results={
            "periods": {"status": "success", "data": {"largest_decline": {"change": -50.0}}, "metadata": {}},
            "contribution": {"status": "success", "data": {"basis": "period_comparison", "total_change": -50.0}, "metadata": {}},
        },
    )

    issues = detect_contradictions(mismatched)
    assert issues and issues[0].severity == "error"
    assert detect_contradictions(consistent) == []


def test_loop_validation_block_is_clean_for_consistent_chain():
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")

    assert run["validation"]["issues"] == []
    assert run["validation"]["retries"] == []
    assert run["validation"]["revised"] is False


def test_loop_surfaces_missing_evidence_warning_and_chat_lowers_confidence():
    run = AgentLoop().run(_increasing_df(), "Why did sales decline?")

    assert run["status"] == "success"
    warnings = [issue for issue in run["validation"]["issues"] if issue["code"] == "missing_evidence"]
    assert warnings

    card = ChatAnalyst().ask_goal(_increasing_df(), "Why did sales decline?")

    assert card["confidence"] == "Medium"
    assert card["validation"]["issues"]


def test_chat_analyst_confidence_is_high_for_clean_run():
    card = ChatAnalyst().ask_goal(_trend_df(), "Why did sales decline?")

    assert card["confidence"] == "High"
    assert card["validation"]["issues"] == []
