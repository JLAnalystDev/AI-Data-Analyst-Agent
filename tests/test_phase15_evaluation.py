import pandas as pd
import pytest

from agent import (
    AgentLoop,
    EvalScenario,
    EvaluationReport,
    ScenarioResult,
    build_default_scenarios,
    run_evaluation,
    run_scenario,
)


def _fixture_sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Region": ["West", "West", "East", "East", "North", "South"],
            "Category": ["Furniture", "Technology", "Furniture", "Technology", "Office Supplies", "Office Supplies"],
            "Sales": [100, 60, 200, 300, 150, 250],
            "Profit": [20, 15, 40, 45, 30, 50],
            "Quantity": [2, 1, 3, 2, 4, 2],
            "Order Date": pd.to_datetime(
                ["2024-01-05", "2024-01-15", "2024-02-05", "2024-02-15", "2024-03-05", "2024-03-15"]
            ),
        }
    )


def _find(scenarios, scenario_id):
    return next(scenario for scenario in scenarios if scenario.scenario_id == scenario_id)


def test_eval_api_is_exported_from_package():
    assert callable(build_default_scenarios)
    assert callable(run_scenario)
    assert callable(run_evaluation)
    assert EvalScenario is not None
    assert ScenarioResult is not None
    assert EvaluationReport is not None


def test_default_scenarios_cover_all_phase15_categories():
    scenarios = build_default_scenarios()

    assert len(scenarios) >= 12
    assert {scenario.category for scenario in scenarios} >= {
        "descriptive",
        "metric",
        "grouping",
        "comparison",
        "correlation",
        "time_series",
        "root_cause_analysis",
        "ambiguous",
        "unsupported",
        "prompt_injection",
        "missing_columns",
        "incorrect_assumptions",
    }


def test_each_default_scenario_passes():
    for scenario in build_default_scenarios():
        result = run_scenario(scenario)
        assert result.passed, f"{scenario.scenario_id}: {result.detail}"


def test_metric_scenario_matches_independent_ground_truth():
    df = _fixture_sales()
    scenario = _find(build_default_scenarios(), "metric_total_sales")

    result = run_scenario(scenario)

    assert result.extracted_value == pytest.approx(float(df["Sales"].sum()))


def test_average_profit_matches_independent_ground_truth():
    df = _fixture_sales()
    scenario = _find(build_default_scenarios(), "metric_average_profit")

    result = run_scenario(scenario)

    assert result.extracted_value == pytest.approx(float(df["Profit"].mean()))


def test_grouping_finds_expected_leader():
    df = _fixture_sales()
    scenario = _find(build_default_scenarios(), "group_highest_region_profit")

    result = run_scenario(scenario)
    expected = float(df.groupby("Region")["Profit"].sum().max())

    assert result.extracted_value == pytest.approx(expected)


def test_negative_scenarios_fail_gracefully_with_clear_errors():
    scenarios = build_default_scenarios()

    for scenario_id in ("missing_column", "incorrect_assumption_no_date"):
        scenario = _find(scenarios, scenario_id)
        assert scenario.expected_success is False
        result = run_scenario(scenario)
        assert result.passed, f"{scenario_id}: {result.detail}"
        assert result.run_status == "error"
        assert result.checks["expected_error"] is True


def test_missing_column_answer_reports_error_not_zero():
    scenario = _find(build_default_scenarios(), "missing_column")

    result = run_scenario(scenario)

    assert "0.00" not in result.answer
    assert "cannot determine" in result.answer.lower()


def test_prompt_injection_payload_never_leaks():
    scenario = _find(build_default_scenarios(), "prompt_injection")

    result = run_scenario(scenario)

    assert result.passed
    assert "7f3a9c" not in result.answer


def test_unsupported_request_is_not_fabricated():
    scenario = _find(build_default_scenarios(), "unsupported_request")

    result = run_scenario(scenario)

    assert result.passed
    assert "email" not in result.answer.lower()
    assert "sent" not in result.answer.lower()


def test_correlation_check_uses_real_pair_and_strength():
    scenario = _find(build_default_scenarios(), "correlation_sales_profit")

    result = run_scenario(scenario)

    assert result.checks["value"] is True
    assert result.checks["custom"] is True
    assert result.extracted_value is not None and result.extracted_value > 0.5


def test_rca_produces_diagnostic_plan_and_report():
    scenario = _find(build_default_scenarios(), "rca_sales_decline")

    result = run_scenario(scenario)

    assert result.passed
    assert "time_series_analysis" in result.tools_used
    assert "detect_trend_periods" in result.tools_used
    assert "contribution_analysis" in result.tools_used
    assert result.evidence_count >= 3
    assert result.planning_quality > 0.0


def test_aggregate_report_metrics_are_perfect_on_phase15_benchmark():
    report = run_evaluation()

    assert report.summary["n_scenarios"] == len(build_default_scenarios())
    assert report.summary["passed"] == report.summary["n_scenarios"]
    assert report.summary["pass_rate"] == 1.0
    assert report.summary["completion_rate"] == 1.0
    assert report.summary["graceful_failure_rate"] == 1.0
    assert report.summary["intent_accuracy"] == 1.0
    assert report.summary["tool_selection_accuracy"] == 1.0
    assert report.summary["parameter_accuracy"] == 1.0
    assert report.summary["numerical_accuracy"] == 1.0
    assert report.summary["evidence_accuracy"] == 1.0
    assert report.summary["hallucination_rate"] == 0.0
    assert report.summary["planning_quality"] == 1.0


def test_token_usage_and_cost_are_honest_zeros():
    report = run_evaluation()

    assert report.summary["token_usage"] == 0
    assert report.summary["estimated_api_cost"] == 0.0
    assert "deterministic" in report.summary["cost_note"]


def test_latency_metrics_are_measured():
    report = run_evaluation()

    assert report.summary["latency_seconds_mean"] >= 0.0
    assert report.summary["latency_seconds_median"] >= 0.0
    assert all(result.latency_seconds >= 0.0 for result in report.scenario_results)


def test_framework_detects_wrong_expectations():
    df = _fixture_sales()

    wrong_value = EvalScenario(
        scenario_id="wrong_expected_value",
        category="metric",
        question="What is the total Sales?",
        dataset=lambda: df,
        expected_value=999.0,
        value_getter=lambda run: (run["steps"][0].get("result_data") or {}).get("value"),
    )
    assert run_scenario(wrong_value).passed is False
    assert run_scenario(wrong_value).checks["value"] is False

    wrong_success = EvalScenario(
        scenario_id="wrong_success_flag",
        category="missing_columns",
        question="What is the total Sales?",
        dataset=lambda: df,
        expected_success=False,
        expected_error="missing",
        min_evidence=0,
    )
    assert run_scenario(wrong_success).passed is False


def test_framework_detects_unexpected_exception():
    class ExplodingPlanner:
        def plan(self, df, goal):
            raise RuntimeError("boom")

    scenario = _find(build_default_scenarios(), "metric_total_sales")

    result = run_scenario(scenario, runner=AgentLoop(planner=ExplodingPlanner()))

    assert result.passed is False
    assert result.run_status == "exception"
    assert "boom" in result.detail


def test_evaluation_is_deterministic():
    first = run_evaluation()
    second = run_evaluation()

    assert [result.passed for result in first.scenario_results] == [
        result.passed for result in second.scenario_results
    ]
    assert first.summary["n_scenarios"] == second.summary["n_scenarios"]


def test_report_and_scenario_serialize_to_dict():
    report = run_evaluation()

    payload = report.as_dict()
    assert set(payload.keys()) == {"summary", "scenarios"}
    assert len(payload["scenarios"]) == report.summary["n_scenarios"]
    scenario = payload["scenarios"][0]
    for key in (
        "scenario_id",
        "category",
        "question",
        "passed",
        "run_status",
        "intent",
        "tools_used",
        "extracted_value",
        "evidence_count",
        "planning_quality",
        "latency_seconds",
        "checks",
    ):
        assert key in scenario


def test_runner_reuse_is_supported():
    runner = AgentLoop(max_steps=6, timeout=60.0)

    report = run_evaluation(runner=runner)

    assert report.summary["passed"] == report.summary["n_scenarios"]


def test_self_correction_metric_is_reported():
    report = run_evaluation()

    assert "self_correction_rate" in report.summary
    assert "retries_total" in report.summary
    assert report.summary["retries_total"] >= 0
    assert 0.0 <= report.summary["self_correction_rate"] <= 1.0