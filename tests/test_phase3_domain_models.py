import pytest

from domain.models import AnalysisRequest, AnalysisRun, Dataset, Evidence, Insight, StatisticalFinding, ToolCall, ToolResult


def test_dataset_validates_basic_contract():
    dataset = Dataset(name="orders.csv", rows=100, columns=5, column_names=["region", "sales", "profit", "segment", "order_date"])

    assert dataset.name == "orders.csv"
    assert dataset.rows == 100
    assert dataset.columns == 5

    with pytest.raises(ValueError):
        Dataset(name="", rows=0, columns=0, column_names=[])


def test_analysis_request_and_tool_contracts_are_serializable():
    request = AnalysisRequest(
        user_question="What is the top region by profit?",
        dataset_name="orders.csv",
        requested_metrics=["profit"],
        grouping_dimensions=["region"],
    )
    tool_call = ToolCall(name="aggregate_by_category", arguments={"category_col": "region", "value_col": "profit", "aggregation": "sum"})
    result = ToolResult(status="success", tool_name="aggregate_by_category", result={"West": 123.4}, metadata={"rows": 100})

    assert request.user_question.startswith("What")
    assert tool_call.arguments["value_col"] == "profit"
    assert result.result["West"] == pytest.approx(123.4)


def test_statistical_finding_and_evidence_capture_limitations():
    evidence = Evidence(
        source="aggregate_by_category",
        metric="profit",
        rows=120,
        summary="West total profit = 123.4",
        limitations=["Observed data only"],
    )
    finding = StatisticalFinding(
        test="sum_by_region",
        p_value=None,
        effect_size=None,
        interpretation="West has the largest observed profit contribution.",
        evidence=[evidence],
    )
    insight = Insight(title="Top profit region", finding=finding.interpretation, evidence=[evidence], confidence=0.92)
    run = AnalysisRun(run_id="run-1", dataset_name="orders.csv", insights=[insight], evidence=[evidence])

    assert finding.interpretation.endswith("profit contribution.")
    assert run.insights[0].confidence == pytest.approx(0.92)
    assert evidence.limitations == ["Observed data only"]
