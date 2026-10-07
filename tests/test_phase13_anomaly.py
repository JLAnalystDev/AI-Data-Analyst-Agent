import pandas as pd

from agent.anomaly import AnomalyEngine
from agent.chat_analyst import ChatAnalyst
from agent.tool_registry import ToolRegistry
from analyzer.anomaly import ALLOWED_METHODS, detect_anomalies


def _outlier_df() -> pd.DataFrame:
    values = [100.0 + (i % 5) * 0.5 for i in range(60)] + [100000.0]
    return pd.DataFrame({"Sales": values})


def _rolling_df() -> pd.DataFrame:
    values = [100.0 + (i % 5) * 0.5 for i in range(60)]
    values[30] = 5000.0
    return pd.DataFrame(
        {"Date": pd.date_range("2024-01-01", periods=60, freq="ME"), "Sales": values}
    )


def _seasonal_df() -> pd.DataFrame:
    values = [100.0 + (i % 5) * 0.5 for i in range(36)]
    values[5] = 1000.0
    values[17] = 1002.0
    values[29] = 100.0
    return pd.DataFrame(
        {"Date": pd.date_range("2022-01-01", periods=36, freq="ME"), "Sales": values}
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


def test_iqr_flags_extreme_outlier():
    findings = detect_anomalies(_outlier_df(), methods=["iqr"])["findings"]

    assert findings
    assert all(f["method"] == "iqr" for f in findings)
    extreme = next(f for f in findings if f["value"] == 100000.0)
    assert extreme["position"] == 60
    assert extreme["severity"] == "high"
    assert extreme["expected"] is not None
    assert extreme["lower_bound"] is not None
    assert extreme["upper_bound"] is not None


def test_robust_zscore_flags_extreme_outlier():
    findings = detect_anomalies(_outlier_df(), methods=["robust_zscore"])["findings"]

    assert findings
    assert all(f["method"] == "robust_zscore" for f in findings)
    assert any(f["value"] == 100000.0 for f in findings)


def test_rolling_flags_time_spike():
    findings = detect_anomalies(_rolling_df(), methods=["rolling"])["findings"]

    assert findings
    assert all(f["method"] == "rolling" for f in findings)
    spike = next(f for f in findings if f["value"] == 5000.0)
    assert spike["date"] is not None
    assert spike["severity"] == "high"


def test_seasonal_residual_flags_aberrant_month():
    findings = detect_anomalies(_seasonal_df(), methods=["seasonal_residual"])["findings"]

    assert findings
    assert all(f["method"] == "seasonal_residual" for f in findings)
    dip = next(f for f in findings if f["date"].startswith("2024-06"))
    assert dip["value"] == 100.0
    assert dip["expected"] == 1000.0
    assert dip["severity"] == "high"


def test_every_finding_explains_method_and_limitations():
    for finding in detect_anomalies(_outlier_df())["findings"]:
        assert finding["method"] in ALLOWED_METHODS
        assert finding["explanation"]
        assert finding["limitations"]
        assert finding["severity"] in {"moderate", "high"}
        assert finding["is_anomaly"] is True


def test_anomaly_is_not_error_language():
    result = detect_anomalies(_outlier_df())

    for finding in result["findings"]:
        text = finding["explanation"].lower()
        assert "is an error" not in text
        assert "definitely" not in text
        assert "must be" not in text
        assert "invalid data" not in text
    assert "not an error" in result["anomaly_vs_error"].lower()
    assert "anomaly" in result["anomaly_vs_error"].lower()


def test_no_date_column_skips_time_methods_with_reason():
    result = detect_anomalies(_outlier_df(), methods=list(ALLOWED_METHODS))

    assert result["methods"]["applied"]
    assert "rolling" not in result["methods"]["applied"]
    assert "seasonal_residual" not in result["methods"]["applied"]
    assert result["methods"]["skipped"]["rolling"] == "requires an ordered date column"
    assert result["methods"]["skipped"]["seasonal_residual"] == "requires an ordered date column"


def test_max_anomalies_is_respected():
    findings = detect_anomalies(_outlier_df(), methods=["iqr"], max_anomalies=1)["findings"]

    assert len(findings) <= 1


def test_determinism():
    first = detect_anomalies(_rolling_df())
    second = detect_anomalies(_rolling_df())

    assert [f for f in first["findings"]] == [f for f in second["findings"]]


def test_empty_numeric_returns_safely():
    df = pd.DataFrame({"Name": ["a", "b", "c"], "Tag": ["x", "y", "z"]})

    result = detect_anomalies(df)

    assert result["findings"] == []
    assert result["value_cols"] == []
    assert result["total_anomalies"] == 0
    assert "No numeric value columns" in result["summary"]


def test_engine_envelope_ties_to_evidence_ledger():
    result = AnomalyEngine(max_anomalies=10).detect(_outlier_df())

    assert result["status"] == "success"
    assert result["run_id"]
    assert result["dataset_id"]
    assert result["method"] == "deterministic_anomaly_detection"
    assert result["findings"]
    assert len(result["evidence_ledger"]) == len(result["findings"])
    for record in result["evidence_ledger"]:
        assert record["claim"]
        assert record["tool"] == "anomaly_detection"
        assert record["result"]


def test_registry_tool_runs_detection():
    outcome = ToolRegistry().execute("anomaly_detection", _outlier_df(), {})

    assert outcome["status"] == "success"
    assert "findings" in outcome["data"]
    assert outcome["metadata"]["total_anomalies"] > 0
    assert outcome["metadata"]["source"] == "deterministic_python"


def test_registry_tool_validates_methods():
    registry = ToolRegistry()

    outcome = registry.execute("anomaly_detection", _outlier_df(), {"methods": ["not_a_method"]})
    assert outcome["status"] == "error"
    assert any("methods" in (error or "").lower() for error in outcome["errors"])

    outcome = registry.execute("anomaly_detection", _outlier_df(), {"methods": ["iqr"]})
    assert outcome["status"] == "success"
    assert set(outcome["metadata"]["methods_applied"]) == {"iqr"}


def test_registry_tool_validates_value_cols():
    outcome = ToolRegistry().execute(
        "anomaly_detection", _outlier_df(), {"value_cols": ["Missing"]}
    )

    assert outcome["status"] == "error"
    assert any("value columns" in (error or "").lower() for error in outcome["errors"])


def test_registry_tool_validates_max_anomalies_bounds():
    registry = ToolRegistry()

    outcome = registry.execute("anomaly_detection", _outlier_df(), {"max_anomalies": 0})
    assert outcome["status"] == "error"

    outcome = registry.execute("anomaly_detection", _outlier_df(), {"max_anomalies": 501})
    assert outcome["status"] == "error"


def test_chat_routes_anomaly_questions_to_detector():
    card = ChatAnalyst().ask_goal(_outlier_df(), "Are there any anomalies in Sales?")

    assert card["trace"]["tool"] == "anomaly_detection"
    assert card["findings"]
    assert card["answer"].startswith("1.")
    assert "not an error" in card["anomaly_vs_error"].lower()
    assert card["plan"] == []


def test_chat_routes_outlier_question_to_detector():
    card = ChatAnalyst().ask_goal(_rolling_df(), "Are there any outliers in Sales?")

    assert card["trace"]["tool"] == "anomaly_detection"
    assert card["findings"]


def test_chat_anomaly_with_text_only_data_is_safe():
    df = pd.DataFrame({"Name": ["a", "b", "c"]})

    card = ChatAnalyst().ask_goal(df, "Any anomalies?")

    assert card["trace"]["tool"] == "anomaly_detection"
    assert card["trace"]["records"] == 0
    assert "No numeric value columns" in card["answer"]


def test_chat_still_routes_insight_questions_to_discovery():
    card = ChatAnalyst().ask_goal(_loop_df(), "What are the most interesting insights?")

    assert card["trace"]["tool"] == "insight_discovery"
    assert card["insights"]


def test_chat_still_uses_loop_for_diagnostic_questions():
    card = ChatAnalyst().ask_goal(_loop_df(), "Why did sales decline?")

    assert card["trace"]["tool"] == "agent_loop"
    assert card["plan"]
    assert card["rca"] is not None


def test_registry_listing_contains_anomaly_tool():
    tools = ToolRegistry().list_tools()
    metadata = next(tool for tool in tools if tool["name"] == "anomaly_detection")

    assert metadata["estimated_cost"] in {"low", "medium", "high"}
    assert "methods" in metadata["input_schema"]["properties"]