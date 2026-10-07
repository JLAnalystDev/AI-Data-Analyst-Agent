import pandas as pd

from agent.agent_loop import AgentLoop
from agent.chat_analyst import ChatAnalyst
from agent.evidence import EvidenceLedger, build_evidence_ledger, dataset_id, new_run_id
from agent.planner import AnalysisPlan, PlanStep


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


def test_dataset_id_is_stable_and_discriminating():
    df = _trend_df()
    assert dataset_id(df) == dataset_id(df.copy())
    assert dataset_id(df) != dataset_id(df.assign(Profit=df["Profit"] * 2))
    assert len(dataset_id(df)) == 16


def test_run_ids_are_unique():
    assert new_run_id() != new_run_id()


def test_evidence_record_has_full_provenance():
    df = _trend_df()
    run_id = new_run_id()
    dataset = dataset_id(df)
    steps = [
        {
            "step_id": "trend",
            "tool": "time_series_analysis",
            "status": "success",
            "arguments": {"date_col": "Order Date", "value_col": "Sales"},
            "evidence": {
                "summary": "Sales declined from 180.00 in 2024-01-31 to 110.00 in 2024-03-31 (-38.9%).",
                "limitations": ["Monthly totals aggregate all rows."],
            },
            "result_data": {"monthly_totals": {"2024-01-31": 180.0, "2024-02-29": 160.0, "2024-03-31": 110.0}},
            "result_metadata": {"date_col": "Order Date", "value_col": "Sales", "records": 6},
        }
    ]
    plan = AnalysisPlan(goal="Why did sales decline?", kind="diagnostic", steps=[PlanStep("time_series_analysis", {}, "")], metric="Sales")

    records = build_evidence_ledger(df, plan.goal, plan, steps, dataset, run_id).as_dicts()

    assert len(records) == 1
    record = records[0]
    assert record["tool"] == "time_series_analysis"
    assert record["parameters"] == {"date_col": "Order Date", "value_col": "Sales"}
    assert record["columns"] == ["Order Date", "Sales"]
    assert record["rows_analyzed"] == 6
    assert record["dataset_id"] == dataset
    assert record["run_id"] == run_id
    assert record["statistics"]["change"] == -70.0
    assert record["limitations"] == ["Monthly totals aggregate all rows."]
    assert record["source"] == "deterministic_python"
    assert record["timestamp"]


def test_loop_run_exposes_ledger_with_claim_pairing():
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")

    assert run["run_id"]
    assert run["dataset_id"] == dataset_id(_trend_df())
    claims = {record["claim"] for record in run["evidence_ledger"]}
    summaries = {item["summary"] for item in run["evidence"]}
    assert claims == summaries
    assert {record["tool"] for record in run["evidence_ledger"]} == {
        "time_series_analysis",
        "detect_trend_periods",
        "contribution_analysis",
        "correlation_analysis",
    }


def test_ledger_rows_analyzed_reflects_source():
    run = AgentLoop().run(_missingness_df(), "Does missing data affect sales?")

    impact = next(record for record in run["evidence_ledger"] if record["tool"] == "missingness_impact")
    assert impact["rows_analyzed"] == 8
    assert impact["statistics"]["affected_rows"] == 4

    trend_run = AgentLoop().run(_trend_df(), "Why did sales decline?")
    series = next(record for record in trend_run["evidence_ledger"] if record["tool"] == "time_series_analysis")
    assert series["rows_analyzed"] == 6
    assert series["statistics"]["change_pct"] is not None


def test_single_step_run_has_evidence_ledger():
    run = AgentLoop().run(_trend_df(), "Which region has the highest sales?")

    assert run["plan"]["kind"] == "single"
    assert len(run["evidence_ledger"]) == 1
    record = run["evidence_ledger"][0]
    assert record["tool"] == "aggregate_by_category"
    assert "Region" in record["columns"]
    assert "Sales" in record["columns"]


def test_to_prompt_block_includes_records():
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")

    ledger = EvidenceLedger(dataset_id=run["dataset_id"], run_id=run["run_id"])
    for record in run["evidence_ledger"]:
        ledger.record(
            claim=record["claim"],
            tool=record["tool"],
            parameters=record["parameters"],
            columns=record["columns"],
            rows_analyzed=record["rows_analyzed"],
            result=record["result"],
            statistics=record["statistics"],
            timestamp=record["timestamp"],
            limitations=record["limitations"],
            step_id=record["step_id"],
        )

    block = ledger.to_prompt_block()

    assert "CLAIM" in block
    assert "- tool: time_series_analysis" in block
    assert "rows analyzed: 6" in block


def test_chat_analyst_propagates_provenance_on_both_paths():
    loop_card = ChatAnalyst().ask_goal(_trend_df(), "Why did sales decline?")
    assert loop_card["run_id"] and loop_card["dataset_id"]
    assert any(record["tool"] == "contribution_analysis" for record in loop_card["evidence_ledger"])
    assert all(record["run_id"] == loop_card["run_id"] for record in loop_card["evidence_ledger"])

    single_card = ChatAnalyst().ask(_trend_df(), "Which region has the highest sales?")
    assert single_card["run_id"] and single_card["dataset_id"]
    assert len(single_card["evidence_ledger"]) == 1