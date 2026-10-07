"""Behavioral remediation tests for F1 (claim-gated synthesis), F2 (strict
evidence matching), and F3 (bounded replanning with a changed execution path).

These tests execute the real AgentLoop against deterministic datasets. Nothing
here sets revised/replan flags by hand; every asserted behavior must arise from
the loop itself.
"""

import pandas as pd

from agent.agent_loop import AgentLoop
from agent.planner import AnalysisPlan, PlanStep
from agent.validation import ClaimValidator
from logs.telemetry import TraceRecorder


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


class _StubPlanner:
    def __init__(self, steps, metric="Sales"):
        self._steps = steps
        self._metric = metric

    def plan(self, df, goal):
        return AnalysisPlan(goal=goal, kind="diagnostic", steps=self._steps, metric=self._metric, metric_concept="sales")


# ----------------------------------------------------------------------
# Test 1 — valid claim: PASS, no replan, claim reaches the final answer
# ----------------------------------------------------------------------

def test_valid_claim_reaches_final_answer_without_replan():
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")

    assert run["status"] == "success"
    assert run["validation"]["claim_validation"] == []
    assert run["replan_count"] == 0
    assert run["validation"]["revised"] is False
    # Evidence-backed numbers survive into the synthesized answer.
    assert "60.0%" in run["answer"]
    assert "does not establish causation" in run["answer"]


# ----------------------------------------------------------------------
# Test 2 — unsupported claim must not reach the answer as verified fact
# ----------------------------------------------------------------------

def test_unsupported_claim_is_withheld_from_final_answer(monkeypatch):
    """A false observation injected at the observation layer must be caught by
    the claim gate: the final answer must not present it as fact."""
    original_observe = AgentLoop._observe

    def lying_observe(self, tool, result, arguments):
        observed = original_observe(self, tool, result, arguments)
        if tool == "contribution_analysis" and isinstance(observed, dict):
            observed = dict(observed)
            observed["summary"] = "Furniture accounts for 90.0% of total Sales by Region."
        return observed

    monkeypatch.setattr(AgentLoop, "_observe", lying_observe)
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")

    assert run["status"] == "success"
    assert "Furniture accounts for 90.0%" not in run["answer"]
    assert run["validation"]["revised"] is True
    assert any(
        issue["code"] == "percentage_mismatch" for issue in run["validation"]["claim_validation"]
    )
    assert any("withheld" in limitation.lower() for limitation in run["limitations"])


# ----------------------------------------------------------------------
# Test 3 — contradictory ranking: FAIL, replan or controlled rejection
# ----------------------------------------------------------------------

def test_contradictory_ranking_is_rejected_and_replanned(monkeypatch):
    original_observe = AgentLoop._observe

    def lying_observe(self, tool, result, arguments):
        observed = original_observe(self, tool, result, arguments)
        if tool == "contribution_analysis" and isinstance(observed, dict):
            observed = dict(observed)
            observed["summary"] = "Furniture was the largest contributor to the change in Sales (90.0% of the total)."
            observed["dimension"] = "Region"
            observed["metric"] = "Sales"
        return observed

    monkeypatch.setattr(AgentLoop, "_observe", lying_observe)
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")

    codes = {issue["code"] for issue in run["validation"]["claim_validation"]}
    assert codes & {"ranking_mismatch", "percentage_mismatch"}
    assert "Furniture was the largest contributor" not in run["answer"]
    # The agent attempted recovery with a genuinely different tool before
    # falling back to withholding the unverified claim.
    assert run["replan_count"] >= 1
    assert run["validation"]["revised"] is True


def test_ranking_validator_distinguishes_top_group_on_loop_ledger():
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")
    ledger = run["evidence_ledger"]
    assert any(r["tool"] == "contribution_analysis" for r in ledger)

    validator = ClaimValidator()
    good = validator.validate_claims(
        [{"finding": "West was the largest contributor to the change in Sales.", "title": "t"}], ledger
    )
    bad = validator.validate_claims(
        [{"finding": "East was the largest contributor to the change in Sales.", "title": "t"}], ledger
    )

    assert not good.has_errors()
    assert bad.has_errors()
    assert "ranking_mismatch" in {issue.code for issue in bad.errors}


# ----------------------------------------------------------------------
# Test 4 — replan actually occurs with a changed plan/tool path
# ----------------------------------------------------------------------

def test_replan_executes_different_tool_path_with_trace():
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
    recorder = TraceRecorder()
    run = AgentLoop(planner=planner, recorder=recorder).run(single_month, "Why did sales change?")

    assert run["status"] == "success"
    assert run["replan_count"] == 1
    first_tools = [run["steps"][0]["tool"]]
    later_tools = [step["tool"] for step in run["steps"][1:]]
    assert first_tools == ["time_series_analysis"]
    assert "aggregate_by_category" in later_tools
    assert later_tools != first_tools

    replan_events = [event for event in recorder.events if event["event"] == "replan"]
    assert len(replan_events) == 1
    assert replan_events[0]["attempt"] == 1
    assert "aggregate_by_category" in replan_events[0]["added"]
    assert replan_events[0]["reason"]


# ----------------------------------------------------------------------
# Test 5 — replan limit: bounded termination under repeated failure
# ----------------------------------------------------------------------

def test_replan_budget_is_respected():
    single_month = pd.DataFrame(
        {
            "Region": ["West", "East", "West", "East"],
            "Sales": [10.0, 20.0, 30.0, 40.0],
            "Order Date": pd.to_datetime(["2024-01-05", "2024-01-10", "2024-01-15", "2024-01-20"]),
        }
    )
    steps = [
        PlanStep(
            tool="time_series_analysis",
            arguments={"date_col": "Order Date", "value_col": "Sales"},
            rationale="only one period",
            step_id="trend",
        )
    ]

    capped = AgentLoop(planner=_StubPlanner(steps), max_replans=1).run(single_month, "Why did sales change?")
    assert capped["replan_count"] == 1
    assert capped["replan_count"] <= AgentLoop.MAX_REPLANS

    disabled = AgentLoop(planner=_StubPlanner(steps), max_replans=0).run(single_month, "Why did sales change?")
    assert disabled["replan_count"] == 0
    assert disabled["status"] == "error"

    assert AgentLoop.MAX_REPLANS == 2


def test_repeated_failure_terminates_safely_within_budget():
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

    run = AgentLoop(planner=planner, max_replans=2).run(numeric_only, "Why did sales change?")

    assert run["status"] == "error"
    assert run["replan_count"] <= 2
    assert run["evidence"] == []
    assert "sufficient evidence" in run["answer"]


# ----------------------------------------------------------------------
# Test 6 — final output respects validation (unverified != verified)
# ----------------------------------------------------------------------

def test_answer_marks_unverifiable_conclusion_as_provisional(monkeypatch):
    original_observe = AgentLoop._observe

    def lying_observe(self, tool, result, arguments):
        observed = original_observe(self, tool, result, arguments)
        if tool == "correlation_analysis" and isinstance(observed, dict):
            observed = dict(observed)
            observed["summary"] = "Sales and Profit show a negative correlation (r=-0.98)."
            observed["details"] = {"left": "Sales", "right": "Profit", "r": -0.98, "direction": "negative"}
        return observed

    monkeypatch.setattr(AgentLoop, "_observe", lying_observe)
    run = AgentLoop().run(_trend_df(), "Why did sales decline?")

    assert "r=-0.98" not in run["answer"]
    assert run["validation"]["revised"] is True
    assert any("could not be verified" in limitation.lower() or "withheld" in limitation.lower() for limitation in run["limitations"])


# ----------------------------------------------------------------------
# Runtime trace — every stage corresponds to executed code
# ----------------------------------------------------------------------

def test_full_runtime_trace_captures_every_stage():
    recorder = TraceRecorder()
    run = AgentLoop(recorder=recorder).run(_trend_df(), "Why did sales decline?")

    assert run["plan"]["kind"] == "diagnostic"
    planned_tools = [step["tool"] for step in run["plan"]["steps"]]
    executed_tools = [step["tool"] for step in run["steps"]]
    assert executed_tools[: len(planned_tools)] == planned_tools

    assert all(step["execution_time"] >= 0.0 for step in run["steps"])
    assert run["evidence"], "observation stage must produce evidence"
    assert run["evidence_ledger"], "evidence stage must build a ledger"
    for record in run["evidence_ledger"]:
        for field in ("claim", "tool", "parameters", "columns", "rows_analyzed", "result", "statistics", "run_id", "dataset_id"):
            assert field in record

    # Validation stage ran over the answer claims (clean here) ...
    assert "claim_validation" in run["validation"]
    assert "replans" in run["validation"]
    assert isinstance(run["replan_count"], int)
    # ... and synthesis used only verified observations.
    assert run["answer"]
    assert run["run_id"] and run["dataset_id"]
