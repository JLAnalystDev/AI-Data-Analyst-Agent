import json
import logging
import types
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pandas as pd
import pytest

from agent.agent_loop import AgentLoop
from agent.chat_analyst import ChatAnalyst
from agent.llm_client import OpenAIAnalysisClient
from agent.planner import AnalysisPlan, PlanStep
from logs.config import configure_logging, get_logger
from logs.telemetry import TraceRecorder, dataset_summary, default_trace_logger, redact_value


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
    def __init__(self, steps):
        self._steps = steps

    def plan(self, df, goal):
        return AnalysisPlan(goal=goal, kind="diagnostic", steps=self._steps, metric="Sales", metric_concept="sales")


class _SinglePlanner:
    def plan(self, df, goal):
        return AnalysisPlan(goal=goal, kind="single", steps=[], metric="Sales", metric_concept="sales")


class _FakeResponses:
    def __init__(self, response):
        self._response = response

    def create(self, model=None, **kwargs):
        return self._response


class _FakeClient:
    def __init__(self, response, *, fail=False):
        self.responses = _FakeResponses(response) if not fail else _FailResponses()


class _FailResponses:
    def create(self, model=None, **kwargs):
        raise RuntimeError("boom")


@pytest.fixture
def _isolate_logging():
    root = logging.getLogger("ai_data_analyst")
    original = list(root.handlers)
    children = {
        name: list(logging.getLogger(name).handlers)
        for name in logging.root.manager.loggerDict
        if name.startswith("ai_data_analyst") and name != "ai_data_analyst"
    }
    yield
    root.handlers[:] = original
    for name, handlers in children.items():
        if name in logging.root.manager.loggerDict:
            logging.getLogger(name).handlers[:] = handlers


# --- Redaction -------------------------------------------------------------


def test_redact_value_masks_sensitive_tokens():
    assert redact_value("reach out to user@example.com now") == "reach out to [REDACTED] now"
    assert redact_value("key sk-abcdef1234567890abc was used") == "key [REDACTED] was used"
    assert redact_value("ssn 123-45-6789 on file") == "ssn [REDACTED] on file"


def test_redact_value_truncates_long_strings_and_collections():
    assert len(redact_value("x" * 500)) <= 123
    redacted = redact_value(list(range(50)))
    assert len(redacted) == 11
    assert redacted[-1] == {"__omitted_items__": 40}
    redacted_map = redact_value({f"k{i}": i for i in range(30)})
    assert redacted_map["__omitted_keys__"] == 20


def test_redact_value_keeps_numeric_statistics_untouched():
    assert redact_value(1234.5) == 1234.5
    assert redact_value(0) == 0
    assert redact_value("Total 1500.50 changed by +3.5%") == "Total 1500.50 changed by +3.5%"


def test_dataset_summary_never_includes_cell_values():
    df = pd.DataFrame({"email": ["secret@example.com"], "sales": [10.0]})
    summary = dataset_summary(df)
    assert summary["kind"] == "dataframe"
    assert summary["shape"] == [1, 2]
    assert summary["columns"] == ["email", "sales"]
    assert json.dumps(summary, default=str) not in ("", "nil")
    assert "secret@example.com" not in json.dumps(summary, default=str)


def test_redact_value_turns_dataframe_into_summary():
    df = pd.DataFrame({"sales": [1.0, 2.0]})
    redacted = redact_value({"result": df})
    assert redacted["result"]["kind"] == "dataframe"
    assert redacted["result"]["row_count"] == 2


# --- Logging integration ---------------------------------------------------


def test_configure_logging_creates_rotating_handlers(_isolate_logging, tmp_path):
    logger = configure_logging(tmp_path)
    assert logger.name == "ai_data_analyst"
    assert logger.level == logging.INFO
    assert logger.propagate is False
    names = {Path(handler.baseFilename).name for handler in logger.handlers if isinstance(handler, RotatingFileHandler)}
    assert names == {"app.log", "error.log", "analysis.log"}
    app_handler = next(handler for handler in logger.handlers if Path(handler.baseFilename).name == "app.log")
    assert app_handler.maxBytes == 2 * 1024 * 1024
    assert app_handler.backupCount == 5


def test_analysis_log_receives_json_trace_lines(_isolate_logging, tmp_path):
    configure_logging(tmp_path)
    recorder = TraceRecorder(logger=get_logger("trace"))
    recorder.start("run-1", "ds-1", "Why did sales decline?")
    recorder.finish("run-1", "success", 0.5, 3, 6, False, errors=[], answer="Sales declined.")

    lines = (tmp_path / "analysis.log").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line.split(" | ", 3)[-1]) for line in lines]
    start_events = [event for event in events if event["event"] == "analysis_start"]
    finish_events = [event for event in events if event["event"] == "analysis_finish"]
    assert len(start_events) == 1
    assert start_events[0]["run_id"] == "run-1"
    assert start_events[0]["dataset_id"] == "ds-1"
    assert start_events[0]["goal"] == "Why did sales decline?"
    assert finish_events[0]["status"] == "success"
    assert finish_events[0]["elapsed"] == 0.5


def test_default_recorder_writes_only_when_configured(_isolate_logging, tmp_path):
    assert TraceRecorder()._logger is None
    configure_logging(tmp_path)
    recorder = TraceRecorder()
    assert recorder._logger is not None
    recorder.start("run-x", "ds-x", "goal")
    assert "analysis_start" in (tmp_path / "analysis.log").read_text(encoding="utf-8")


# --- AgentLoop trace events ------------------------------------------------


def test_plan_run_emits_full_event_sequence():
    recorder = TraceRecorder()
    planner = _StubPlanner(
        [
            PlanStep(tool="time_series_analysis", arguments={"date_col": "Order Date", "value_col": "Sales"}, rationale="trend", step_id="trend"),
            PlanStep(tool="aggregate_by_category", arguments={"category_col": "Category", "value_col": "Profit"}, rationale="compare categories", step_id="group"),
        ]
    )
    run = AgentLoop(planner=planner, recorder=recorder).run(_trend_df(), "Why did sales change?")

    assert run["status"] == "success"
    types_seen = [event["event"] for event in recorder.events]
    assert types_seen == [
        "analysis_start",
        "plan",
        "tool_selected",
        "tool_result",
        "tool_selected",
        "tool_result",
        "validation",
        "evidence",
        "analysis_finish",
    ]
    toolbar_set = {event["run_id"] for event in recorder.events}
    assert toolbar_set == {run["run_id"]}
    start = recorder.events[0]
    assert start["dataset_id"] == run["dataset_id"]
    assert start["goal"] == "Why did sales change?"
    assert recorder.events[1]["kind"] == "diagnostic"
    assert recorder.events[1]["steps"][0]["step_id"] == "trend"
    results = [event for event in recorder.events if event["event"] == "tool_result"]
    assert [result["status"] for result in results] == ["success", "success"]
    assert all(result["execution_time"] >= 0 for result in results)
    assert results[0]["result_summary"]["evidence_tool"] == "time_series_analysis"
    finish = recorder.events[-1]
    assert finish["status"] == "success"
    assert finish["steps_executed"] == 2
    assert finish["max_steps"] == 6
    assert finish["truncated"] is False
    assert finish["elapsed"] >= 0


def test_self_correction_event_is_emitted_on_argument_retry():
    recorder = TraceRecorder()
    planner = _StubPlanner(
        [
            PlanStep(tool="time_series_analysis", arguments={"date_col": "order date", "value_col": "Sales"}, rationale="exercise correction", step_id="trend")
        ]
    )
    run = AgentLoop(planner=planner, recorder=recorder).run(_trend_df(), "Why did sales change?")

    assert run["status"] == "success"
    assert len(run["validation"]["retries"]) == 1
    corrections = [event for event in recorder.events if event["event"] == "self_correction"]
    assert len(corrections) == 1
    assert corrections[0]["tool"] == "time_series_analysis"
    assert corrections[0]["corrections"][0]["from"] == {"date_col": "order date", "value_col": "Sales"}
    assert corrections[0]["corrections"][0]["to"]["date_col"] == "Order Date"
    selected = [event for event in recorder.events if event["event"] == "tool_selected"][0]
    assert selected["arguments"]["date_col"] == "order date"


def test_single_run_emits_single_trace():
    recorder = TraceRecorder()
    run = AgentLoop(planner=_SinglePlanner(), recorder=recorder).run(_trend_df(), "What is the mean of Sales?")
    assert run["status"] == "success"

    types_seen = [event["event"] for event in recorder.events]
    assert types_seen == ["analysis_start", "plan", "tool_selected", "tool_result", "validation", "evidence", "analysis_finish"]
    plan_event = recorder.events[1]
    assert plan_event["kind"] == "single"
    selected = [event for event in recorder.events if event["event"] == "tool_selected"]
    assert selected[0]["tool"] == "aggregate_metric"
    assert recorder.events[-1]["status"] == "success"


def test_no_raw_dataset_values_in_trace(_isolate_logging, tmp_path):
    df = pd.DataFrame(
        {
            "Region": ["user@example.com", "West", "East"],
            "Sales": [100.0, 20.0, 30.0],
        }
    )
    configure_logging(tmp_path)
    recorder = TraceRecorder(logger=get_logger("trace"))
    planner = _StubPlanner(
        [
            PlanStep(tool="aggregate_by_category", arguments={"category_col": "Region", "value_col": "Sales"}, rationale="group top region", step_id="group")
        ]
    )
    run = AgentLoop(planner=planner, recorder=recorder).run(df, "Which region leads sales?")
    assert run["status"] == "success"

    serialized = json.dumps(recorder.events, default=str)
    assert "user@example.com" not in serialized
    assert "[REDACTED]" in serialized
    log_text = (tmp_path / "analysis.log").read_text(encoding="utf-8")
    assert "user@example.com" not in log_text
    assert "[REDACTED]" in log_text


# --- ChatAnalyst request events --------------------------------------------


def test_chat_analyst_emits_request_routed_events():
    recorder = TraceRecorder()
    analyst = ChatAnalyst(recorder=recorder)
    analyst.ask_goal(_trend_df(), "Find anomalies in sales")
    analyst.ask_goal(_trend_df(), "forecast future sales")

    requests = [event for event in recorder.events if event["event"] == "request_routed"]
    assert requests[0]["route"] == "anomaly"
    assert requests[0]["tool"] == "anomaly_detection"
    assert requests[1]["route"] == "forecast"
    assert requests[1]["tool"] == "forecast_analysis"


def test_chat_analyst_single_ask_carries_run_id():
    recorder = TraceRecorder()
    analyst = ChatAnalyst(recorder=recorder)
    response = analyst.ask(_trend_df(), "What is the mean of Sales")

    requests = [event for event in recorder.events if event["event"] == "request_routed"]
    assert response.get("status") in (None, "success") or response.get("trace", {}).get("status") == "success"
    assert requests[-1]["route"] == "single"
    assert requests[-1]["tool"] == "aggregate_metric"
    assert requests[-1]["status"] == "success"
    assert requests[-1]["run_id"] == response.get("run_id")


# --- LLM usage capture ------------------------------------------------------


def test_llm_client_captures_usage_and_cost():
    recorder = TraceRecorder()
    client = OpenAIAnalysisClient(api_key="test-key", model="gpt-4o-mini", usage_callback=recorder.usage)
    response = types.SimpleNamespace(
        output_text="summary text",
        model="gpt-4o-mini",
        usage=types.SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
    )
    client.client = _FakeClient(response)

    text = client.summarize_analysis({"rows": 1, "columns": 1})

    assert text == "summary text"
    assert client.last_usage["total_tokens"] == 15
    assert client.last_usage["model"] == "gpt-4o-mini"
    assert client.last_usage["estimated_cost"] == pytest.approx(0.0000045)
    assert client.last_usage["cost_note"] is None
    usage_events = [event for event in recorder.events if event["event"] == "llm_usage"]
    assert len(usage_events) == 1
    assert usage_events[0]["total_tokens"] == 15
    assert usage_events[0]["estimated_cost"] == pytest.approx(0.0000045)


def test_llm_client_handles_chat_completions_usage_shape():
    client = OpenAIAnalysisClient(api_key="test-key", model="gpt-4o")
    response = types.SimpleNamespace(
        model="gpt-4o",
        usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=40, total_tokens=140),
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="chat text"))],
    )
    client.client = _FakeClient(response)

    text = client.summarize_analysis({"rows": 1})

    assert text == "chat text"
    assert client.last_usage["input_tokens"] == 100
    assert client.last_usage["output_tokens"] == 40
    assert client.last_usage["total_tokens"] == 140
    assert client.last_usage["estimated_cost"] == pytest.approx(0.00065)


def test_llm_client_unknown_model_does_not_fabricate_cost():
    recorder = TraceRecorder()
    client = OpenAIAnalysisClient(api_key="test-key", model="my-custom-model", usage_callback=recorder.usage)
    response = types.SimpleNamespace(
        output_text="ok",
        model="my-custom-model",
        usage=types.SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
    )
    client.client = _FakeClient(response)
    client.summarize_analysis({"rows": 1})

    assert client.last_usage["total_tokens"] == 15
    assert client.last_usage["estimated_cost"] == 0.0
    assert "No price table entry" in client.last_usage["cost_note"]
    assert recorder.events[-1]["event"] == "llm_usage"
    assert recorder.events[-1]["estimated_cost"] == 0.0


def test_llm_client_fallback_reports_zero_usage_without_fabrication():
    recorder = TraceRecorder()
    client = OpenAIAnalysisClient(api_key="test-key", usage_callback=recorder.usage)
    client.client = None

    text = client.summarize_analysis({"rows": 8, "columns": 3, "stats": {}})

    assert "8 rows and 3 columns" in text
    assert client.last_usage["total_tokens"] == 0
    assert client.last_usage["estimated_cost"] == 0.0
    assert "Deterministic fallback" in client.last_usage["cost_note"]
    assert recorder.events[-1]["event"] == "llm_usage"
    assert recorder.events[-1]["total_tokens"] == 0


def test_llm_client_failure_records_usage_unavailable():
    recorder = TraceRecorder()
    client = OpenAIAnalysisClient(api_key="test-key", usage_callback=recorder.usage)
    client.client = types.SimpleNamespace(responses=_FailResponses())

    text = client.summarize_analysis({"rows": 1})

    assert "unavailable" in text
    assert client.last_usage["total_tokens"] is None
    assert client.last_usage["estimated_cost"] == 0.0
    assert "failed" in client.last_usage["cost_note"]
    assert recorder.events[-1]["event"] == "llm_usage"