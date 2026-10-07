import pandas as pd
import pytest

from agent.tool_registry import ToolRegistry


def test_registry_exposes_formal_tool_metadata():
    tools = ToolRegistry().list_tools()

    profile = next(tool for tool in tools if tool["name"] == "profile_dataset")
    assert set(("name", "description", "input_schema", "output_schema", "preconditions", "estimated_cost", "failure_conditions")) <= set(profile)
    assert profile["input_schema"]["type"] == "object"
    assert profile["output_schema"]["type"] == "object"
    assert profile["estimated_cost"] in {"low", "medium", "high"}


def test_registry_validates_tool_arguments_before_execution():
    registry = ToolRegistry()
    df = pd.DataFrame({"sales": [10, 20]})

    result = registry.execute("aggregate_metric", df, {"metric_col": "missing", "aggregation": "sum"})

    assert result["status"] == "error"
    assert result["errors"]
    assert "metric_col" in result["metadata"]["validation_errors"]


def test_registry_executes_validated_tool_calls():
    registry = ToolRegistry()
    df = pd.DataFrame({"sales": [10, 20]})

    result = registry.execute("aggregate_metric", df, {"metric_col": "sales", "aggregation": "sum"})

    assert result["status"] == "success"
    assert result["data"]["value"] == pytest.approx(30.0)


def test_registry_rejects_unknown_tools():
    result = ToolRegistry().execute("does_not_exist", pd.DataFrame({"sales": [1]}), {})

    assert result["status"] == "error"
    assert "Unknown analytical tool" in result["errors"][0]
