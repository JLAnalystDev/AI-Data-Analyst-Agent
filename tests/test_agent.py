import pandas as pd

from agent.agent import DataAgent
from agent.tool_registry import ToolRegistry


def test_tool_registry_has_expected_tools():
    tools = ToolRegistry().list_tools()
    assert any(tool["name"] == "profile_dataset" for tool in tools)
    assert any(tool["name"] == "quality_check" for tool in tools)
    assert any(tool["name"] == "describe_statistics" for tool in tools)


def test_agent_routes_query_to_profile_tool():
    agent = DataAgent()
    df = pd.DataFrame({"sales": [10, 20, 30], "category": ["A", "B", "A"]})

    result = agent.run_query(df, "profile this dataset")

    assert result["status"] == "success"
    assert result["tool"] == "profile_dataset"
    assert result["data"]["rows"] == 3


def test_agent_routes_query_to_grouping_tool():
    agent = DataAgent()
    df = pd.DataFrame({"customer_state": ["SP", "SP", "RJ"], "sales": [10, 20, 30]})

    result = agent.run_query(df, "What states have the highest sales totals?")

    assert result["status"] == "success"
    assert result["tool"] == "aggregate_by_category"
    assert "SP" in result["data"]
