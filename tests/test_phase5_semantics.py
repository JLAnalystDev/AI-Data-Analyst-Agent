import pandas as pd
import pytest

from agent.semantic import SemanticResolver
from agent.agent import DataAgent


def test_resolver_maps_metric_synonyms_to_columns_without_claiming_exact_equivalence():
    df = pd.DataFrame({"Sales": [10, 20], "Profit": [2, 4], "Region": ["East", "West"]})
    resolver = SemanticResolver(df)

    match = resolver.resolve_metric("revenue")

    assert match.column == "Sales"
    assert match.concept == "revenue"
    assert match.match_type == "related_synonym"
    assert match.confidence < 1.0
    assert "Sales" in match.notes


def test_resolver_prefers_exact_column_matches_over_synonyms():
    df = pd.DataFrame({"Revenue": [10, 20], "Sales": [12, 22]})
    resolver = SemanticResolver(df)

    match = resolver.resolve_metric("revenue")

    assert match.column == "Revenue"
    assert match.match_type == "exact"
    assert match.confidence == pytest.approx(1.0)


def test_resolver_exposes_dimensions_metrics_and_time_fields():
    df = pd.DataFrame({"Order Date": pd.to_datetime(["2024-01-01", "2024-02-01"]), "Territory": ["East", "West"], "Net Sales": [10, 20]})
    resolver = SemanticResolver(df)

    schema = resolver.schema()

    assert "Net Sales" in schema["metrics"]
    assert "Order Date" in schema["time_dimensions"]
    assert "Territory" in schema["dimensions"]


def test_resolver_rejects_ambiguous_related_metric():
    df = pd.DataFrame({"Sales": [10, 20], "Gross Sales": [11, 21], "Region": ["East", "West"]})
    resolver = SemanticResolver(df)

    with pytest.raises(ValueError, match="ambiguous"):
        resolver.resolve_metric("revenue")


def test_data_agent_routes_semantic_aliases_to_deterministic_tool():
    df = pd.DataFrame({"Territory": ["East", "West", "West"], "Sales": [10, 20, 5]})

    result = DataAgent().run_query(df, "Which territory has the highest revenue?")

    assert result["status"] == "success"
    assert result["tool"] == "aggregate_by_category"
    assert result["metadata"]["dimension"] == "Territory"
    assert result["metadata"]["metric"] == "Sales"
