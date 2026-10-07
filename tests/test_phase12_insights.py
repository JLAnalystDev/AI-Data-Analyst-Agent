import pandas as pd

from agent.chat_analyst import ChatAnalyst
from agent.insights import InsightEngine
from agent.tool_registry import ToolRegistry
from analyzer.insights import discover_insights


def _discovery_df() -> pd.DataFrame:
    months = ["2024-01-05", "2024-02-05", "2024-03-05"] * 10
    sales = [200.0, 150.0, 110.0] * 10
    profit = [value * 0.2 for value in sales]
    units = [value + 2.0 for value in sales]
    bonus = [100.0] * 10 + [220.0] * 19 + [10000.0]
    region = ["West"] * 20 + ["East"] * 5 + ["North"] * 5
    notes = [None] * 5 + ["ok"] * 25
    return pd.DataFrame(
        {
            "Order Date": pd.to_datetime(months),
            "Region": region,
            "Sales": sales,
            "Profit": profit,
            "Units": units,
            "Bonus": bonus,
            "Notes": notes,
        }
    )


def _quality_df() -> pd.DataFrame:
    base = _discovery_df()
    return pd.concat([base, base.iloc[[0]]], ignore_index=True)


def test_discovery_finds_all_major_classes():
    insights = discover_insights(_discovery_df(), top_k=50)

    classes = {insight["class"] for insight in insights}
    for expected in (
        "kpi_change", "strong_association", "outlier", "important_missingness",
        "concentration", "unusual_distribution",
    ):
        assert expected in classes, f"missing class {expected} in {classes}"
    # Concentration and segment_difference are one dedup family (same
    # dimension/metric/top group): at least one formulation must survive.
    assert classes & {"concentration", "segment_difference"}


def test_group_share_family_deduplicates_same_fact():
    # Same (dimension, metric, top group) from both scanners: only the
    # higher-scored formulation may survive.
    insights = discover_insights(_discovery_df(), top_k=50)

    families = [
        (i["metric"], i["dimension"], (i["evidence"] or {}).get("top_group"))
        for i in insights
        if i["class"] in ("concentration", "segment_difference")
    ]
    assert families, "fixture must exercise the group-share scanners"
    assert len(families) == len(set(families))


def test_segment_difference_survives_without_concentration():
    # Gap >= 25 with top share < 40 fires segment_difference alone, proving
    # the dedup key merges same-fact pairs instead of deleting the class.
    # Big 35% vs Mid 5%: gap 30 points, top share below the 40% bar.
    rows = [("Big", 35.0), ("Mid", 5.0)] + [(f"Small{i}", 1.0) for i in range(60)]
    frame = pd.DataFrame({"Region": [g for g, _ in rows], "Sales": [v for _, v in rows]})

    insights = discover_insights(frame, top_k=50)
    segment = [i for i in insights if i["class"] == "segment_difference" and i["metric"] == "Sales"]

    assert segment, "gap-only shape must still produce a segment_difference insight"
    assert (segment[0]["evidence"] or {}).get("top_group") == "Big"
    assert not [
        i for i in insights
        if i["class"] == "concentration" and i["metric"] == "Sales"
        and (i["evidence"] or {}).get("top_group") == "Big"
    ]


def test_every_insight_carries_numeric_evidence():
    for insight in discover_insights(_discovery_df(), top_k=25):
        assert insight["evidence"]
        assert isinstance(insight["evidence"], dict)
        assert insight["finding"]
        assert insight["score"] > 0


def test_ranked_in_descending_order():
    insights = discover_insights(_discovery_df(), top_k=25)

    scores = [insight["score"] for insight in insights]
    assert scores == sorted(scores, reverse=True)
    assert insights[0]["rank"] == 1
    for rank, insight in enumerate(insights, start=1):
        assert insight["rank"] == rank


def test_factors_bounded_within_zero_and_one():
    for insight in discover_insights(_discovery_df(), top_k=25):
        for name, value in insight["factors"].items():
            assert 0.0 <= value <= 1.0, (insight["class"], name, value)


def test_top_k_is_respected():
    insights = discover_insights(_discovery_df(), top_k=3)

    assert 1 <= len(insights) <= 3
    assert max(insight["rank"] for insight in insights) == len(insights)


def test_determinism():
    first = discover_insights(_discovery_df(), top_k=25)
    second = discover_insights(_discovery_df(), top_k=25)

    assert [
        (insight["finding"], insight["score"]) for insight in first
    ] == [
        (insight["finding"], insight["score"]) for insight in second
    ]


def test_no_duplicate_insight_keys():
    insights = discover_insights(_discovery_df(), top_k=25)
    keys = [(i["class"], i["metric"], i["dimension"]) for i in insights]

    assert len(keys) == len(set(keys))


def test_findings_never_assert_unprovable_claims():
    text = " ".join(i["finding"] for i in discover_insights(_discovery_df(), top_k=25)).lower()

    assert "surely" not in text
    assert "definitely" not in text
    assert "proves" not in text
    assert "guaranteed" not in text


def test_kpi_metric_scores_business_relevance_high():
    insights = discover_insights(_discovery_df(), top_k=25, business_context="sales profit")
    kpi_change = [i for i in insights if i["class"] == "kpi_change"]

    assert kpi_change
    assert all(i["factors"]["business_relevance"] == 0.9 for i in kpi_change)


def test_engine_envelope_ties_to_evidence_ledger():
    result = InsightEngine(top_k=10).discover(_discovery_df())

    assert result["status"] == "success"
    assert result["run_id"]
    assert result["dataset_id"]
    assert result["method"] == "deterministic_discovery"
    assert result["insights"]
    assert result["ranking_factors"]["weights"]["magnitude"] == 0.30
    assert result["evidence_ledger"]
    for record in result["evidence_ledger"]:
        assert record["claim"]
        assert record["tool"] == "insight_discovery"
        assert record["result"]
    assert len(result["evidence_ledger"]) == len(result["insights"])


def test_registry_tool_runs_discovery():
    registry = ToolRegistry()
    outcome = registry.execute("insight_discovery", _discovery_df(), {"top_k": 5, "business_context": "sales"})

    assert outcome["status"] == "success"
    assert "insights" in outcome["data"]
    assert outcome["metadata"]["top_k"] == 5
    assert len(outcome["data"]["insights"]) <= 5


def test_registry_tool_validates_top_k_bounds():
    registry = ToolRegistry()

    outcome = registry.execute("insight_discovery", _discovery_df(), {"top_k": 25})
    assert outcome["status"] == "error"
    assert any(
        "top_k" in (error or "").lower() for error in outcome["errors"]
    )

    outcome = registry.execute("insight_discovery", _discovery_df(), {"top_k": 0})
    assert outcome["status"] == "error"


def test_chat_routes_discovery_questions_to_engine():
    card = ChatAnalyst().ask_goal(_discovery_df(), "What are the most interesting insights?")

    assert card["trace"]["tool"] == "insight_discovery"
    assert card["insights"]
    assert card["plan"] == []
    assert card["run_id"]
    assert card["evidence_ledger"]
    assert card["answer"].startswith("1.")


def test_autonomous_discovery_can_be_empty_but_safe():
    df = pd.DataFrame({"Name": ["a", "b", "c"], "Tag": ["x", "y", "z"]})

    insights = discover_insights(df)
    assert insights == []


def test_regular_diagnostic_question_still_uses_loop():
    card = ChatAnalyst().ask_goal(_discovery_df(), "Why did sales decline?")

    assert card["trace"]["tool"] == "agent_loop"
    assert card["rca"] is not None
    assert card["plan"]


def test_data_quality_risk_class_detected():
    insights = discover_insights(_quality_df(), top_k=50)

    assert any(i["class"] == "data_quality_risk" for i in insights)