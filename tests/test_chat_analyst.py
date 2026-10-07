import pandas as pd

from agent.chat_analyst import ChatAnalyst


def test_chat_analyst_preserves_passed_memory_identity():
    memory = {"last_metric": "Profit"}

    analyst = ChatAnalyst(memory=memory)

    assert analyst.memory is memory
    assert analyst.memory["last_metric"] == "Profit"
    assert analyst.conversation_memory is memory


def test_chat_analyst_creates_memory_when_omitted():
    analyst = ChatAnalyst()

    assert analyst.memory == {}


def test_chat_analyst_returns_evidence_and_trace():
    df = pd.DataFrame({"Row ID": [38123, 38124, 38125], "Postal Code": [1, 2, 3], "Region": ["West", "East", "West"], "Profit": [100, 20, 50]})

    result = ChatAnalyst().ask(df, "What region has the highest profit?")

    assert result["trace"]["tool"] == "aggregate_by_category"
    assert "West" in result["answer"]
    assert "Dimension: Region" in result["evidence"]
    assert "Metric: Profit" in result["evidence"]


def test_chat_analyst_handles_empty_question():
    result = ChatAnalyst().ask(pd.DataFrame({"value": [1]}), " ")

    assert result["confidence"] == "Low"
    assert result["trace"]["status"] == "error"


def test_chat_analyst_passes_conversation_context():
    analyst = ChatAnalyst()
    conversation = [{"question": "What region has the highest profit?", "answer": "West is highest."}]

    result = analyst.ask(pd.DataFrame({"Region": ["West"], "Profit": [100]}), "How much higher is it?", conversation)

    assert result["trace"]["tool"] == "aggregate_by_category"


def test_group_query_selects_semantic_columns_and_validates_metadata():
    df = pd.DataFrame({"Row ID": [1, 2, 3, 4], "Order ID": [11, 12, 13, 14], "Postal Code": [1, 2, 3, 4], "Region": ["West", "East", "West", "East"], "Profit": [100, 20, 50, 10]})

    result = ChatAnalyst().ask(df, "Which region has the highest profit?")

    assert result["trace"]["tool"] == "aggregate_by_category"
    assert result["trace"]["status"] == "success"
    assert result["evidence"].startswith("Dimension: Region; Metric: Profit; Aggregation: SUM")
    assert result["trace"]["records"] == 2


def test_group_query_does_not_guess_missing_dimension():
    df = pd.DataFrame({"State": ["CA", "NY"], "Profit": [10, 20]})

    result = ChatAnalyst().ask(df, "Which region has the highest profit?")

    assert result["trace"]["status"] == "error"
    assert "does not contain a matching field" in result["answer"]


def test_group_query_selects_category_and_sales():
    df = pd.DataFrame({"Customer ID": [1, 2, 3], "Category": ["A", "B", "A"], "Sales": [10, 20, 30]})

    result = ChatAnalyst().ask(df, "Which category has the highest sales?")

    assert "Dimension: Category; Metric: Sales" in result["evidence"]


def test_single_metric_aggregation_mapping():
    df = pd.DataFrame({"Profit": [10, 20, 30], "Discount": [0.1, 0.2, 0.3]})

    total = ChatAnalyst().ask(df, "What is total profit?")
    maximum = ChatAnalyst().ask(df, "What is the maximum discount?")
    median = ChatAnalyst().ask(df, "What is the median profit?")

    assert total["trace"]["tool"] == "aggregate_metric"
    assert "Aggregation: Sum" in total["evidence"]
    assert "Aggregation: Max" in maximum["evidence"]
    assert "Aggregation: Median" in median["evidence"]


def test_follow_up_uses_previous_group_context():
    analyst = ChatAnalyst()
    df = pd.DataFrame({"Region": ["Central", "East", "Central", "East"], "Profit": [100, 20, 50, 10]})

    first = analyst.ask(df, "Which region has the highest profit?")
    second = analyst.ask(df, "How much higher is it than the second region?", [{"question": "Which region has the highest profit?", "answer": first["answer"]}])

    assert analyst.conversation_memory["last_dimension"] == "Region"
    assert second["trace"]["tool"] == "aggregate_by_category"
    assert "higher than the second-ranked Region" in second["answer"]


def test_affects_profit_routes_to_correlation_without_dimension():
    df = pd.DataFrame({"Sales": [1, 2, 3], "Profit": [2, 4, 6], "Quantity": [3, 2, 1]})

    result = ChatAnalyst().ask(df, "What affects profit the most?")

    assert result["trace"]["tool"] == "correlation_analysis"


def test_conversation_memory_tracks_last_group_result():
    analyst = ChatAnalyst()
    df = pd.DataFrame({"Category": ["A", "B"], "Sales": [20, 10]})

    analyst.ask(df, "Which category has the highest sales?")

    assert analyst.conversation_memory["last_dimension"] == "Category"
    assert analyst.conversation_memory["last_metric"] == "Sales"
    assert analyst.conversation_memory["last_entity"] == "A"


def test_follow_up_prefers_current_dimension_over_memory_dimension():
    analyst = ChatAnalyst()
    df = pd.DataFrame({"Category": ["A", "B"], "Product": ["P1", "P2"], "Sales": [20, 10]})

    analyst.ask(df, "Which category has the highest sales?")
    result = analyst.ask(df, "Show the top 5 products from it?")

    assert result["trace"]["tool"] == "aggregate_by_category"
    assert "Dimension: Product" in result["evidence"]


def test_average_follow_up_uses_metric_without_inheriting_dimension():
    analyst = ChatAnalyst()
    df = pd.DataFrame({"Region": ["North", "South"], "Profit": [10, 30]})

    analyst.ask(df, "Which region has the highest profit?")
    result = analyst.ask(df, "What is the average?")

    assert result["trace"]["tool"] == "aggregate_metric"
    assert "Metric: Profit" in result["evidence"]
    assert "Groups analyzed" not in result["evidence"]
    assert "across Region groups" not in result["answer"]


def test_explicit_grouped_average_keeps_dimension():
    result = ChatAnalyst().ask(
        pd.DataFrame({"Region": ["North", "South"], "Profit": [10, 30]}),
        "What is the average profit by region?",
    )

    assert result["trace"]["tool"] == "aggregate_by_category"
    assert "Dimension: Region" in result["evidence"]
    assert "Aggregation: MEAN" in result["evidence"]