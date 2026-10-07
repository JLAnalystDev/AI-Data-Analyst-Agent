import pandas as pd
import pytest

from analyzer.profiler import analyze_missing_values, profile_dataset
from analyzer.quality import check_duplicates, generate_duplicate_quality_checks, run_quality_checks
from analyzer.statistics import build_stats_table, describe_numeric_columns, profit_metrics
from analyzer.visualization import build_visualizations


def test_profile_dataset_counts_and_types():
    df = pd.DataFrame(
        {
            "customer_state": ["SP", "RJ", "SP", None],
            "sales": [100.0, 220.5, 150.0, 90.0],
            "order_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]),
        }
    )

    result = profile_dataset(df)

    assert result["rows"] == 4
    assert result["columns"] == 3
    assert result["missing_values"]["customer_state"] == 1
    assert "sales" in result["numeric_columns"]
    assert "order_date" in result["datetime_columns"]


def test_analyze_missing_values_finds_structural_missingness():
    df = pd.DataFrame(
        {
            "Market": ["US"] * 20 + ["EU"] * 20,
            "Region": ["West"] * 20 + ["East"] * 20,
            "Profit": [None] * 20 + list(range(1, 21)),
            "Sales": list(range(1, 41)),
        }
    )

    result = analyze_missing_values(df, df.isna().sum().to_dict())

    assert result["structural"]["Profit"] == {
        "missing_count": 20,
        "missing_pct": 50.0,
        "explanation": "Profit is missing for 20 rows (50.0%) — present for Market in EU, but essentially absent for US.",
    }
    assert result["unexplained"] == {}


def test_analyze_missing_values_keeps_unexplained_and_skips_zero_counts():
    df = pd.DataFrame(
        {"Category": ["A", "A", "B", "A"], "Profit": [1.0, None, None, 2.0], "Sales": [10, 20, 30, 40]}
    )

    result = analyze_missing_values(df, {"Profit": 2, "Sales": 0})

    assert result["structural"] == {}
    assert result["unexplained"]["Profit"] == {
        "missing_count": 2,
        "missing_pct": 50.0,
        "explanation": None,
    }


def test_quality_checks_flag_missing_and_duplicates():
    df = pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 3],
            "amount": [10, None, 30, 40],
            "category": ["A", "A", "B", "C"],
        }
    )

    issues = run_quality_checks(df)

    assert not any(issue["type"] == "duplicate_rows" for issue in issues)
    assert any(issue["type"] == "missing_values" for issue in issues)


def test_quality_checks_flag_exact_duplicate_rows():
    df = pd.DataFrame(
        {
            "Row ID": [1, 1],
            "Order ID": ["A1", "A1"],
            "amount": [10, 10],
        }
    )

    issues = run_quality_checks(df)

    assert any(issue["type"] == "duplicate_rows" for issue in issues)


def test_duplicate_check_does_not_flag_expected_identifier_repeats():
    df = pd.DataFrame(
        {
            "Row ID": [1, 2, 3, 4],
            "Order ID": ["A1", "A1", "A2", "A2"],
            "Customer ID": ["C1", "C1", "C2", "C2"],
        }
    )

    report = check_duplicates(df)

    assert report["flagged_issues"] == []
    assert report["identifier_columns"]["Row ID"]["classification"] == "unique_key"
    assert report["identifier_columns"]["Order ID"]["classification"] == "expected_repeats"
    assert not any(issue["type"] == "duplicate_rows" for issue in run_quality_checks(df))


def test_generate_duplicate_quality_checks_returns_ui_shape():
    df = pd.DataFrame(
        {
            "Row ID": [1, 1, *range(2, 100)],
            "Order ID": ["A1", "A1", *(["A2"] * 98)],
        }
    )

    checks = generate_duplicate_quality_checks(df)

    assert [check["type"] for check in checks] == ["duplicate_rows", "duplicate_ids"]
    assert all(set(check) == {"type", "message"} for check in checks)
    assert "Order ID" not in " ".join(check["message"] for check in checks)


def test_describe_numeric_columns_returns_summary():
    df = pd.DataFrame({"sales": [10, 20, 30, 40, 50]})

    summary = describe_numeric_columns(df)

    assert summary["count"] == 5
    assert summary["mean"] == 30.0
    assert summary["std"] > 0


def test_build_stats_table_includes_percentiles_and_plain_summary():
    df = pd.DataFrame({"Profit": [-10, 0, 5, 9, 20, 40, 100], "Category": ["A"] * 7})

    table = build_stats_table(df)

    assert len(table) == 1
    row = table[0]
    assert row["column"] == "Profit"
    assert row["count"] == 7
    assert row["q25"] < row["median"] < row["q75"]
    assert row["pct_negative"] > 0
    assert "Half of the 7 values" in row["summary"]


def test_build_stats_table_skips_columns_with_no_data():
    df = pd.DataFrame({"empty_numeric": [None, None], "Category": ["A", "B"]})

    assert build_stats_table(df) == []


def test_profit_metrics_returns_requested_dictionary_shape():
    df = pd.DataFrame(
        {
            "Category": ["A", "A", "B"],
            "Sub-Category": ["X", "Y", "X"],
            "Sales": [10, 20, 30],
            "Quantity": [1, 2, 3],
            "Discount": [0.0, 0.1, 0.2],
            "Profit": [5, -2, 3],
            "Shipping Cost": [1, 2, 3],
        }
    )

    metrics = profit_metrics(df)

    assert set(metrics) == {
        "profit_by_category",
        "profit_by_subcategory",
        "negative_profit_pct",
        "negative_profit_by_category",
        "corr_matrix",
    }
    assert metrics["profit_by_category"]["sum"] == {"A": 3, "B": 3}
    assert metrics["negative_profit_pct"] == pytest.approx(100 / 3)
    assert metrics["negative_profit_by_category"] == {"A": 1}


def test_profit_metrics_skips_string_typed_columns():
    df = pd.DataFrame(
        {
            "Category": ["A", "A", "B"],
            "Sub-Category": ["X", "Y", "X"],
            "Profit": ["5", "-2", "3"],
            "Quantity": ["1", "2", "3"],
            "Discount": ["0.0", "0.1", "0.2"],
        }
    )

    metrics = profit_metrics(df)

    assert metrics == {}
    assert "profit_by_category" not in metrics


def test_build_visualizations_returns_chart_specs():
    df = pd.DataFrame({"category": ["A", "B", "A"], "value": [10, 20, 15]})

    charts = build_visualizations(df)

    assert len(charts) >= 2
    assert all("title" in chart for chart in charts)
