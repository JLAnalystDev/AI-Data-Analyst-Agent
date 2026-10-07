import pandas as pd
import pytest

from analyzer.inferential import chi_square_test, correlation_significance, independent_t_test, one_way_anova


def test_welch_t_test_reports_confidence_interval_and_practical_significance():
    df = pd.DataFrame({"group": ["A"] * 10 + ["B"] * 10, "value": list(range(10)) + list(range(4, 14))})

    result = independent_t_test(df, "value", "group", "A", "B")

    assert result["confidence_interval"][0] <= result["mean_difference"] <= result["confidence_interval"][1]
    assert result["sample_sizes"] == {"A": 10, "B": 10}
    assert "practical_significance" in result
    assert "limitations" in result


def test_anova_reports_eta_squared_and_assumption_summary():
    df = pd.DataFrame({"group": ["A"] * 8 + ["B"] * 8 + ["C"] * 8, "value": list(range(8)) + list(range(10, 18)) + list(range(20, 28))})

    result = one_way_anova(df, "value", "group")

    assert 0 <= result["eta_squared"] <= 1
    assert 0 <= result["omega_squared"] <= 1
    assert "assumptions" in result
    assert "sample_sizes" in result


def test_chi_square_reports_cramers_v_and_expected_count_warning():
    df = pd.DataFrame({"left": ["A", "A", "B", "B"] * 3, "right": ["X", "Y"] * 6})

    result = chi_square_test(df, "left", "right")

    assert 0 <= result["cramers_v"] <= 1
    assert "expected_count_warning" in result
    assert "limitations" in result


def test_correlation_supports_spearman_and_pairwise_sample_sizes():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [5, 4, None, 2, 1], "z": [1, 1, 2, 3, 5]})

    result = correlation_significance(df, method="spearman")

    assert result["method"] == "spearman"
    assert result["pairwise_sample_sizes"]["x"]["y"] == 4
    assert result["correlations"]["x"]["y"]["p_value"] >= 0
    assert result["multiple_testing"]["comparisons"] == 3


def test_invalid_correlation_method_is_rejected():
    with pytest.raises(ValueError, match="pearson or spearman"):
        correlation_significance(pd.DataFrame({"x": [1, 2], "y": [2, 1]}), method="kendall")
