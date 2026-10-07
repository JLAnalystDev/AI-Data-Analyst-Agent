import json
import math

import pandas as pd
import pytest
from scipy import stats

from agent.llm_client import InsightCard, parse_ai_response
from analyzer.inferential import (
    chi_square_test,
    correlation_significance,
    discover_statistical_opportunities,
    one_way_anova,
    independent_t_test,
    StatisticalDependencyError,
)
from reports.generator import ReportGenerator


def test_report_generator_escapes_html_in_dynamic_data():
    generator = ReportGenerator(output_dir="reports/output")
    report = {
        "title": "<script>alert(1)</script>",
        "dataset_name": "<img src=x onerror=alert(1)>",
        "profile": {"rows": 3, "columns": 2},
        "quality": {
            "issues": [
                {"type": "missing_values", "message": "<script>evil()</script>"},
            ]
        },
        "statistics": {"profit_by_category": {"A": 5}},
    }

    html_path, _ = generator.generate(report)
    content = open(html_path, "r", encoding="utf-8").read()

    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in content
    assert "&lt;img src=x onerror=alert(1)&gt;" in content
    assert "&lt;script&gt;evil()&lt;/script&gt;" in content


def test_parse_ai_response_handles_valid_json_and_model_validation():
    payload = json.dumps(
        [
            {
                "title": "Revenue shift",
                "finding": "Sales increased after promotion.",
                "evidence": "Revenue rose by 12% during the campaign.",
                "business_impact": "Margin should improve if the campaign continues.",
                "recommendation": "Scale the campaign to the top two regions.",
                "confidence": 0.87,
            }
        ]
    )

    parsed = parse_ai_response(payload)
    assert len(parsed) == 1
    assert isinstance(parsed[0], InsightCard)
    assert parsed[0].title == "Revenue shift"
    assert parsed[0].confidence == pytest.approx(0.87)


def test_parse_ai_response_returns_empty_list_for_malformed_input():
    assert parse_ai_response("not valid json") == []
    assert parse_ai_response('{"title": "broken"}') == []


def test_inferential_statistics_on_segment_and_category_data():
    df = pd.DataFrame(
        {
            "segment": ["Consumer"] * 8 + ["Corporate"] * 8 + ["Home"] * 8,
            "sales": [120, 150, 135, 145, 125, 155, 140, 130, 210, 250, 230, 240, 220, 260, 235, 245, 160, 180, 170, 185, 165, 175, 190, 172],
            "region": ["East", "West"] * 12,
        }
    )

    t_result = independent_t_test(df, "sales", "segment", "Consumer", "Corporate")
    assert "p_value" in t_result
    assert "significant" in t_result

    chi = chi_square_test(df, "segment", "region")
    assert "chi_square" in chi
    assert "p_value" in chi

    anova = one_way_anova(df, "sales", "segment")
    assert "f_statistic" in anova
    assert "p_value" in anova

    corr = correlation_significance(df[["sales"]])
    assert corr["n"] == 24


def test_discover_statistical_opportunities_returns_actionable_findings():
    df = pd.DataFrame(
        {
            "segment": ["Consumer"] * 4 + ["Corporate"] * 4 + ["Home"] * 4,
            "profit": [8, 9, 10, 11, 40, 42, 41, 39, 75, 77, 76, 74],
            "region": ["East", "West"] * 6,
            "order_date": pd.date_range("2024-01-01", periods=12, freq="10D"),
        }
    )

    findings = discover_statistical_opportunities(df)
    assert findings
    assert all("interpretation" in item for item in findings)
    assert any("segment" in item["test"].lower() for item in findings)


def test_anova_significant_case_has_valid_scipy_result():
    df = pd.DataFrame(
        {
            "group": ["A"] * 8 + ["B"] * 8 + ["C"] * 8,
            "value": [32, 34, 36, 35, 33, 37, 34, 36, 48, 50, 52, 49, 51, 53, 50, 52, 65, 67, 69, 66, 68, 70, 67, 69],
        }
    )

    result = one_way_anova(df, "value", "group")

    assert result["f_statistic"] > 0
    assert 0 < result["p_value"] < 1
    assert result["p_value"] < 0.05
    assert result["significant"] is True


def test_anova_non_significant_case_is_not_forced_significant():
    df = pd.DataFrame(
        {
            "group": ["A"] * 8 + ["B"] * 8 + ["C"] * 8,
            "value": [32, 34, 36, 35, 33, 37, 34, 36, 33, 35, 34, 36, 32, 37, 35, 34, 34, 36, 35, 33, 32, 37, 34, 35],
        }
    )

    result = one_way_anova(df, "value", "group")

    assert result["p_value"] >= 0.05
    assert result["significant"] is False


def test_welch_t_test_matches_scipy_for_unequal_variances():
    df = pd.DataFrame(
        {
            "group": ["A"] * 8 + ["B"] * 8,
            "value": [10, 11, 9, 10, 12, 8, 10, 11, 20, 28, 17, 31, 22, 26, 19, 35],
        }
    )

    actual = independent_t_test(df, "value", "group", "A", "B")
    expected = stats.ttest_ind(df.loc[df["group"] == "A", "value"], df.loc[df["group"] == "B", "value"], equal_var=False)

    assert actual["statistic"] == pytest.approx(expected.statistic)
    assert actual["p_value"] == pytest.approx(expected.pvalue)
    assert actual["degrees_of_freedom"] == pytest.approx(expected.df)
    assert math.isfinite(actual["statistic"])


def test_inferential_analysis_reports_missing_scipy_clearly(monkeypatch):
    monkeypatch.setattr("analyzer.inferential.stats", None)

    with pytest.raises(StatisticalDependencyError, match="pip install -r requirements.txt"):
        independent_t_test(pd.DataFrame({"group": ["A", "A", "B", "B"], "value": [1, 2, 3, 4]}), "value", "group", "A", "B")
