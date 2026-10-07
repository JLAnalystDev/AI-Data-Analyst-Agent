import os
import json
import pytest
from pathlib import Path

from agent.llm_client import OpenAIAnalysisClient
from reports.generator import ReportGenerator


def test_build_prompt_requires_evidence_based_json_insights():
    prompt = OpenAIAnalysisClient()._build_prompt({"rows": 10, "columns": 3, "stats": {"Profit": {"mean": 4.2}}})

    assert "3-5 MOST IMPORTANT, ACTIONABLE findings" in prompt
    assert "Return ONLY valid JSON" in prompt
    assert '"business_impact"' in prompt
    assert '"Profit"' in prompt


def test_fallback_summary_is_human_readable_text():
    """Fallback insights must be plain, readable text for the UI and reports -
    not a JSON blob the user would have to parse themselves to read."""
    summary = OpenAIAnalysisClient()._fallback_summary({"rows": 10, "columns": 3, "issues": []})

    with pytest.raises(json.JSONDecodeError):
        json.loads(summary)
    assert "10 rows" in summary
    assert "3 columns" in summary


def test_metric_summary_returns_readable_narrative_not_raw_json():
    """Business metrics (profit_by_category, corr_matrix, etc.) must be turned into
    plain-English sentences, not dumped back out as a raw JSON object."""
    summary = OpenAIAnalysisClient().summarize_analysis(
        {
            "stats": {
                "profit_by_category": {"sum": {"A": 10}},
                "negative_profit_pct": 25.0,
            }
        }
    )

    with pytest.raises(json.JSONDecodeError):
        json.loads(summary)
    assert "25.0% of all order lines lose money" in summary


def test_openai_client_returns_summary(monkeypatch):
    class FakeResponse:
        def __init__(self):
            self.choices = [type("Choice", (), {"message": type("Message", (), {"content": "The dataset looks healthy."})()})()]

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def responses(self):
            return type("Responses", (), {"create": lambda self, **kwargs: FakeResponse()})()

    monkeypatch.setattr("agent.llm_client.OpenAI", FakeClient)
    client = OpenAIAnalysisClient(api_key="test-key", model="gpt-4o-mini")

    summary = client.summarize_analysis({"rows": 10, "columns": 3, "issues": []})

    assert "healthy" in summary.lower()


def test_report_generator_creates_html_and_pdf(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)
    report = {
        "title": "Sales Summary",
        "dataset_name": "sales.csv",
        "profile": {"rows": 10, "columns": 3},
        "quality": {"issues": []},
        "statistics": {"mean": 42.0},
    }

    html_path, pdf_path = generator.generate(report)

    assert Path(html_path).exists()
    assert Path(pdf_path).exists()
