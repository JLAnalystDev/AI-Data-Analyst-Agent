"""Phase 21: Professional Reporting verifications.

Proves the report pipeline clearly separates the required content types,
attaches evidence provenance to every section, and never claims PDF success
silently: reports must be real, readable, and written to the intended output
directory, and generation must fail loudly when the PDF stack is unavailable
or the produced artifact cannot be verified.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pypdf
import pytest

from analyzer.profiler import profile_dataset
from analyzer.quality import run_quality_checks
from analyzer.statistics import describe_numeric_columns, profit_metrics
from reports import generator as generator_module
from reports.generator import ReportGenerator
from services.reporting_service import SECTIONS, build_report_payload


def _sample_df(n=120) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    sales = rng.normal(400.0, 80.0, n)
    profit = sales * 0.25 + rng.normal(0.0, 5.0, n)
    return pd.DataFrame(
        {
            "Region": np.where(rng.random(n) < 0.4, "West", "East"),
            "Category": rng.choice(["Furniture", "Office", "Tech"], n),
            "Sales": sales,
            "Profit": profit,
            "Quantity": rng.integers(1, 8, n),
            "Order Date": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )


def _payload(df=None, insights="First narrative paragraph.\n\nSecond narrative paragraph."):
    df = df if df is not None else _sample_df()
    profile = profile_dataset(df)
    issues = run_quality_checks(df)
    stats = describe_numeric_columns(df)
    stats.update(profit_metrics(df))
    return build_report_payload(
        df=df,
        dataset_name="sales_sample.csv",
        profile=profile,
        issues=issues,
        stats=stats,
        insights=insights,
    )


# ============================================================================
# Payload assembly — seven clearly separated content types + provenance
# ============================================================================


def test_payload_contains_all_seven_sections():
    payload = _payload()
    slugs = {
        "Data Quality": "quality",
        "Descriptive Statistics": "descriptive",
        "Analytical Findings": "findings",
        "Statistical Evidence": "statistical_evidence",
        "Insights": "insights",
        "Limitations": "limitations",
        "Methodology": "methodology",
    }
    for title, slug in slugs.items():
        assert slug in payload, f"missing section payload for {title}"
    assert payload["sections"] == list(SECTIONS)


def test_payload_insights_are_labeled_as_ai_generated():
    payload = _payload()
    assert len(payload["insights"]) == 2
    assert all(item["source"] == "ai_assistant" for item in payload["insights"])
    assert payload["insights"][0]["finding"] == "First narrative paragraph."
    assert payload["insights"][1]["finding"] == "Second narrative paragraph."


def test_payload_provenance_is_traceable():
    payload = _payload()
    assert payload["provenance"], "expected provenance records"
    for record in payload["provenance"]:
        assert record["section"] in SECTIONS
        assert record["source"] in {"deterministic_python", "statistical_test", "ai_assistant"}
        assert record["tool"]
        assert isinstance(record["rows_analyzed"], int) and record["rows_analyzed"] > 0
        assert record["generated_at"]
    sources = {record["section"] for record in payload["provenance"]}
    assert "Data Quality" in sources
    assert "Statistical Evidence" in sources
    assert "Insights" in sources


def test_payload_quality_has_type_counts():
    payload = _payload()
    assert payload["quality"]["issue_count"] == len(payload["quality"]["issues"])
    assert set(payload["quality"]["counts_by_type"]) == {
        issue["type"] for issue in payload["quality"]["issues"]
    }


def test_payload_statistical_evidence_runs_correlations():
    payload = _payload()
    correlations = payload["statistical_evidence"]["correlations"]
    assert correlations["runs"] is True
    assert any(
        pair["columns"] == ["Sales", "Profit"]
        for pair in correlations["significant_pairs"]
    ), "Profit should be strongly correlated with Sales"
    assert payload["summary"]["correlation_pairs_significant"] >= 1


def test_payload_methodology_lists_reproducible_steps():
    payload = _payload()
    assert len(payload["methodology"]) >= 8
    assert any("provenance" in step.lower() for step in payload["methodology"])
    assert payload["generated_at"]


# ============================================================================
# Artifacts — all sections present, in order, escaped, written to the target dir
# ============================================================================


def test_html_contains_all_sections_in_order(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)
    html, pdf = generator.generate(_payload())
    content = Path(html).read_text(encoding="utf-8")
    positions = [content.find(f"<h2>{section}</h2>") for section in (
        "Executive Summary",
        "Data Quality",
        "Descriptive Statistics",
        "Analytical Findings",
        "Statistical Evidence",
        "Insights",
        "Limitations",
        "Methodology & Evidence Provenance",
    )]
    assert all(position >= 0 for position in positions), content
    assert positions == sorted(positions), "sections must appear in a stable order"


def test_pdf_is_real_readable_and_written_to_intended_directory(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)
    html, pdf = generator.generate(_payload())
    html_path, pdf_path = Path(html), Path(pdf)
    assert html_path.parent == tmp_path.resolve() and pdf_path.parent == tmp_path.resolve()

    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert b"%%EOF" in raw[-2048:]
    assert len(raw) >= 768

    reader = pypdf.PdfReader(str(pdf_path))
    assert len(reader.pages) >= 1
    text = "".join(page.extract_text() or "" for page in reader.pages)
    assert "Executive Summary" in text
    assert "Descriptive Statistics" in text
    assert "Methodology" in text
    assert "Evidence provenance" in text
    assert "Sales" in text
    assert text.strip(), "PDF must contain extractable text"


def test_descriptive_statistics_are_formatted_not_raw_reprs(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)
    html, _ = generator.generate(_payload())
    content = Path(html).read_text(encoding="utf-8")
    assert "<th>Mean</th>" in content
    assert "<th>Median</th>" in content
    assert "count&#x27;" not in content
    assert "'count'" not in content


def test_limitations_and_methodology_are_surfaced_in_html(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)
    html, _ = generator.generate(_payload())
    content = Path(html).read_text(encoding="utf-8")
    assert "Observational analysis describes association, not causation." in content
    assert "1. Dataset loaded and validated" in content


def test_html_escapes_dataset_derived_content(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)
    df = _sample_df()
    df = df.rename(columns={"Sales": "Sales<script>alert('xss')</script>"})
    payload = _payload(df)
    html, _ = generator.generate(payload)
    content = Path(html).read_text(encoding="utf-8")
    assert "<script>" not in content
    assert "&lt;script&gt;" in content


# ============================================================================
# Fail-loud behavior — a PDF is never silently claimed successful
# ============================================================================


def test_no_silent_stub_when_reportlab_missing(tmp_path, monkeypatch):
    generator = ReportGenerator(output_dir=tmp_path)
    monkeypatch.setattr(generator_module, "REPORTLAB_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="reportlab"):
        generator.generate(_payload())
    assert not list(tmp_path.glob("*.pdf")), "a stub PDF must never be left behind"


def test_generation_cleans_up_pdf_when_verification_fails(tmp_path, monkeypatch):
    generator = ReportGenerator(output_dir=tmp_path)
    monkeypatch.setattr(
        generator_module,
        "_verify_pdf",
        lambda pdf_path: (_ for _ in ()).throw(RuntimeError("verification exploded")),
    )
    with pytest.raises(RuntimeError, match="verification exploded"):
        generator.generate(_payload())
    assert not list(tmp_path.glob("*.pdf"))


def test_verifier_rejects_broken_pdf(tmp_path):
    from reports.generator import _verify_pdf

    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf at all")
    with pytest.raises(RuntimeError, match="%PDF"):
        _verify_pdf(broken)

    tiny = tmp_path / "tiny.pdf"
    tiny.write_bytes(b"%PDF-1.4" + b" " * 20)
    with pytest.raises(RuntimeError, match="bytes"):
        _verify_pdf(tiny)


# ============================================================================
# Backwards compatibility — minimal report dict still produces valid artifacts
# ============================================================================


def test_generate_minimal_report_dict_still_works(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)
    html, pdf = generator.generate(
        {
            "title": "AI Data Analysis Report",
            "dataset_name": "mini.csv",
            "profile": {"rows": 10, "columns": 2},
            "quality": {"issues": []},
            "statistics": {"Sales.mean": 42.5},
            "insights": "Line one.\n\nLine two.",
        }
    )
    assert Path(html).exists() and Path(pdf).exists()
    content = Path(html).read_text(encoding="utf-8")
    assert "Executive Summary" in content
    assert "Data Quality" in content
    raw = Path(pdf).read_bytes()
    assert raw.startswith(b"%PDF-") and b"%%EOF" in raw[-2048:]
    reader = pypdf.PdfReader(str(pdf))
    text = "".join(page.extract_text() or "" for page in reader.pages)
    assert "Line one." in text or "Line two." in text
    assert "No inferential tests" in content or "Statistical Evidence" in content