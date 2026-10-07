"""Professional HTML and PDF report generation (Phase 21).

The report layout is a deliberately separated set of sections:
  1. Executive Summary
  2. Data Quality
  3. Descriptive Statistics
  4. Analytical Findings
  5. Statistical Evidence
  6. Insights
  7. Limitations
  8. Methodology & Evidence Provenance

Every user- or dataset-derived value is HTML-escaped before it reaches the
artifact. PDF generation fails loudly (RuntimeError) if reportlab is missing
or the produced PDF fails structural/readability verification - a PDF is never
silently claimed to have succeeded.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
except ImportError:  # pragma: no cover - installed as a declared project dependency.
    colors = None
    letter = None
    ParagraphStyle = None
    getSampleStyleSheet = None
    canvas = None
    Paragraph = None
    SimpleDocTemplate = None
    Spacer = None
    Table = None
    TableStyle = None

REPORTLAB_AVAILABLE = all(name is not None for name in (colors, Table, SimpleDocTemplate, Paragraph, canvas))

EXECUTIVE_SUMMARY = "Executive Summary"
DATA_QUALITY = "Data Quality"
DESCRIPTIVE_STATISTICS = "Descriptive Statistics"
ANALYTICAL_FINDINGS = "Analytical Findings"
STATISTICAL_EVIDENCE = "Statistical Evidence"
INSIGHTS = "Insights"
LIMITATIONS = "Limitations"
METHODOLOGY = "Methodology & Evidence Provenance"

SECTION_ORDER = (
    EXECUTIVE_SUMMARY,
    DATA_QUALITY,
    DESCRIPTIVE_STATISTICS,
    ANALYTICAL_FINDINGS,
    STATISTICAL_EVIDENCE,
    INSIGHTS,
    LIMITATIONS,
    METHODOLOGY,
)

MIN_PDF_BYTES = 768


def report_artifact_path(stored: Optional[str], output_dir: str | os.PathLike[str] | None = None) -> Path:
    """Resolve a stored report path to a path inside the report output root.

    The path persisted in the database is treated as untrusted: only the
    basename is kept and re-joined under the fixed output directory, so a
    tampered stored path can never reach outside ``reports/output`` (guards
    against arbitrary file reads via report preview/download).
    """
    root = Path(output_dir or "reports/output")
    if not stored:
        raise ValueError("report artifact is missing from the saved record")
    name = Path(str(stored)).name
    if not name:
        raise ValueError("report artifact has no file name")
    return root / name


def _verify_pdf(pdf_path: Path) -> None:
    """Confirm a generated PDF is real and readable before claiming success.

    Structural checks (PDF header, trailing %%EOF, minimum size) always run.
    When the optional ``pypdf`` readability verifier is installed, the file is
    also opened and must yield extractable text. A failure raises RuntimeError
    so the caller can never treat a broken artifact as a successful report.
    """
    raw = pdf_path.read_bytes()
    if not raw.startswith(b"%PDF-"):
        raise RuntimeError("PDF verification failed: file does not start with %PDF- header.")
    if len(raw) < MIN_PDF_BYTES:
        raise RuntimeError(f"PDF verification failed: file is only {len(raw)} bytes (< {MIN_PDF_BYTES}).")
    if b"%%EOF" not in raw[-2048:]:
        raise RuntimeError("PDF verification failed: trailer is missing the %%EOF marker.")

    try:
        import pypdf  # optional readability verifier
    except ImportError:
        return  # structural verification only when the verifier is not installed.

    try:
        reader = pypdf.PdfReader(str(pdf_path))
        page_count = len(reader.pages)
        text = "".join((page.extract_text() or "") for page in reader.pages)
    except Exception as exc:  # pragma: no cover - defensive against corrupt output.
        raise RuntimeError(f"PDF readability verification failed: {exc}") from exc
    if page_count < 1:
        raise RuntimeError("PDF readability verification failed: no pages were produced.")
    if not text.strip():
        raise RuntimeError("PDF readability verification failed: the document contains no extractable text.")


class ReportGenerator:
    """Generate professional HTML and real PDF reports from analytics results."""

    def __init__(self, output_dir: str | os.PathLike[str] | None = None) -> None:
        self.output_dir = Path(output_dir or "reports/output")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Public entry points
    # ------------------------------------------------------------------ #

    def generate(self, report: Dict[str, Any]) -> tuple[str, str]:
        title = str(report.get("title", "AI Data Analysis Report"))
        dataset_name = str(report.get("dataset_name", "dataset"))

        safe_stem = self._safe_filename_stem(dataset_name)
        html_path = self.output_dir / f"{safe_stem}_report.html"
        pdf_path = self.output_dir / f"{safe_stem}_report.pdf"

        html_path.write_text(self._build_html(report, title, dataset_name), encoding="utf-8")
        try:
            self._build_pdf(pdf_path, report, title, dataset_name)
            _verify_pdf(pdf_path)
        except Exception:
            pdf_path.unlink(missing_ok=True)
            raise
        return str(html_path), str(pdf_path)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _safe_filename_stem(self, value: Any) -> str:
        """Convert user-provided dataset names into a safe file stem without path traversal or invalid characters."""
        raw = str(value or "analysis").strip()
        safe = html.unescape(raw)
        safe = safe.replace("/", "_").replace("\\", "_")
        safe = safe.replace(":", "_").replace("*", "_").replace("?", "_")
        safe = safe.replace("<", "_").replace(">", "_").replace("|", "_")
        safe = safe.replace('"', "_").replace("'", "_")
        safe = safe.replace("\n", "_").replace("\r", "_")
        safe = safe.replace(" ", "_")
        safe = "".join(ch for ch in safe if ch.isalnum() or ch in {"_", "-", "."})
        safe = safe.strip("._-") or "analysis"
        return safe[:120]

    def _safe_text(self, value: Any) -> str:
        """Escape all user-controlled content before embedding it in HTML or PDF output."""
        return html.escape(str(value), quote=True)

    def _get(self, report: Dict[str, Any], key: str, default: Any = None) -> Any:
        return report.get(key, default)

    def _issues(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        quality = self._get(report, "quality") or {}
        return list(quality.get("issues") or [])

    def _issue_counts(self, report: Dict[str, Any]) -> Dict[str, int]:
        quality = self._get(report, "quality") or {}
        return dict(quality.get("counts_by_type") or {})

    def _insights(self, report: Dict[str, Any]) -> Iterable[Any]:
        insights = self._get(report, "insights") or []
        if isinstance(insights, str):
            return [part.strip() for part in insights.split("\n\n") if part.strip()]
        return insights

    def _stat_rows(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        descriptive = self._get(report, "descriptive") or {}
        return list(descriptive.get("rows") or [])

    def _stat_evidence(self, report: Dict[str, Any]) -> Dict[str, Any]:
        return self._get(report, "statistical_evidence") or {}

    def _tests(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        return list(self._stat_evidence(report).get("tests") or [])

    def _limitations(self, report: Dict[str, Any]) -> List[str]:
        return [str(item) for item in (self._get(report, "limitations") or [])]

    def _methodology(self, report: Dict[str, Any]) -> List[str]:
        return [str(item) for item in (self._get(report, "methodology") or [])]

    def _provenance(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        return list(self._get(report, "provenance") or [])

    def _findings(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        return list(self._get(report, "findings") or [])

    def _summary(self, report: Dict[str, Any]) -> Dict[str, Any]:
        return dict(self._get(report, "summary") or {})

    def _profile(self, report: Dict[str, Any]) -> Dict[str, Any]:
        return dict(self._get(report, "profile") or {})

    # ------------------------------------------------------------------ #
    # HTML
    # ------------------------------------------------------------------ #

    def _build_html(self, report: Dict[str, Any], title: str, dataset_name: str) -> str:
        profile = self._profile(report)
        issues = self._issues(report)
        counts = self._issue_counts(report)
        insights = list(self._insights(report))
        stat_rows = self._stat_rows(report)
        evidence = self._stat_evidence(report)
        tests = self._tests(report)
        findings = self._findings(report)
        limitations = self._limitations(report)
        methodology = self._methodology(report)
        provenance = self._provenance(report)
        summary = self._summary(report)
        generated_at = self._safe_text(report.get("generated_at") or "")

        safe_title = self._safe_text(title)
        safe_dataset = self._safe_text(dataset_name)
        rows = summary.get("rows", profile.get("rows", 0))
        columns = summary.get("columns", profile.get("columns", 0))

        counts_html = "".join(
            f"<li>{self._safe_text(issue_type)}: {count}</li>"
            for issue_type, count in sorted(counts.items())
        )
        issue_html = "".join(
            f"<li><strong>{self._safe_text(issue.get('type', 'issue'))}:</strong> {self._safe_text(issue.get('message', ''))}</li>"
            for issue in issues
        ) or "<li>No data quality issues detected.</li>"

        descriptive_html = "".join(
            f"""
            <tr><td class="col">{self._safe_text(row.get('column', ''))}</td>
            <td>{self._safe_text(row.get('count', ''))}</td>
            <td>{self._safe_text(row.get('mean', ''))}</td>
            <td>{self._safe_text(row.get('median', ''))}</td>
            <td>{self._safe_text(row.get('std', ''))}</td>
            <td>{self._safe_text(row.get('min', ''))}</td>
            <td>{self._safe_text(row.get('q25', ''))}</td>
            <td>{self._safe_text(row.get('q75', ''))}</td>
            <td>{self._safe_text(row.get('max', ''))}</td>
            <td>{self._safe_text(row.get('pct_negative', ''))}</td></tr>"""
            for row in stat_rows
        )
        if not descriptive_html:
            descriptive_html = "<tr><td colspan=\"10\">No descriptive statistics available (no numeric columns detected).</td></tr>"

        findings_html = "".join(
            f"<li><strong>{self._safe_text(f.get('rank', ''))}. {self._safe_text(f.get('title', 'Finding'))}</strong><br/>"
            f"{self._safe_text(f.get('finding', ''))}"
            + (f"<br/><em>Evidence:</em> {self._safe_text(f.get('class', ''))} on {self._safe_text(f.get('metric', ''))}"
               + (f" × {self._safe_text(f.get('dimension', ''))}" if f.get("dimension") else "") + "</em>")
            + "</li>"
            for f in findings
        ) or "<li>No evidence-backed analytical findings were identified above the ranking threshold.</li>"

        tests_html = "".join(
            f"<li><strong>{self._safe_text(test.get('test', 'Statistical test'))}</strong> — "
            f"p={self._safe_text(test.get('p_value', ''))}<br/>{self._safe_text(test.get('interpretation', ''))}<br/>"
            f"<em>Columns:</em> {self._safe_text(', '.join(test.get('columns') or []))}</li>"
            for test in tests
        ) or "<li>No inferential tests were triggered or available for this dataset.</li>"

        corr_evidence = evidence.get("correlations") or {}
        corr_html = ""
        if corr_evidence.get("runs") and corr_evidence.get("significant_pairs"):
            corr_html = "<ul>" + "".join(
                f"<li><strong>{self._safe_text(pair['columns'][0])} ↔ {self._safe_text(pair['columns'][1])}</strong> — "
                f"r={self._safe_text(pair.get('r', ''))}, p={self._safe_text(pair.get('p_value', ''))}</li>"
                for pair in corr_evidence["significant_pairs"]
            ) + "</ul>"
        elif corr_evidence.get("runs"):
            corr_html = "<li>No correlation pairs reached significance after multiple-testing correction.</li>"
        elif corr_evidence.get("reason"):
            corr_html = f"<li>{self._safe_text(corr_evidence['reason'])}</li>"
        if corr_html.startswith("<li>"):
            corr_html = f"<ul>{corr_html}</ul>"

        insight_html = "".join(
            f"<li><strong>{self._safe_text(item.get('title', 'Insight'))}</strong> — {self._safe_text(item.get('finding', ''))}"
            f"{' <em>(AI-generated)</em>' if item.get('source') == 'ai_assistant' else ''}</li>"
            if isinstance(item, dict) else f"<li>{self._safe_text(item)}</li>"
            for item in insights
        ) or "<li>No AI insights were provided for this report.</li>"

        limitations_html = "".join(
            f"<li>{self._safe_text(item)}</li>" for item in limitations
        ) or "<li>No limitations recorded for this report.</li>"

        methodology_html = "".join(
            f"<li>{self._safe_text(step)}</li>" for step in methodology
        )
        provenance_html = "".join(
            f"<tr><td>{self._safe_text(record.get('section', ''))}</td>"
            f"<td>{self._safe_text(record.get('source', ''))}</td>"
            f"<td>{self._safe_text(record.get('tool', ''))}</td>"
            f"<td>{self._safe_text(record.get('rows_analyzed', ''))}</td>"
            f"<td>{self._safe_text(record.get('generated_at', ''))}</td></tr>"
            for record in provenance
        ) or "<tr><td colspan=\"5\">No provenance records available.</td></tr>"

        summary_html = (f"<ul>"
                        f"<li><strong>Rows:</strong> {self._safe_text(rows)}</li>"
                        f"<li><strong>Columns:</strong> {self._safe_text(columns)}</li>"
                        f"<li><strong>Data quality grade:</strong> {self._safe_text(summary.get('data_quality_grade', ''))}</li>"
                        f"<li><strong>Quality issues:</strong> {self._safe_text(summary.get('issue_count', len(issues)))}</li>"
                        f"<li><strong>Statistical tests run:</strong> {self._safe_text(summary.get('statistical_tests_run', len(tests)))}</li>"
                        f"<li><strong>Significant relationships:</strong> {self._safe_text(summary.get('significant_relationships', ''))}</li>"
                        f"<li><strong>Significant correlation pairs:</strong> {self._safe_text(summary.get('correlation_pairs_significant', ''))}</li></ul>")

        return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{safe_title}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 30px; background: #f8fafc; color: #0f172a; }}
        h1 {{ color: #1f2937; border-bottom: 3px solid #1d4ed8; padding-bottom: 10px; }}
        h2 {{ color: #1f2937; }}
        .sub {{ color: #475569; font-size: 0.9em; margin-bottom: 24px; }}
        .card {{ border: 1px solid #e5e7eb; border-radius: 10px; padding: 20px; margin-bottom: 20px; background: white; }}
        ul {{ line-height: 1.8; }}
        table {{ border-collapse: collapse; width: 100%; font-size: 0.85em; }}
        th, td {{ border: 1px solid #d1d5db; padding: 6px 8px; text-align: left; }}
        th {{ background: #eff6ff; }}
        td.col {{ font-weight: bold; }}
        .kicker {{ color: #1d4ed8; text-transform: uppercase; font-size: 0.7em; letter-spacing: 1px; margin: 0; }}
        .meta {{ color: #475569; font-size: 0.85em; }}
    </style>
</head>
<body>
    <h1>{safe_title}</h1>
    <p class="sub"><strong>Dataset:</strong> {safe_dataset}<br>
    <span class="meta">Generated {generated_at}</span></p>

    <div class="card">
        <p class="kicker">Overview</p>
        <h2>{EXECUTIVE_SUMMARY}</h2>
        {summary_html}
    </div>

    <div class="card">
        <p class="kicker">Screening</p>
        <h2>{DATA_QUALITY}</h2>
        {counts_html if counts_html else ""}
        <ul>{issue_html}</ul>
    </div>

    <div class="card">
        <p class="kicker">Distribution</p>
        <h2>{DESCRIPTIVE_STATISTICS}</h2>
        <table>
        <tr><th>Column</th><th>n</th><th>Mean</th><th>Median</th><th>Std</th><th>Min</th><th>Q25</th><th>Q75</th><th>Max</th><th>% negative</th></tr>
        {descriptive_html}
        </table>
    </div>

    <div class="card">
        <p class="kicker">Deterministic, evidence-ranked</p>
        <h2>{ANALYTICAL_FINDINGS}</h2>
        <ul>{findings_html}</ul>
    </div>

    <div class="card">
        <p class="kicker">Inference</p>
        <h2>{STATISTICAL_EVIDENCE}</h2>
        <ul>{tests_html}</ul>
        <h3>Correlation significance</h3>
        {corr_html}
    </div>

    <div class="card">
        <p class="kicker">AI layer</p>
        <h2>{INSIGHTS}</h2>
        <ul>{insight_html}</ul>
    </div>

    <div class="card">
        <p class="kicker">Caveats</p>
        <h2>{LIMITATIONS}</h2>
        <ul>{limitations_html}</ul>
    </div>

    <div class="card">
        <p class="kicker">Reproducibility</p>
        <h2>{METHODOLOGY}</h2>
        <h3>Methodology</h3>
        <ul>{methodology_html}</ul>
        <h3>Evidence provenance</h3>
        <table>
        <tr><th>Section</th><th>Source</th><th>Tool</th><th>Rows analyzed</th><th>Generated at</th></tr>
        {provenance_html}
        </table>
    </div>
</body>
</html>"""

    # ------------------------------------------------------------------ #
    # PDF
    # ------------------------------------------------------------------ #

    def _build_pdf(self, pdf_path: Path, report: Dict[str, Any], title: str, dataset_name: str) -> None:
        if not REPORTLAB_AVAILABLE:
            raise RuntimeError(
                "PDF generation failed: reportlab is not installed. "
                "Install project dependencies with: pip install -r requirements.txt"
            )

        profile = self._profile(report)
        issues = self._issues(report)
        count_entries = list(self._issue_counts(report).items())
        insights_items = list(self._insights(report))
        stat_rows = self._stat_rows(report)
        evidence = self._stat_evidence(report)
        tests = self._tests(report)
        corr_pairs = (evidence.get("correlations") or {}).get("significant_pairs") or []
        findings = self._findings(report)
        limitations = self._limitations(report)
        methodology = self._methodology(report)
        provenance = self._provenance(report)
        summary = self._summary(report)

        story: List[Any] = []
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("reportTitle", parent=styles["Title"], fontSize=20, leading=24, spaceAfter=12)
        section_style = ParagraphStyle("section", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#1d4ed8"), spaceBefore=14, spaceAfter=8)
        body_style = styles["BodyText"]

        story.append(Paragraph(self._safe_text(title), title_style))
        story.append(Paragraph(f"Dataset: {self._safe_text(dataset_name)}", body_style))
        if report.get("generated_at"):
            story.append(Paragraph(f"Generated {self._safe_text(report['generated_at'])}", styles["Italic"]))
        story.append(Spacer(1, 10))

        # 1. Executive summary
        story.append(Paragraph(EXECUTIVE_SUMMARY, section_style))
        exec_rows = [
            ["Rows", self._safe_text(summary.get("rows", profile.get("rows", 0)))],
            ["Columns", self._safe_text(summary.get("columns", profile.get("columns", 0)))],
            ["Data quality grade", self._safe_text(summary.get("data_quality_grade", ""))],
            ["Quality issues", self._safe_text(summary.get("issue_count", len(issues)))],
            ["Statistical tests run", self._safe_text(summary.get("statistical_tests_run", len(tests)))],
            ["Significant relationships", self._safe_text(summary.get("significant_relationships", ""))],
            ["Significant correlation pairs", self._safe_text(summary.get("correlation_pairs_significant", ""))],
        ]
        story.append(self._pdf_table(exec_rows, header=False, background="#eff6ff"))
        story.append(Spacer(1, 12))

        # 2. Data quality
        story.append(Paragraph(DATA_QUALITY, section_style))
        quality_rows = [["Type", "Count", "Message"]]
        for issue in issues:
            quality_rows.append([
                self._safe_text(issue.get("type", "issue")),
                "1",
                self._safe_text(issue.get("message", "")),
            ])
        if not quality_rows[1:]:
            quality_rows.append(["No issues", "0", "No data quality issues detected."])
        story.append(self._pdf_table(quality_rows))
        story.append(Spacer(1, 12))

        # 3. Descriptive statistics
        story.append(Paragraph(DESCRIPTIVE_STATISTICS, section_style))
        stats_rows = [["Column", "n", "Mean", "Median", "Std", "Min", "Q25", "Q75", "Max", "% neg"]]
        for row in stat_rows:
            stats_rows.append([
                self._safe_text(row.get("column", "")),
                self._safe_text(row.get("count", "")),
                self._safe_text(row.get("mean", "")),
                self._safe_text(row.get("median", "")),
                self._safe_text(row.get("std", "")),
                self._safe_text(row.get("min", "")),
                self._safe_text(row.get("q25", "")),
                self._safe_text(row.get("q75", "")),
                self._safe_text(row.get("max", "")),
                self._safe_text(row.get("pct_negative", "")),
            ])
        if len(stats_rows) == 1:
            stats_rows.append(["No numeric columns", "—", "", "", "", "", "", "", "", ""])
        story.append(self._pdf_table(stats_rows))
        story.append(Spacer(1, 12))

        # 4. Analytical findings
        story.append(Paragraph(ANALYTICAL_FINDINGS, section_style))
        finding_texts = [
            f"<b>{self._safe_text(f.get('rank', ''))}. {self._safe_text(f.get('title', 'Finding'))}</b><br/>{self._safe_text(f.get('finding', ''))}"
            for f in findings
        ] or ["No evidence-backed analytical findings were identified above the ranking threshold."]
        for text in finding_texts:
            story.append(Paragraph(text, body_style))
            story.append(Spacer(1, 8))

        # 5. Statistical evidence
        story.append(Paragraph(STATISTICAL_EVIDENCE, section_style))
        test_texts = [
            f"<b>{self._safe_text(test.get('test', 'Statistical test'))}</b> — p={self._safe_text(test.get('p_value', ''))}<br/>{self._safe_text(test.get('interpretation', ''))}"
            for test in tests
        ]
        if test_texts:
            for text in test_texts:
                story.append(Paragraph(text, body_style))
                story.append(Spacer(1, 8))
        else:
            story.append(Paragraph("No inferential tests were triggered or available for this dataset.", body_style))
        corr_rows = [["Pair", "r", "p-value"]]
        for pair in corr_pairs:
            corr_rows.append([
                self._safe_text(" ↔ ".join(pair.get("columns") or [])),
                self._safe_text(pair.get("r", "")),
                self._safe_text(pair.get("p_value", "")),
            ])
        if len(corr_rows) == 1:
            corr_rows.append(["None", "—", "No pair reached significance after multiple-testing correction."])
        story.append(Paragraph("Correlation significance", styles["Heading3"]))
        story.append(self._pdf_table(corr_rows))
        story.append(Spacer(1, 12))

        # 6. Insights
        story.append(Paragraph(INSIGHTS, section_style))
        for item in insights_items:
            if isinstance(item, dict):
                line = f"<b>{self._safe_text(item.get('title', 'Insight'))}</b>: {self._safe_text(item.get('finding', ''))} (AI-generated)"
            else:
                line = self._safe_text(item)
            story.append(Paragraph(line, body_style))
            story.append(Spacer(1, 8))
        if not insights_items:
            story.append(Paragraph("No AI insights were provided for this report.", body_style))

        # 7. Limitations
        story.append(Paragraph(LIMITATIONS, section_style))
        limit_blocks = limitations or ["No limitations recorded for this report."]
        for item in limit_blocks:
            story.append(Paragraph(self._safe_text(item), body_style))
            story.append(Spacer(1, 6))

        # 8. Methodology & evidence provenance
        story.append(Paragraph(METHODOLOGY, section_style))
        for step in methodology:
            story.append(Paragraph(self._safe_text(step), body_style))
            story.append(Spacer(1, 6))
        provenance_rows = [["Section", "Source", "Tool", "Rows analyzed", "Generated at"]]
        for record in provenance:
            provenance_rows.append([
                self._safe_text(record.get("section", "")),
                self._safe_text(record.get("source", "")),
                self._safe_text(record.get("tool", "")),
                self._safe_text(record.get("rows_analyzed", "")),
                self._safe_text(record.get("generated_at", "")),
            ])
        story.append(Spacer(1, 8))
        story.append(Paragraph("Evidence provenance", styles["Heading3"]))
        story.append(self._pdf_table(provenance_rows))

        def _page_setup(canvas_obj, doc_obj):
            canvas_obj.saveState()
            canvas_obj.setTitle(title)
            canvas_obj.setAuthor("AI Data Analyst Agent")
            canvas_obj.setCreator("AI Data Analyst Agent")
            canvas_obj.setSubject("Professional Analytics Report")
            canvas_obj.setKeywords(["analytics", "dataset", "report", "provenance", "methodology"])
            canvas_obj.setFont("Helvetica", 8)
            canvas_obj.drawString(36, 24, "AI Data Analyst Agent")
            canvas_obj.drawRightString(560, 24, f"Page {doc_obj.page}")
            canvas_obj.restoreState()

        doc = SimpleDocTemplate(
            str(pdf_path),
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=45,
        )
        doc.build(story, onFirstPage=_page_setup, onLaterPages=_page_setup)

    def _pdf_table(self, rows: List[List[str]], header: bool = True, background: str = "#dbeafe") -> Table:
        table = Table(rows, repeatRows=1 if header else 0)
        style = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]
        if header and rows:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(background)))
            style.append(("FONT", (0, 0), (-1, 0), "Helvetica-Bold"))
        table.setStyle(TableStyle(style))
        return table