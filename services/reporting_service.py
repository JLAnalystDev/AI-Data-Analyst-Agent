"""Professional report payload assembly (Phase 21).

Combines the deterministic analysis pipeline (data quality, descriptive
statistics, analytical findings, statistical evidence) with the LLM insight
layer into a single report dict, and attaches evidence provenance for every
section: which tool computed it, with which parameters, over which columns and
how many rows.

Every numeric claim in the report can be traced back to the function that
produced it. AI-generated content is labeled as such instead of being
presented as deterministic analysis.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence

import pandas as pd

from analyzer.inferential import (
    StatisticalDependencyError,
    correlation_significance,
    discover_statistical_opportunities,
)
from analyzer.insights import discover_insights
from analyzer.statistics import build_stats_table

DEFAULT_REPORT_TITLE = "AI Data Analysis Report"
FINDINGS_TOP_K = 8
MAX_CORRELATION_COLS = 8

SECTIONS = (
    "Data Quality",
    "Descriptive Statistics",
    "Analytical Findings",
    "Statistical Evidence",
    "Insights",
    "Limitations",
    "Methodology",
)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _provenance(
    section: str,
    source: str,
    tool: str,
    parameters: Dict[str, Any],
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
) -> Dict[str, Any]:
    return {
        "section": section,
        "source": source,
        "tool": tool,
        "parameters": parameters,
        "columns": list(columns or []),
        "rows_analyzed": int(len(df)),
        "generated_at": _utcnow(),
    }


def _split_insights(insights: Any) -> List[Any]:
    if isinstance(insights, str):
        return [part.strip() for part in insights.split("\n\n") if part.strip()]
    if isinstance(insights, (list, tuple)):
        return list(insights)
    return [insights] if insights else []


def _significant_correlations(corr_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    matrix = corr_result.get("correlations", {})
    names = list(matrix.keys())
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            entry = matrix[left].get(right) or {}
            if entry.get("significant"):
                found.append({
                    "columns": [left, right],
                    "r": entry.get("r"),
                    "p_value": entry.get("p_value"),
                })
    return found


def _notes_for_insights_payload(insights: List[Any]) -> List[Dict[str, Any]]:
    notes = []
    for item in insights:
        if isinstance(item, dict):
            notes.append({
                "title": item.get("title") or item.get("heading") or "Insight",
                "finding": item.get("finding") or item.get("body") or str(item.get("text", "")),
                "source": "ai_assistant",
            })
        elif isinstance(item, str):
            notes.append({"title": "Insight", "finding": item, "source": "ai_assistant"})
    return notes


def build_report_payload(
    df: pd.DataFrame,
    dataset_name: str,
    profile: Dict[str, Any],
    issues: List[Dict[str, Any]],
    stats: Dict[str, Any],
    insights: Any = "",
    title: str = DEFAULT_REPORT_TITLE,
    business_context: str = "",
) -> Dict[str, Any]:
    """Assemble the full professional report payload with evidence provenance."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("build_report_payload expects a pandas DataFrame")

    rows = int(len(df))
    columns = int(len(df.columns))
    column_names = list(profile.get("column_names") or df.columns.tolist())

    # --- 1. Data quality ---------------------------------------------------
    counts_by_type: Dict[str, int] = {}
    for issue in issues:
        issue_type = str((issue or {}).get("type") or "issue")
        counts_by_type[issue_type] = counts_by_type.get(issue_type, 0) + 1
    quality = {
        "issues": [dict(issue) for issue in issues],
        "counts_by_type": counts_by_type,
        "issue_count": len(issues),
    }

    # --- 2. Descriptive statistics ----------------------------------------
    descriptive_rows = build_stats_table(df)
    numeric_columns = list(profile.get("numeric_columns") or df.select_dtypes(include="number").columns.tolist())
    descriptive = {
        "rows": descriptive_rows,
        "numeric_count": len(descriptive_rows),
        "numeric_columns": numeric_columns,
    }

    # --- 3. Analytical findings (deterministic, evidence-ranked) -----------
    # The quality issues were already produced by the analysis pipeline and are
    # reused here (discover_insights folds them into its data-quality finding),
    # avoiding a redundant second run of the full quality checks at scale.
    findings = discover_insights(
        df, business_context=business_context, top_k=FINDINGS_TOP_K, quality_issues=issues
    )

    # --- 4. Statistical evidence -------------------------------------------
    stat_evidence: Dict[str, Any] = {"tests": [], "correlations": {
        "runs": False, "reason": "No numeric columns were available.",
    }}
    inference_limitations: List[str] = []
    try:
        tests = discover_statistical_opportunities(df)
        stat_evidence["tests"] = tests
    except StatisticalDependencyError as exc:  # pragma: no cover - SciPy is a declared dependency.
        stat_evidence["tests"] = []
        inference_limitations.append(str(exc))
    except Exception as exc:  # data shapes that block a given test are recorded, never fatal.
        stat_evidence["tests"] = []
        inference_limitations.append(f"Statistical inference was partially skipped: {exc}")

    numeric_subset = df.select_dtypes(include="number").iloc[:, :MAX_CORRELATION_COLS]
    if not numeric_subset.empty and numeric_subset.shape[1] >= 2:
        try:
            corr_result = correlation_significance(numeric_subset)
            stat_evidence["correlations"] = {
                "runs": True,
                "method": corr_result.get("method"),
                "n": corr_result.get("n"),
                "significant_pairs": _significant_correlations(corr_result),
                "multiple_testing": corr_result.get("multiple_testing"),
                "interpretation": corr_result.get("interpretation", ""),
            }
            inference_limitations.extend(corr_result.get("limitations", []))
        except StatisticalDependencyError as exc:  # pragma: no cover - SciPy is a declared dependency.
            stat_evidence["correlations"] = {"runs": False, "reason": str(exc)}
            inference_limitations.append(str(exc))
        except Exception as exc:  # data shapes that block the test are recorded, never fatal.
            stat_evidence["correlations"] = {"runs": False, "reason": str(exc)}
            inference_limitations.append(f"Correlation significance was skipped: {exc}")

    # --- 5. Insights (AI narrative layer, labeled) -------------------------
    insight_items = _notes_for_insights_payload(_split_insights(insights))

    # --- 6. Limitations ----------------------------------------------------
    limitations: List[str] = []
    limitations.extend(inference_limitations)
    limitations.append("Findings, statistics, and insights are computed from the uploaded data as received; they were not independently audited.")
    limitations.append("Statistical significance (p < 0.05) does not guarantee practical importance; effect sizes must be reviewed in context.")
    limitations.append("Observational analysis describes association, not causation. Business decisions should combine these findings with domain judgment.")
    if insight_items:
        limitations.append("AI-generated insights are synthesized narratives over the same data and may contain inaccuracies; validate before acting.")
    if quality["issue_count"]:
        quality_types = ", ".join(sorted(counts_by_type))
        limitations.append(f"The dataset contains {quality['issue_count']} data quality issue(s) ({quality_types}); results reflecting affected columns should be treated with additional caution.")

    # --- 7. Methodology + evidence provenance ------------------------------
    methodology: List[str] = [
        "1. Dataset loaded and validated; file type and encoding checked.",
        "2. Data quality screening: structural and unexplained missingness, exact duplicate rows, repeated identifiers, and duplicate columns.",
        "3. Descriptive statistics per numeric column: sample size, mean, median, standard deviation, quartiles, range, and negative-value share.",
        "4. Business metric aggregation by segment (profit by category/subcategory) and correlation structure among sales, quantity, discount, profit, and shipping cost.",
        "5. Statistical inference on discovered opportunities: Welch's independent t-test, one-way ANOVA, and chi-square association tests, each with practical-significance framing.",
        "6. Correlation significance testing with Bonferroni multiple-comparison correction on the leading numeric columns.",
        "7. Deterministic evidence-backed insight ranking across movements, associations, outliers, missingness, segment concentration, distributions, and data quality.",
        "8. Generative AI narrative layer summarizing the deterministic findings into plain-language insights.",
        "Every section below records its evidence provenance: the tool, parameters, columns, and number of rows analyzed.",
    ]
    provenance = [
        _provenance("Data Quality", "deterministic_python", "run_quality_checks",
                    {"missingness": "structural+unexplained", "duplicates": True, "identifier_scan": True},
                    df, column_names),
        _provenance("Descriptive Statistics", "deterministic_python", "build_stats_table",
                    {"per_column_percentiles": [0, 25, 50, 75, 100]}, df, numeric_columns),
        _provenance("Analytical Findings", "deterministic_python", "discover_insights",
                    {"top_k": FINDINGS_TOP_K, "ranking_weights": "magnitude/evidence/practicality/relevance/quality/novelty/confidence"},
                    df, column_names),
        _provenance("Statistical Evidence", "statistical_test",
                    "discover_statistical_opportunities + correlation_significance",
                    {"tests": "welch_t/anova/chi_square", "correction": "bonferroni",
                     "correlation_columns_cap": MAX_CORRELATION_COLS},
                    df, column_names),
        _provenance("Insights", "ai_assistant", "llm_narrative_summary",
                    {"evidence_source": "deterministic pipeline above"}, df, column_names),
    ]

    # --- Executive summary -------------------------------------------------
    data_quality_grade = "Clean" if not issues else ("Attention needed" if len(issues) <= 3 else "Review required")
    statistical_tests = stat_evidence.get("tests", [])
    significant_relationships = sum(1 for test in statistical_tests if (test.get("p_value") or 1.0) < 0.05)
    summary = {
        "rows": rows,
        "columns": columns,
        "data_quality_grade": data_quality_grade,
        "issue_count": len(issues),
        "top_findings": [f.get("title") for f in findings[:3] if f.get("title")],
        "statistical_tests_run": len(statistical_tests),
        "significant_relationships": significant_relationships,
        "correlation_pairs_significant": len(stat_evidence.get("correlations", {}).get("significant_pairs", [])),
    }

    return {
        "title": title,
        "dataset_name": dataset_name,
        "generated_at": _utcnow(),
        "profile": profile,
        "quality": quality,
        "statistics": stats,
        "descriptive": descriptive,
        "findings": findings,
        "statistical_evidence": stat_evidence,
        "insights": insight_items,
        "limitations": limitations,
        "methodology": methodology,
        "provenance": provenance,
        "summary": summary,
        "sections": list(SECTIONS),
    }