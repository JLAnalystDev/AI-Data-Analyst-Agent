from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from .planner import AnalysisPlan
from .tool_registry import ToolRegistry


@dataclass
class RCAReport:
    """Structured root-cause analysis built only from deterministic evidence."""

    goal: str
    metric: str
    change_detection: Dict[str, Any] = field(default_factory=dict)
    affected_period: Optional[Dict[str, Any]] = None
    segments: List[Dict[str, Any]] = field(default_factory=list)
    alternatives_compared: List[Dict[str, Any]] = field(default_factory=list)
    data_quality: Dict[str, Any] = field(default_factory=dict)
    confounders: List[str] = field(default_factory=list)
    findings: List[str] = field(default_factory=list)
    summary: str = ""
    limitations: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "metric": self.metric,
            "change_detection": self.change_detection,
            "affected_period": self.affected_period,
            "segments": self.segments,
            "alternatives_compared": self.alternatives_compared,
            "data_quality": self.data_quality,
            "confounders": self.confounders,
            "findings": self.findings,
            "summary": self.summary,
            "limitations": self.limitations,
        }


def _step_data(steps: List[Dict[str, Any]], tool: str) -> Dict[str, Any]:
    for step in steps:
        if step.get("tool") == tool and step.get("status") == "success":
            return step.get("result_data") or {}
    return {}


def _change_detection(metric: str, data: Dict[str, Any]) -> Dict[str, Any]:
    totals = data.get("monthly_totals") or {}
    periods = list(totals)
    if len(periods) < 2:
        return {}
    first_value = float(totals[periods[0]])
    last_value = float(totals[periods[-1]])
    change = last_value - first_value
    change_pct = (change / abs(first_value) * 100) if first_value else 0.0
    direction = "increased" if change > 0 else "declined" if change < 0 else "was flat"
    return {
        "metric": metric,
        "direction": direction,
        "first_period": periods[0],
        "first_value": first_value,
        "last_period": periods[-1],
        "last_value": last_value,
        "change": change,
        "change_pct": change_pct,
    }


def _affected_period(goal: str, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    lowered = goal.lower()
    prefers_increase = "increas" in lowered or "rose" in lowered or "rise" in lowered
    preferred = data.get("largest_increase") if prefers_increase else data.get("largest_decline")
    period = preferred or data.get("largest_decline") or data.get("largest_increase")
    if not period:
        return None
    return {
        "start": period.get("start"),
        "end": period.get("end"),
        "start_value": period.get("start_value"),
        "end_value": period.get("end_value"),
        "change": period.get("change"),
        "change_pct": period.get("change_pct"),
        "type": "increase" if period.get("change", 0.0) > 0 else "decline",
    }


def build_rca_report(
    df: pd.DataFrame,
    goal: str,
    plan: AnalysisPlan,
    steps: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
    validation: Dict[str, Any],
    registry: ToolRegistry,
) -> Optional[RCAReport]:
    """Compose a structured RCA report from the executed chain's own outputs.

    Reports are descriptive: every claim originates from deterministic tool
    output and uses guarded language such as "associated with", "contributed
    to", and "strongest observed driver".
    """
    series_data = _step_data(steps, "time_series_analysis")
    trend_data = _step_data(steps, "detect_trend_periods")
    if not series_data and not trend_data:
        return None

    metric = plan.metric or series_data.get("value_col") or "the metric"
    report = RCAReport(goal=goal, metric=metric or "the metric")
    report.change_detection = _change_detection(metric, series_data)
    report.affected_period = _affected_period(goal, trend_data)

    for step in steps:
        if step.get("tool") != "contribution_analysis" or step.get("status") != "success":
            continue
        data = step.get("result_data") or {}
        contributions = data.get("contributions") or []
        if not contributions:
            continue
        top = contributions[0]
        report.segments.append(
            {
                "dimension": data.get("dimension"),
                "basis": data.get("basis"),
                "top_group": top.get("group"),
                "contribution_pct": top.get("contribution_pct"),
                "change": top.get("change"),
            }
        )

    correlation_data = _step_data(steps, "correlation_analysis")
    pairs = (correlation_data.get("pairs") or [])[:3]
    report.alternatives_compared = [
        {
            "left": pair.get("left"),
            "right": pair.get("right"),
            "r": pair.get("r"),
            "direction": pair.get("direction"),
            "strong": pair.get("strong"),
        }
        for pair in pairs
    ]

    report.data_quality = _data_quality(df, validation, registry)
    report.confounders = _confounders(report, goal)
    report.findings = _findings(report)
    report.limitations = [
        "Observational analysis; nothing here establishes causation.",
        "Associations are consistent with the change but do not prove a causal design was used.",
    ]
    report.summary = " ".join(report.findings)
    return report


def _data_quality(df: pd.DataFrame, validation: Dict[str, Any], registry: ToolRegistry) -> Dict[str, Any]:
    result = registry.execute("quality_check", df, {})
    issues = result.get("data", {}).get("issues", []) if result.get("status") == "success" else []
    types = sorted({issue.get("type") for issue in issues if issue.get("type")})
    return {
        "issue_groups": len(issues),
        "issue_types": types,
        "validation_issues": [issue.get("message") for issue in validation.get("issues", [])],
    }


def _confounders(report: RCAReport, goal: str) -> List[str]:
    confounders: List[str] = []
    strong = [pair for pair in report.alternatives_compared if pair.get("strong")]
    if strong:
        pair = strong[0]
        confounders.append(
            f"{pair['left']} and {pair['right']} are strongly correlated (r={pair['r']:.2f}), "
            "consistent with a competing explanation alongside the segment attribution."
        )
    else:
        confounders.append(
            "No strongly correlated alternative measure was observed in the available numeric columns."
        )
    if report.segments and report.segments[0].get("basis") == "total_share":
        confounders.append(
            "Segment totals were compared across the full period rather than within the detected window."
        )
    else:
        confounders.append(
            "Additional dimensions were not modeled jointly; segment conclusions assume the chosen dimension alone."
        )
    return confounders


def _findings(report: RCAReport) -> List[str]:
    findings: List[str] = []
    metric = report.metric or "the metric"

    if report.change_detection:
        change = report.change_detection
        findings.append(
            f"{metric} {change['direction']} from {change['first_value']:,.2f} in {change['first_period']} "
            f"to {change['last_value']:,.2f} in {change['last_period']} ({change['change_pct']:+.1f}%)."
        )
    else:
        findings.append(f"The available data did not allow a period-over-period comparison of {metric}.")

    if report.affected_period:
        period = report.affected_period
        findings.append(
            f"The change coincided with the period {period['start']} to {period['end']} "
            f"(movement of {period['change']:,.2f})."
        )
    else:
        findings.append("No concentrated movement was detected in any consecutive period; the change appears gradual.")

    if report.segments:
        segment = report.segments[0]
        findings.append(
            f"{segment['dimension']} is the dimension most associated with the change: "
            f"{segment['top_group']} contributed {segment['contribution_pct']:.1f}% of the movement, "
            "making it the strongest observed driver among the segments examined."
        )
        if len(report.segments) > 1:
            secondary = report.segments[1]
            findings.append(
                f"{secondary['dimension']} also contributed ({secondary['top_group']}, "
                f"{secondary['contribution_pct']:.1f}% of the movement)."
            )
    else:
        findings.append(f"Segment-level attribution of {metric} could not be measured for the detected period.")

    for confounder in report.confounders:
        findings.append(confounder)

    quality = report.data_quality
    if quality.get("issue_groups"):
        findings.append(
            f"The data-quality scan flagged {quality['issue_groups']} issue group(s) "
            f"({', '.join(quality.get('issue_types') or [])}); findings are reported with that caveat."
        )
    else:
        findings.append("No data-quality issues were flagged by the quality scan.")

    findings.append(
        "These associations are consistent with the observed change and do not establish causation."
    )
    return findings