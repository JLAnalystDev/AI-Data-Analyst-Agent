from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from .inferential import correlation_significance
from .quality import run_quality_checks
from .trends import detect_trend_periods

RANKING_WEIGHTS: Dict[str, float] = {
    "magnitude": 0.30,
    "statistical_evidence": 0.15,
    "practical_significance": 0.20,
    "business_relevance": 0.10,
    "data_quality": 0.05,
    "novelty": 0.05,
    "confidence": 0.15,
}

KPI_KEYWORDS = (
    "sales", "revenue", "profit", "margin", "orders", "units",
    "income", "gross", "net", "spend", "profitability",
)

MOVEMENT_MIN_PCT = 10.0
ASSOCIATION_MIN_R = 0.5
MISSINGNESS_MIN_PCT = 5.0
CONCENTRATION_MIN_SHARE = 40.0
SEGMENT_MIN_GAP = 25.0
SKEW_MIN = 1.0
MIN_SCORE = 0.20
MAX_DIMENSIONS = 6
MAX_METRICS = 4


@dataclass
class InsightCandidate:
    """A single evidence-backed insight with a raw magnitude before scoring."""

    class_: str
    metric: str
    dimension: Optional[str]
    period: Optional[str]
    title: str
    finding: str
    evidence: Dict[str, Any]
    magnitude: float
    score: float = 0.0
    factors: Dict[str, float] = field(default_factory=dict)
    rank: int = 0

    @property
    def key(self) -> tuple:
        # Concentration and segment-difference findings describe the same
        # underlying fact (one group's share of a metric across a dimension)
        # from two angles; key them as one family including the top group so
        # only the higher-scored formulation survives ranking.
        if self.class_ in ("concentration", "segment_difference"):
            top_group = ""
            try:
                candidate = (self.evidence or {}).get("top_group")
                if isinstance(candidate, str) and candidate:
                    top_group = candidate
            except Exception:
                top_group = ""
            return ("group_share", self.metric, self.dimension or "", top_group)
        return (self.class_, self.metric, self.dimension or "")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "class": self.class_,
            "title": self.title,
            "finding": self.finding,
            "metric": self.metric,
            "dimension": self.dimension,
            "period": self.period,
            "evidence": self.evidence,
            "factors": self.factors,
            "score": round(self.score, 4),
        }


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _date_col(df: pd.DataFrame) -> Optional[str]:
    for column in df.columns:
        dtype = df[column].dtype
        if isinstance(dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_dtype(dtype):
            return column
    return None


def _numeric_cols(df: pd.DataFrame) -> List[str]:
    columns = []
    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            continue
        if "id" in column.lower():
            continue
        if df[column].notna().sum() < 4:
            continue
        columns.append(column)
    return columns


def _categorical_cols(df: pd.DataFrame) -> List[str]:
    return [
        column
        for column in df.columns
        if not pd.api.types.is_numeric_dtype(df[column])
        and not pd.api.types.is_datetime64_any_dtype(df[column])
    ]


def _missing_pct(df: pd.DataFrame, column: str) -> float:
    if column not in df.columns:
        return 0.0
    return df[column].isna().mean() * 100


def _kpi_word_set(business_context: str) -> set:
    words = set(KPI_KEYWORDS)
    for token in business_context.lower().split():
        token = token.strip(" ,.;:!?_")
        if len(token) > 2:
            words.add(token)
    return words


def _scan_movements(df: pd.DataFrame) -> List[InsightCandidate]:
    dc = _date_col(df)
    if dc is None:
        return []
    candidates: List[InsightCandidate] = []
    # Parse the date column once and reuse it for every metric: identical
    # monthly series, one conversion instead of one per metric.
    parsed_dates = pd.to_datetime(df[dc], errors="coerce")
    for metric in _numeric_cols(df):
        try:
            series = detect_trend_periods(df, dc, metric, parsed_dates=parsed_dates)
        except Exception:
            continue
        for change in (series.get("largest_decline"), series.get("largest_increase")):
            if not change or change.get("change_pct") is None:
                continue
            change_pct = float(change["change_pct"])
            if abs(change_pct) < MOVEMENT_MIN_PCT:
                continue
            direction = "declined" if change_pct < 0 else "increased"
            change_value = float(change["change"])
            start = change["start"]
            end = change["end"]
            is_kpi = any(word in metric.lower() for word in _kpi_word_set(""))
            candidates.append(
                InsightCandidate(
                    class_="kpi_change" if is_kpi else "large_movement",
                    metric=metric,
                    dimension=None,
                    period=f"{start}:{end}",
                    title=f"{metric} {direction} by {abs(change_pct):.1f}% between {start} and {end}",
                    finding=(
                        f"{metric} {direction} by {change_value:,.0f} "
                        f"({abs(change_pct):.1f}%) between {start} and {end} "
                        f"in the monthly series ({len(series.get('periods', []))} periods analyzed)."
                    ),
                    evidence={
                        "metric": metric,
                        "direction": direction,
                        "start": start,
                        "end": end,
                        "start_value": float(change["start_value"]),
                        "end_value": float(change["end_value"]),
                        "change": change_value,
                        "change_pct": round(change_pct, 2),
                        "rows_analyzed": int(len(df)),
                    },
                    magnitude=_clamp(abs(change_pct) / 50.0),
                )
            )
    return candidates


def _scan_associations(df: pd.DataFrame) -> List[InsightCandidate]:
    numeric = _numeric_cols(df)
    if len(numeric) < 2:
        return []
    try:
        result = correlation_significance(df, numeric_cols=numeric, method="pearson")
    except Exception:
        return []
    correlations = result.get("correlations") or {}
    sample_sizes = result.get("pairwise_sample_sizes") or {}
    candidates: List[InsightCandidate] = []
    for index, left in enumerate(correlations):
        for right in list(correlations.keys())[index:]:
            if left == right:
                continue
            entry = correlations[left].get(right) or {}
            r = entry.get("r")
            p_value = entry.get("p_value")
            if r is None or p_value is None:
                continue
            r = abs(float(r))
            if r < ASSOCIATION_MIN_R or not entry.get("significant"):
                continue
            pairwise_n = int(sample_sizes.get(left, {}).get(right) or len(df))
            direction = "positive" if float(entry["r"]) > 0 else "inverse"
            candidates.append(
                InsightCandidate(
                    class_="strong_association",
                    metric=f"{left} & {right}",
                    dimension=None,
                    period=None,
                    title=f"{left} and {right} are strongly associated",
                    finding=(
                        f"{left} and {right} show a {direction} association "
                        f"(r = {r:.2f}, Bonferroni-adjusted p = {p_value:.3g}, n = {pairwise_n}). "
                        "This describes association and does not establish causation."
                    ),
                    evidence={
                        "left": left,
                        "right": right,
                        "r": round(float(entry["r"]), 4),
                        "r_abs": round(r, 4),
                        "p_value": round(float(p_value), 6),
                        "n": pairwise_n,
                        "method": "pearson",
                    },
                    magnitude=r,
                )
            )
    candidates.sort(key=lambda c: c.magnitude, reverse=True)
    return candidates


def _scan_outliers(df: pd.DataFrame) -> List[InsightCandidate]:
    candidates: List[InsightCandidate] = []
    for metric in _numeric_cols(df):
        series = df[metric].dropna()
        if len(series) < 10:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0 or pd.isna(iqr):
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]
        if outliers.empty:
            continue
        median = series.median()
        max_z = float(max(abs((value - median) / iqr) for value in outliers))
        most_extreme = float(outliers.loc[abs(outliers - median).idxmax()]) if len(outliers) else 0.0
        candidates.append(
            InsightCandidate(
                class_="outlier",
                metric=metric,
                dimension=None,
                period=None,
                title=f"{metric} contains {len(outliers)} outlier value(s)",
                finding=(
                    f"{metric} has {len(outliers)} outlier(s) beyond the 1.5x IQR fences "
                    f"({lower:,.2f}, {upper:,.2f}); the most extreme value is {most_extreme:,.2f}, "
                    f"{max_z:.1f} IQRs from the median ({median:,.2f})."
                ),
                evidence={
                    "metric": metric,
                    "n_rows": int(len(series)),
                    "iqr": float(iqr),
                    "lower_fence": round(float(lower), 4),
                    "upper_fence": round(float(upper), 4),
                    "median": round(float(median), 4),
                    "outlier_count": int(len(outliers)),
                    "most_extreme_value": round(most_extreme, 4),
                    "max_iqr_deviation": round(max_z, 3),
                    "method": "1.5x IQR",
                },
                magnitude=_clamp(max_z / 5.0),
            )
        )
    return candidates


def _scan_missingness(df: pd.DataFrame) -> List[InsightCandidate]:
    candidates: List[InsightCandidate] = []
    total_rows = len(df)
    for column in df.columns:
        missing_count = int(df[column].isna().sum())
        if missing_count == 0:
            continue
        missing_pct = missing_count / total_rows * 100 if total_rows else 0.0
        if missing_pct < MISSINGNESS_MIN_PCT:
            continue
        candidates.append(
            InsightCandidate(
                class_="important_missingness",
                metric=column,
                dimension=None,
                period=None,
                title=f"{column} is missing in {missing_pct:.1f}% of rows",
                finding=(
                    f"{column} has {missing_count:,} missing value(s) "
                    f"({missing_pct:.1f}% of {total_rows:,} rows)."
                ),
                evidence={
                    "column": column,
                    "missing_count": missing_count,
                    "missing_pct": round(missing_pct, 2),
                    "total_rows": total_rows,
                },
                magnitude=_clamp(missing_pct / 100.0),
            )
        )
    return candidates


def _scan_segments(df: pd.DataFrame) -> List[InsightCandidate]:
    candidates: List[InsightCandidate] = []
    dimensions = _categorical_cols(df)[:MAX_DIMENSIONS]
    metrics = _numeric_cols(df)[:MAX_METRICS]
    for dimension in dimensions:
        if not metrics:
            break
        try:
            # One grouping pass per dimension instead of one per (dimension,
            # metric) pair: identical group sums, far fewer full scans of the
            # DataFrame at high row counts (measured ~4x faster at 10M rows).
            grouped = df.groupby(dimension, dropna=False)[metrics].sum()
        except Exception:
            continue
        for metric in metrics:
            try:
                series = grouped[metric].sort_values(ascending=False)
                total = float(series.sum())
                # Only the two largest groups are ever read below, so build just
                # those two. Materialising one dict per group was O(groups) Python
                # work: at 10M rows the "Order ID" dimension alone produced 10M
                # dicts, which dominated this scanner and the report payload.
                contributions = [
                    {
                        "group": str(group),
                        "value": float(value),
                        "contribution_pct": (float(value) / total * 100) if total else 0.0,
                    }
                    for group, value in series.head(2).items()
                ]
            except Exception:
                continue
            if not contributions:
                continue
            top = contributions[0]
            second = contributions[1] if len(contributions) > 1 else None
            top_share = float(top["contribution_pct"])
            second_share = float(second["contribution_pct"]) if second else 0.0
            if top_share >= CONCENTRATION_MIN_SHARE:
                candidates.append(
                    InsightCandidate(
                        class_="concentration",
                        metric=metric,
                        dimension=dimension,
                        period=None,
                        title=f"{top['group']} alone holds {top_share:.1f}% of total {metric}",
                        finding=(
                            f"{dimension} is concentrated: {top['group']} accounts for "
                            f"{top_share:.1f}% of total {metric} "
                            f"({round(second_share, 1):.1f}% for the next largest group)."
                        ),
                        evidence={
                            "dimension": dimension,
                            "metric": metric,
                            "top_group": str(top["group"]),
                            "top_share_pct": round(top_share, 2),
                            "second_group": str(second["group"]) if second else None,
                            "second_share_pct": round(second_share, 2),
                            "basis": "total_share",
                        },
                        magnitude=_clamp(top_share / 100.0),
                    )
                )
            gap = top_share - second_share
            if gap >= SEGMENT_MIN_GAP:
                candidates.append(
                    InsightCandidate(
                        class_="segment_difference",
                        metric=metric,
                        dimension=dimension,
                        period=None,
                        title=f"{top['group']} leads {dimension} for {metric} by {gap:.1f} points",
                        finding=(
                            f"Across {dimension}, {top['group']} drives {top_share:.1f}% of {metric} "
                            f"versus {second_share:.1f}% for {second['group'] if second else 'the next group'} "
                            f"({gap:.1f} percentage-point gap)."
                        ),
                        evidence={
                            "dimension": dimension,
                            "metric": metric,
                            "top_group": str(top["group"]),
                            "top_share_pct": round(top_share, 2),
                            "second_group": str(second["group"]) if second else None,
                            "second_share_pct": round(second_share, 2),
                            "gap_pct": round(gap, 2),
                            "basis": "total_share",
                        },
                        magnitude=_clamp(gap / 100.0),
                    )
                )
    return candidates


def _scan_distributions(df: pd.DataFrame) -> List[InsightCandidate]:
    candidates: List[InsightCandidate] = []
    for metric in _numeric_cols(df):
        series = df[metric].dropna()
        if len(series) < 10:
            continue
        skew = float(series.skew())
        if pd.isna(skew) or abs(skew) < SKEW_MIN:
            continue
        candidates.append(
            InsightCandidate(
                class_="unusual_distribution",
                metric=metric,
                dimension=None,
                period=None,
                title=f"{metric} has a {('right' if skew > 0 else 'left')}-skewed distribution",
                finding=(
                    f"{metric} is {('right' if skew > 0 else 'left')}-skewed "
                    f"(skewness = {skew:.2f}, mean = {series.mean():,.2f}, median = {series.median():,.2f})."
                ),
                evidence={
                    "metric": metric,
                    "skewness": round(skew, 4),
                    "mean": round(float(series.mean()), 4),
                    "median": round(float(series.median()), 4),
                    "n_rows": int(len(series)),
                },
                magnitude=_clamp(abs(skew) / 5.0),
            )
        )
    return candidates


def _scan_quality(df: pd.DataFrame, quality_issues: Optional[Sequence[Dict[str, Any]]] = None) -> List[InsightCandidate]:
    try:
        issues = run_quality_checks(df) if quality_issues is None else quality_issues
    except Exception:
        return []
    severity = {"duplicate_rows": 0.5, "duplicate_ids": 0.6, "duplicate_columns": 0.7}
    candidates: List[InsightCandidate] = []
    for issue in issues:
        issue_type = issue.get("type")
        if issue_type not in severity:
            continue
        message = issue.get("message", "")
        candidates.append(
            InsightCandidate(
                class_="data_quality_risk",
                metric=issue_type,
                dimension=None,
                period=None,
                title=f"Data quality risk: {issue_type}",
                finding=f"Data quality risk: {message}",
                evidence={
                    "type": issue_type,
                    "message": message,
                    "details": issue.get("details") or {},
                },
                magnitude=severity[issue_type],
            )
        )
    return candidates


def _statistical_evidence(candidate: InsightCandidate, df: pd.DataFrame) -> float:
    if candidate.class_ == "strong_association":
        return _clamp(1.0 - float(candidate.evidence.get("p_value", 1.0)))
    rows = (
        candidate.evidence.get("rows_analyzed")
        or candidate.evidence.get("n")
        or candidate.evidence.get("n_rows")
        or len(df)
    )
    return _clamp(0.4 + 0.08 * math.log10(max(float(rows), 1.0)), low=0.4, high=0.85)


def _practical_significance(candidate: InsightCandidate) -> float:
    class_ = candidate.class_
    evidence = candidate.evidence
    if class_ in {"kpi_change", "large_movement"}:
        pct = abs(float(evidence.get("change_pct", 0.0)))
        return 0.9 if pct >= 20.0 else 0.6
    if class_ == "strong_association":
        r = float(evidence.get("r_abs", 0.0))
        return 0.9 if r >= 0.7 else 0.6
    if class_ == "important_missingness":
        return 0.8 if float(evidence.get("missing_pct", 0.0)) >= 20.0 else 0.5
    if class_ == "outlier":
        z = float(evidence.get("max_iqr_deviation", 0.0))
        return 0.9 if z >= 6.0 else 0.6
    if class_ == "concentration":
        return 0.8 if float(evidence.get("top_share_pct", 0.0)) >= 60.0 else 0.5
    if class_ == "segment_difference":
        return 0.8 if float(evidence.get("gap_pct", 0.0)) >= 50.0 else 0.5
    if class_ == "unusual_distribution":
        return 0.8 if abs(float(evidence.get("skewness", 0.0))) >= 3.0 else 0.5
    if class_ == "data_quality_risk":
        return 0.7
    return 0.5


def _business_relevance(candidate: InsightCandidate, kpi_words: set) -> float:
    haystack = " ".join((candidate.metric or "", candidate.dimension or "")).lower()
    if candidate.class_ == "data_quality_risk":
        return 0.4
    if any(word in haystack for word in kpi_words):
        return 0.9
    if candidate.dimension in {"Region", "Country", "Segment", "Category", "Market"}:
        return 0.6
    return 0.5


def _data_quality_factor(candidate: InsightCandidate, df: pd.DataFrame) -> float:
    if candidate.class_ == "data_quality_risk":
        return 0.8
    columns = []
    evidence = candidate.evidence
    for key in ("metric", "left", "right", "column"):
        if evidence.get(key):
            columns.append(evidence[key])
    worst = max((_missing_pct(df, column) for column in columns), default=0.0)
    if worst >= 20.0:
        return 0.3
    if worst >= MISSINGNESS_MIN_PCT:
        return 0.6
    return 0.9


def _confidence(magnitude: float, statistical: float, practical: float, quality: float) -> float:
    return _clamp(0.15 + 0.30 * magnitude + 0.30 * statistical + 0.10 * practical + 0.15 * quality)


def _score_candidate(
    candidate: InsightCandidate,
    df: pd.DataFrame,
    kpi_words: set,
    class_count: int,
    weights: Dict[str, float],
) -> None:
    magnitude = _clamp(candidate.magnitude)
    statistical = _statistical_evidence(candidate, df)
    practical = _practical_significance(candidate)
    relevance = _business_relevance(candidate, kpi_words)
    quality = _data_quality_factor(candidate, df)
    novelty = _clamp(1.0 - 0.15 * class_count, low=0.4, high=1.0)
    confidence = _confidence(magnitude, statistical, practical, quality)

    factors = {
        "magnitude": round(magnitude, 3),
        "statistical_evidence": round(statistical, 3),
        "practical_significance": round(practical, 3),
        "business_relevance": round(relevance, 3),
        "data_quality": round(quality, 3),
        "novelty": round(novelty, 3),
        "confidence": round(confidence, 3),
    }
    score = sum(
        weights[key] * factors[key]
        for key in ("magnitude", "statistical_evidence", "practical_significance",
                    "business_relevance", "data_quality", "novelty", "confidence")
    )
    candidate.factors = factors
    candidate.score = score


def discover_insights(
    df: pd.DataFrame,
    business_context: str = "",
    top_k: int = 10,
    weights: Dict[str, float] | None = None,
    quality_issues: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Discover and rank evidence-backed insights across a dataset.

    Every finding is derived from deterministic statistics computed directly
    from the DataFrame; no model-generated observations are surfaced.

    ``quality_issues`` lets callers that already ran :func:`run_quality_checks`
    (e.g. the report pipeline) reuse those results instead of re-running the
    checks; the data-quality finding depends only on the issue list, so the
    output is identical either way.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("discover_insights expects a pandas DataFrame")
    effective_weights = {**RANKING_WEIGHTS, **(weights or {})}
    kpi_words = _kpi_word_set(business_context or "")

    all_candidates: List[InsightCandidate] = []
    for scanner in (
        _scan_movements,
        _scan_associations,
        _scan_outliers,
        _scan_missingness,
        _scan_segments,
        _scan_distributions,
        _scan_quality,
    ):
        try:
            all_candidates.extend(scanner(df, quality_issues) if scanner is _scan_quality else scanner(df))
        except Exception:
            continue

    class_counts: Dict[str, int] = {}
    for candidate in all_candidates:
        _score_candidate(candidate, df, kpi_words, class_counts.get(candidate.class_, 0), effective_weights)
        class_counts[candidate.class_] = class_counts.get(candidate.class_, 0) + 1

    best_by_key: Dict[tuple, InsightCandidate] = {}
    for candidate in sorted(all_candidates, key=lambda c: (-c.score, -c.magnitude, c.class_, c.metric)):
        existing = best_by_key.get(candidate.key)
        if existing is None or candidate.score > existing.score:
            best_by_key[candidate.key] = candidate

    ranked = [
        candidate for candidate in best_by_key.values()
        if candidate.score >= MIN_SCORE
    ]
    ranked.sort(key=lambda c: (-c.score, -c.magnitude, c.class_, c.metric))
    ranked = ranked[:top_k]
    for rank, candidate in enumerate(ranked, start=1):
        candidate.rank = rank
    return [candidate.as_dict() for candidate in ranked]