from __future__ import annotations

import math
import re
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


_ALLOWED_AGGREGATIONS = {"sum", "mean", "median", "min", "max", "count"}

_TOOL_ARG_SPECS: Dict[str, Dict[str, Any]] = {
    "profile_dataset": {"required": [], "columns": {}},
    "quality_check": {"required": [], "columns": {}},
    "describe_statistics": {"required": [], "columns": {}},
    "aggregate_metric": {"required": ["metric_col"], "columns": {"metric_col": "numeric"}},
    "aggregate_by_category": {
        "required": ["category_col", "value_col"],
        "columns": {"category_col": "categorical", "value_col": "numeric"},
    },
    "time_series_analysis": {
        "required": ["date_col", "value_col"],
        "columns": {"date_col": "date", "value_col": "numeric"},
    },
    "detect_trend_periods": {
        "required": ["date_col", "value_col"],
        "columns": {"date_col": "date", "value_col": "numeric"},
    },
    "contribution_analysis": {
        "required": ["dimension_col", "value_col"],
        "columns": {"dimension_col": "categorical", "value_col": "numeric", "date_col": "date"},
    },
    "missingness_impact": {
        "required": ["column", "metric_col"],
        "columns": {"column": "any", "metric_col": "numeric"},
    },
    "correlation_analysis": {"required": [], "columns": {}},
    "inferential_analysis": {"required": [], "columns": {}},
    "build_visualizations": {"required": [], "columns": {}},
    "anomaly_detection": {"required": [], "columns": {"date_col": "date"}},
    "forecast_analysis": {"required": ["value_col"], "columns": {"date_col": "date", "value_col": "numeric"}},
}


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str = "error"
    field: Optional[str] = None
    step_id: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    issues: List[ValidationIssue] = field(default_factory=list)

    def add(
        self,
        code: str,
        message: str,
        severity: str = "error",
        field: Optional[str] = None,
        step_id: Optional[str] = None,
    ) -> None:
        self.issues.append(ValidationIssue(code, message, severity, field, step_id))

    @property
    def errors(self) -> List[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    def has_errors(self) -> bool:
        return bool(self.errors)

    def extend(self, issues: List[ValidationIssue]) -> None:
        self.issues.extend(issues)

    def as_dicts(self) -> List[Dict[str, Any]]:
        return [issue.as_dict() for issue in self.issues]


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _non_finite_paths(value: Any, prefix: str = "") -> List[str]:
    paths: List[str] = []
    if isinstance(value, float):
        if not math.isfinite(value):
            paths.append(prefix or "value")
    elif isinstance(value, dict):
        for key, item in value.items():
            paths.extend(_non_finite_paths(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            paths.extend(_non_finite_paths(item, f"{prefix}[{index}]"))
    return paths


class ResultValidator:
    """Validate tool arguments before execution and tool results afterwards."""

    def validate_arguments(self, tool: str, df: pd.DataFrame, arguments: Dict[str, Any]) -> ValidationReport:
        report = ValidationReport()
        spec = _TOOL_ARG_SPECS.get(tool, {"required": [], "columns": {}})

        for field_name in spec.get("required", []):
            if not arguments.get(field_name):
                report.add("missing_argument", f"'{field_name}' is required for {tool}.", field=field_name)

        for field_name, kind in spec.get("columns", {}).items():
            column = arguments.get(field_name)
            if not column or column not in df.columns:
                if column:
                    report.add("unknown_column", f"Column '{column}' for '{field_name}' does not exist.", field=field_name)
                continue
            series = df[column]
            if kind == "numeric" and not _is_numeric(series):
                report.add("non_numeric_column", f"Column '{column}' for '{field_name}' must be numeric.", field=field_name)
            elif kind == "categorical":
                if _is_numeric(series):
                    report.add(
                        "non_categorical_column",
                        f"Column '{column}' for '{field_name}' is numeric and may not be a useful grouping.",
                        severity="warning",
                        field=field_name,
                    )
                elif series.nunique(dropna=True) < 2:
                    report.add("insufficient_groups", f"Column '{column}' has fewer than two groups.", severity="warning", field=field_name)
            elif kind == "date":
                self._validate_date(column, series, field_name, report)

        aggregation = arguments.get("aggregation")
        if aggregation and aggregation not in _ALLOWED_AGGREGATIONS:
            report.add("unsupported_aggregation", f"Aggregation '{aggregation}' is not supported.", field="aggregation")

        if tool == "correlation_analysis" and len(df.select_dtypes(include="number").columns) < 2:
            report.add("insufficient_numeric_data", "Correlation requires at least two numeric columns.")

        return report

    @staticmethod
    def _validate_date(column: str, series: pd.Series, field_name: str, report: ValidationReport) -> None:
        if pd.api.types.is_datetime64_any_dtype(series):
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                converted = pd.to_datetime(series, errors="coerce")
        except (TypeError, ValueError):
            converted = pd.Series([pd.NaT] * len(series))
        valid = int(converted.notna().sum())
        if valid == 0:
            report.add("invalid_date_column", f"Column '{column}' for '{field_name}' is not datetime-compatible.", field=field_name)
        elif valid < len(series):
            report.add(
                "partial_invalid_dates",
                f"Column '{column}' for '{field_name}' has {len(series) - valid} unparseable date(s).",
                severity="warning",
                field=field_name,
            )

    def validate_result(self, tool: Optional[str], result: Dict[str, Any], df: Optional[pd.DataFrame] = None) -> ValidationReport:
        report = ValidationReport()
        if result.get("status") != "success":
            return report

        data = result.get("data") or {}
        for path in _non_finite_paths(data):
            report.add("non_finite_output", f"Non-finite numeric output at '{path}'.", field=path)

        if tool in {"time_series_analysis", "detect_trend_periods"}:
            periods = data.get("monthly_totals") if tool == "time_series_analysis" else data.get("periods")
            if len(periods or {}) < 2:
                report.add("insufficient_periods", "Fewer than two periods are available to describe a trend.")

        if tool == "contribution_analysis":
            contributions = data.get("contributions") or []
            if not contributions:
                report.add("missing_evidence", "Contribution analysis returned no groups.")
            elif data.get("basis") == "total_share":
                for item in contributions:
                    pct = item.get("contribution_pct")
                    if pct is not None and (pct < -1e-9 or pct > 100 + 1e-6):
                        report.add("impossible_value", f"A total share of {pct:.1f}% is outside the valid 0-100% range.")
                        break

        if tool == "missingness_impact":
            if not data.get("affected_rows") or not data.get("present_rows"):
                report.add("insufficient_sample", "The comparison needs both affected and present records.")

        if tool == "aggregate_by_category" and not data:
            report.add("missing_evidence", "The grouping returned no results.")

        if tool == "correlation_analysis" and not (data.get("pairs") or []):
            report.add("insufficient_numeric_data", "No numeric pairs were available to correlate.", severity="warning")

        if tool in {"correlation_analysis", "inferential_analysis"} and df is not None and len(df) < 3:
            report.add("small_sample", "Fewer than three rows can make statistical estimates unreliable.", severity="warning")

        return report


class SelfCorrector:
    """Attempt a single safe argument correction for a failed validation."""

    def __init__(self, max_attempts: int = 1) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def correct_arguments(
        self,
        tool: str,
        df: pd.DataFrame,
        arguments: Dict[str, Any],
        report: ValidationReport,
    ) -> Optional[Dict[str, Any]]:
        if self.max_attempts < 1:
            return None
        corrected = dict(arguments or {})
        changed = False
        for issue in report.errors:
            field_name = issue.field
            if issue.code == "unknown_column" and field_name:
                replacement = self._closest_column(df, str(corrected.get(field_name, "")))
                if replacement is not None:
                    corrected[field_name] = replacement
                    changed = True
            elif issue.code == "non_numeric_column" and field_name:
                replacement = self._closest_numeric(df, str(corrected.get(field_name, "")))
                if replacement is not None:
                    corrected[field_name] = replacement
                    changed = True
            elif issue.code == "unsupported_aggregation":
                corrected["aggregation"] = "mean" if "value_col" in corrected else "sum"
                changed = True
        return corrected if changed else None

    @staticmethod
    def _normalise(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    @classmethod
    def _closest_column(cls, df: pd.DataFrame, name: str) -> Optional[str]:
        target = cls._normalise(name)
        if not target:
            return None
        for column in df.columns:
            if cls._normalise(str(column)) == target:
                return column
        target_tokens = set(target.split())
        best: Optional[str] = None
        best_score = 0
        for column in df.columns:
            score = len(target_tokens & set(cls._normalise(str(column)).split()))
            if score > best_score:
                best, best_score = column, score
        return best

    @classmethod
    def _closest_numeric(cls, df: pd.DataFrame, name: str) -> Optional[str]:
        target = set(cls._normalise(name).split())
        best: Optional[str] = None
        best_score = 0
        for column in df.select_dtypes(include="number").columns:
            score = len(target & set(cls._normalise(str(column)).split()))
            if score > best_score:
                best, best_score = column, score
        return best


def detect_contradictions(context: Any) -> List[ValidationIssue]:
    """Flag structured results that cannot both be true."""
    issues: List[ValidationIssue] = []

    periods = context.data("periods")
    contribution = context.data("contribution")
    decline = periods.get("largest_decline") if isinstance(periods, dict) else None
    if decline and contribution.get("basis") == "period_comparison":
        total_change = contribution.get("total_change")
        if total_change is not None and not math.isclose(
            float(total_change), float(decline.get("change", 0.0)), rel_tol=1e-6, abs_tol=1e-6
        ):
            issues.append(
                ValidationIssue(
                    "contradictory_results",
                    "The attributed total change does not reconcile with the detected decline window.",
                    severity="error",
                    step_id="contribution",
                )
            )

    return issues


class ClaimValidator:
    """Validate AI-generated analytical claims against deterministic evidence."""

    def __init__(self, tolerance: float = 0.02) -> None:
        self.tolerance = tolerance

    def validate_claims(
        self,
        claims: List[Dict[str, Any]],
        evidence_ledger: List[Dict[str, Any]],
    ) -> ValidationReport:
        """Validate a list of claims against evidence records.

        Each claim should have: finding (text), and optionally metric, dimension, value.
        Evidence ledger contains records with tool, result, statistics, parameters.
        """
        report = ValidationReport()
        if not claims:
            return report

        for idx, claim in enumerate(claims):
            claim_text = claim.get("finding", "") or claim.get("title", "") or claim.get("claim", "")
            if not claim_text:
                report.add(
                    "empty_claim",
                    f"Claim at index {idx} has no text content.",
                    severity="warning",
                )
                continue

            # Qualitative statements with no quantitative or ranking content
            # (no amounts, percentages, correlations, or ranking language)
            # carry nothing the deterministic evidence can adjudicate, so
            # they are neither verified nor flagged — unless the claim
            # asserts structured metric/dimension facts, which must always
            # resolve to compatible evidence.
            has_fields = any(
                claim.get(key) is not None for key in ("metric", "dimension", "class")
            )
            if not has_fields and not self._has_checkable_content(claim_text):
                continue

            # Try to match claim to evidence
            matched_evidence = self._find_matching_evidence(claim, evidence_ledger)
            if not matched_evidence:
                report.add(
                    "unsupported_claim",
                    f"Claim '{claim_text[:80]}...' cannot be matched to any deterministic evidence.",
                    severity="error",
                    field="finding",
                    step_id=f"claim_{idx}",
                )
                continue

            # Validate correlation claims (r=X.XX format)
            self._validate_correlation_claims(claim_text, matched_evidence, report, idx)

            # Validate percentage claims (X% of pattern)
            self._validate_percentage_claims(claim_text, matched_evidence, report, idx)

            # Validate ranking claims (most/highest/lowest pattern)
            self._validate_ranking_claims(claim_text, matched_evidence, report, idx)

            # Validate remaining numerical claims (dollar amounts, etc.) that weren't caught above
            self._validate_numerical_claims(claim_text, matched_evidence, report, idx)

        return report

    def _find_matching_evidence(
        self,
        claim: Dict[str, Any],
        evidence_ledger: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Find the evidence record that best matches the claim.

        A record is only eligible when it is semantically compatible with the
        claim: it must share metric/dimension/column vocabulary or an explicit
        group reference. A claim must NEVER validate against unrelated
        evidence merely because the ledger is non-empty or shares a generic
        token such as ``%``. When no compatible record exists, ``None`` is
        returned so the claim is reported as unsupported.
        """
        claim_metric = claim.get("metric")
        claim_dimension = claim.get("dimension")
        claim_class = claim.get("class")
        claim_text = (claim.get("finding", "") + " " + claim.get("title", "")).lower()

        has_structured_fields = any([
            claim_metric is not None,
            claim_dimension is not None,
            claim_class is not None,
        ])

        # If claim has structured fields, try structured matching first
        if has_structured_fields:
            for record in evidence_ledger:
                params = record.get("parameters", {})
                evidence_metric = params.get("metric") or params.get("value_col") or params.get("metric_col")
                evidence_dimension = params.get("dimension") or params.get("category_col") or params.get("dimension_col")
                evidence_class = params.get("class") or record.get("tool")
                if evidence_metric is None:
                    evidence_metric = (record.get("result", {}) or {}).get("metric")
                if evidence_dimension is None:
                    evidence_dimension = (record.get("result", {}) or {}).get("dimension")

                # Match by metric and dimension. Records without explicit
                # metric/dimension fields (e.g. single-step ledgers) may still
                # qualify through shared column vocabulary or a named group;
                # otherwise they are skipped so unrelated evidence never
                # satisfies a structured claim.
                if claim_metric and evidence_metric:
                    if claim_metric.lower() != evidence_metric.lower():
                        continue
                elif claim_metric and not evidence_metric:
                    if not (
                        self._record_shares_vocabulary(claim_text, record)
                        or self._mentions_record_group(claim_text, record)
                    ):
                        continue
                if claim_dimension and evidence_dimension:
                    if claim_dimension.lower() != evidence_dimension.lower():
                        continue
                elif claim_dimension and not evidence_dimension:
                    if not (
                        self._record_shares_vocabulary(claim_text, record)
                        or self._mentions_record_group(claim_text, record)
                    ):
                        continue
                if claim_class and evidence_class:
                    if claim_class.lower() != evidence_class.lower():
                        continue
                elif claim_class and not evidence_class:
                    continue

                return record

        # Content-based matching: only semantically compatible records qualify.
        # Correlation claims -> correlation records sharing column vocabulary
        # (or a generic claim validated against every available pair).
        if "correlation" in claim_text or "r=" in claim_text or "r =" in claim_text:
            compatible = [
                record for record in evidence_ledger
                if (record.get("parameters", {}).get("class") or record.get("tool"))
                in ("strong_association", "correlation_analysis", "insight_discovery")
                and self._record_shares_vocabulary(claim_text, record, for_correlation=True)
            ]
            # Also accept plain correlation_analysis tool records (registry shape).
            if not compatible:
                compatible = [
                    record for record in evidence_ledger
                    if record.get("tool") == "correlation_analysis"
                    and self._record_shares_vocabulary(claim_text, record, for_correlation=True)
                ]
            if compatible:
                return self._best_candidate(claim_text, compatible)
            # A generic correlation claim ("correlation is 0.72") that names no
            # columns may still be checked against available pairs; a claim
            # naming columns with no overlap stays unsupported.
            if not self._mentions_known_vocabulary(claim_text, evidence_ledger):
                for record in evidence_ledger:
                    if self._record_has_correlation_pairs(record):
                        return record
            return None

        # Percentage claims -> records that share metric/dimension vocabulary
        # AND carry percentage statistics. Generic "%" overlap is not a match.
        if "%" in claim_text or "percent" in claim_text or "share" in claim_text:
            compatible = [
                record for record in evidence_ledger
                if self._record_has_percentage_fields(record)
                and self._record_shares_vocabulary(claim_text, record)
            ]
            if compatible:
                return self._best_candidate(claim_text, compatible)
            return None

        # Ranking claims -> records with top-group information that share
        # metric vocabulary. The group comparison itself happens in
        # _validate_ranking_claims; matching only selects compatible evidence.
        # Pass 1 prefers records whose top group is actually named in the
        # claim, so a correct claim binds to its own evidence first.
        if self._is_ranking_claim(claim_text):
            ranked = [
                record for record in evidence_ledger
                if self._record_has_ranking_info(record)
            ]
            claim_lower = claim_text.lower()
            for record in ranked:
                top_group = self._evidence_top_group(record)
                if (
                    isinstance(top_group, str)
                    and top_group.lower() in claim_lower
                    and self._record_shares_vocabulary(claim_text, record)
                ):
                    return record
            for record in ranked:
                if self._record_shares_vocabulary(claim_text, record):
                    return record
            # A ranking claim that names one of the ledger's groups (e.g. a
            # single-step answer naming the winning group) is anchored to the
            # record containing that group even without metric vocabulary;
            # the group comparison below still adjudicates correctness.
            for record in ranked:
                groups = [group.lower() for group in self._known_groups(record)]
                if any(group in claim_lower for group in groups):
                    return record
            # A ranking claim that names no metric at all can only be checked
            # when the ledger holds ranking evidence; otherwise unsupported.
            if not self._mentions_known_vocabulary(claim_text, evidence_ledger):
                if ranked:
                    return ranked[0]
            return None

        # Trend/movement claims -> movement records sharing metric vocabulary.
        if "increase" in claim_text or "decrease" in claim_text or "declin" in claim_text or "growth" in claim_text:
            # Try to extract metric from claim text
            claim_metric_from_text = self._metric_keyword_from_text(claim_text)
            if claim_metric_from_text is None:
                claim_metric_from_text = self._ledger_metric_from_text(claim_text, evidence_ledger)

            for record in evidence_ledger:
                evidence_class = record.get("parameters", {}).get("class") or record.get("tool")
                if evidence_class in ("kpi_change", "large_movement", "time_series_analysis", "detect_trend_periods"):
                    # If we extracted a metric, try to match it
                    if claim_metric_from_text:
                        evidence_metric = record.get("result", {}).get("metric")
                        if evidence_metric and evidence_metric.lower() == claim_metric_from_text.lower():
                            return record
                    elif self._record_shares_vocabulary(claim_text, record):
                        return record
            return None

        # Numerical claims ($ amounts) -> records sharing metric vocabulary.
        if "$" in claim_text:
            compatible = [
                record for record in evidence_ledger
                if self._record_shares_vocabulary(claim_text, record)
            ]
            if compatible:
                return self._best_candidate(claim_text, compatible)
            return None

        # If claim has structured fields but no match found, do not fall back to unrelated evidence
        if has_structured_fields:
            return None

        # If no specific match and no structured fields, do not fall back to arbitrary evidence
        # Return None to trigger unsupported_claim error
        return None

    @staticmethod
    def _has_checkable_content(claim_text: str) -> bool:
        """Whether a claim states something evidence can adjudicate.

        Covers dollar amounts, percentages, correlations, and ranking
        statements. Bare integers without units (e.g. "6 rows") are not
        covered by any value validator, so they are treated as
        non-adjudicable rather than flagged (known limitation).
        """
        if "$" in claim_text or "%" in claim_text:
            return True
        lowered = claim_text.lower()
        if "correlation" in lowered or "r=" in lowered or "r =" in lowered:
            return True
        if ClaimValidator._is_ranking_claim(lowered):
            return True
        return False

    # ------------------------------------------------------------------
    # Semantic-compatibility helpers (F2: no unrelated-evidence matching)
    # ------------------------------------------------------------------

    _METRIC_KEYWORDS = {
        "sales": "sales", "revenue": "sales", "turnover": "sales",
        "profit": "profit", "earnings": "profit", "margin": "profit",
        "quantity": "quantity", "units": "quantity", "volume": "quantity",
        "discount": "discount", "markdown": "discount", "rebate": "discount",
        "cost": "cost", "expense": "cost",
        "amount": "amount", "value": "amount",
    }

    _STOPWORDS = frozenset({
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
        "for", "by", "with", "from", "that", "this", "its", "it", "as",
        "has", "have", "had", "than", "then", "also", "most", "least",
        "more", "less", "total", "average", "highest", "lowest", "top",
        "bottom", "between", "over", "last", "quarter", "month", "year",
    })

    @classmethod
    def _metric_keyword_from_text(cls, claim_text: str) -> Optional[str]:
        for keyword, metric in cls._METRIC_KEYWORDS.items():
            if keyword in claim_text:
                return metric
        return None

    @staticmethod
    def _words(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _record_identity_words(self, record: Dict[str, Any]) -> set:
        """Semantic identity of an evidence record: metric, dimension, column
        and parameter names (not generic words, not group labels)."""
        words: set = set()
        params = record.get("parameters", {}) or {}
        result = record.get("result", {}) or {}
        statistics = record.get("statistics", {}) or {}
        for source in (params, result):
            for key in (
                "metric", "value_col", "metric_col", "dimension",
                "dimension_col", "category_col", "column", "date_col",
                "left", "right",
            ):
                value = source.get(key)
                if isinstance(value, str) and value.strip():
                    for token in self._words(value):
                        if len(token) > 2 and token not in self._STOPWORDS:
                            words.add(token)
        columns = record.get("columns", []) or []
        for column in columns:
            if isinstance(column, str):
                for token in self._words(column):
                    if len(token) > 2 and token not in self._STOPWORDS:
                        words.add(token)
        # Keyword-mapped form of the record's own metric (e.g. metric
        # "Sales" also contributes "revenue"/"turnover" style aliases is NOT
        # needed: matching is done on the record side too).
        return words

    def _record_shares_vocabulary(self, claim_text: str, record: Dict[str, Any], for_correlation: bool = False) -> bool:
        claim_words = {w for w in self._words(claim_text) if len(w) > 2 and w not in self._STOPWORDS}
        identity = self._record_identity_words(record)
        if claim_words & identity:
            return True
        if for_correlation:
            # Correlation claims name column pairs; check pair overlap too.
            pairs = self._correlation_pairs(record)
            pair_words: set = set()
            for pair in pairs:
                for side in (pair.get("left"), pair.get("right")):
                    if isinstance(side, str):
                        pair_words.update(
                            w for w in self._words(side) if len(w) > 2 and w not in self._STOPWORDS
                        )
            if claim_words & pair_words:
                return True
        return False

    def _mentions_known_vocabulary(self, claim_text: str, evidence_ledger: List[Dict[str, Any]]) -> bool:
        claim_words = {w for w in self._words(claim_text) if len(w) > 2 and w not in self._STOPWORDS}
        for record in evidence_ledger:
            if claim_words & self._record_identity_words(record):
                return True
            for pair in self._correlation_pairs(record):
                for side in (pair.get("left"), pair.get("right")):
                    if isinstance(side, str) and claim_words & {
                        w for w in self._words(side) if len(w) > 2 and w not in self._STOPWORDS
                    }:
                        return True
        return False

    def _ledger_metric_from_text(self, claim_text: str, evidence_ledger: List[Dict[str, Any]]) -> Optional[str]:
        """Match claim text against metric names actually present in the ledger."""
        claim_words = {w for w in self._words(claim_text) if len(w) > 2 and w not in self._STOPWORDS}
        for record in evidence_ledger:
            for source in (record.get("parameters", {}) or {}, record.get("result", {}) or {}):
                for key in ("metric", "value_col", "metric_col"):
                    value = source.get(key)
                    if isinstance(value, str) and value.strip():
                        metric_words = {
                            w for w in self._words(value) if len(w) > 2 and w not in self._STOPWORDS
                        }
                        if claim_words & metric_words:
                            return value
        return None

    @staticmethod
    def _record_has_percentage_fields(record: Dict[str, Any]) -> bool:
        stats = record.get("statistics", {}) or {}
        result = record.get("result", {}) or {}
        keys = {
            "top_share_pct", "contribution_pct", "change_pct", "missing_pct",
            "gap_pct", "difference_pct", "share_pct", "pct_change",
            "percentage", "contribution",
        }
        if any(key in stats for key in keys):
            return True
        if any(key in result for key in keys):
            return True
        top = stats.get("top_contributor")
        if isinstance(top, dict) and any(key in top for key in keys):
            return True
        return False

    # Non-group result keys: a scalar result envelope must never be mistaken
    # for a group -> value ranking mapping.
    _NON_GROUP_KEYS = frozenset({
        "metric", "dimension", "left", "right", "r", "r_abs", "p_value", "n",
        "method", "direction", "factors", "basis", "change", "change_pct",
        "start", "end", "start_value", "end_value", "value", "aggregation",
        "records_analyzed", "records", "summary",
    })

    @staticmethod
    def _record_has_ranking_info(record: Dict[str, Any]) -> bool:
        stats = record.get("statistics", {}) or {}
        result = record.get("result", {}) or {}
        if isinstance(result.get("top_group"), str):
            return True
        if isinstance(stats.get("top_group"), str):
            return True
        top = stats.get("top_contributor")
        if isinstance(top, dict) and isinstance(top.get("group"), str):
            return True
        if isinstance(result, dict) and result:
            items = list(result.items())[:25]
            # A genuine group -> value mapping: string keys outside the
            # scalar-envelope vocabulary with numeric values.
            if items and all(
                isinstance(key, str)
                and key.lower() not in ClaimValidator._NON_GROUP_KEYS
                and isinstance(value, (int, float))
                for key, value in items
            ):
                return True
        return False

    @staticmethod
    def _is_ranking_claim(claim_text: str) -> bool:
        return bool(re.search(
            r"\b(most|highest|lowest|least|top|bottom|ranking|rank|ranked|"
            r"ranks|leading|leader|largest|smallest|number\s+one|first\s+place)\b"
            r"|#\s*1\b|\brank\s*1\b",
            claim_text,
            re.IGNORECASE,
        ))

    @staticmethod
    def _correlation_pairs(record: Dict[str, Any]) -> List[Dict[str, Any]]:
        stats = record.get("statistics", {}) or {}
        result = record.get("result", {}) or {}
        pairs = list(stats.get("pairs") or []) + list(result.get("pairs") or [])
        if not pairs and result.get("r") is not None:
            pairs = [{
                "left": result.get("left"),
                "right": result.get("right"),
                "r": result.get("r"),
            }]
        if not pairs and stats.get("r") is not None:
            pairs = [{"r": stats.get("r")}]
        top_pair = stats.get("top_pair")
        if not pairs and isinstance(top_pair, dict) and top_pair.get("r") is not None:
            pairs = [top_pair]
        return [p for p in pairs if isinstance(p, dict)]

    def _record_has_correlation_pairs(self, record: Dict[str, Any]) -> bool:
        return bool(self._correlation_pairs(record))

    def _validate_numerical_claims(
        self,
        claim_text: str,
        evidence: Dict[str, Any],
        report: ValidationReport,
        claim_idx: int,
    ) -> None:
        """Validate numerical values mentioned in claim against evidence."""
        import re

        # Extract numbers from claim text (e.g., "$65.45", "24.5%", "0.48")
        dollar_amounts = re.findall(r'\$([\d,]+\.?\d*)', claim_text)
        percentages = re.findall(r'(\d+\.?\d*)%', claim_text)
        decimals = re.findall(r'(?:^|\s)(0\.\d+)(?=\s|$|[.,;])', claim_text)
        integers = re.findall(r'(?:^|\s)(\d{1,3}(?:,\d{3})*)(?:$|\s)', claim_text)

        evidence_stats = evidence.get("statistics", {})
        evidence_result = evidence.get("result", {})

        # Check dollar amounts against evidence values
        for amount_str in dollar_amounts:
            amount = float(amount_str.replace(",", ""))
            if not self._check_value_in_evidence(amount, evidence_stats, evidence_result, "dollar"):
                report.add(
                    "numerical_mismatch",
                    f"Claim contains dollar amount ${amount:,.2f} not supported by evidence.",
                    severity="error",
                    field="finding",
                    step_id=f"claim_{claim_idx}",
                )

        # Check percentages - use the dedicated percentage validator which handles direction
        # Skip percentage validation here to avoid double-reporting

        # Check correlation values (0.xx format)
        for dec_str in decimals:
            val = float(dec_str)
            if 0 <= val <= 1:
                if not self._check_value_in_evidence(val, evidence_stats, evidence_result, "correlation"):
                    report.add(
                        "correlation_mismatch",
                        f"Claim contains correlation value {val:.2f} not supported by evidence.",
                        severity="error",
                        field="finding",
                        step_id=f"claim_{claim_idx}",
                    )

    def _check_value_in_evidence(
        self,
        value: float,
        stats: Dict[str, Any],
        result: Dict[str, Any],
        value_type: str,
    ) -> bool:
        """Check if a value matches any value in evidence within tolerance.
        
        Only matches against semantically relevant fields based on value_type.
        """
        # Define which field names are relevant for each value type
        percentage_fields = {
            "top_share_pct", "contribution_pct", "change_pct", "missing_pct", "gap_pct",
            "difference_pct", "share_pct", "pct_change",
            "pct_negative", "percentage",
        }
        correlation_fields = {"r", "correlation", "pearson_r", "spearman_r", "r_value"}
        dollar_fields = {"value", "sum", "mean", "median", "min", "max", "total", "amount",
                         "profit", "sales", "revenue", "cost", "start_value", "end_value",
                         "top_value", "affected_value", "present_value", "difference",
                         "start", "end", "change"}
        
        def collect_typed_values(obj: Any, prefix: str = "") -> List[tuple]:
            """Collect (field_path, value) pairs from nested structures."""
            pairs = []
            if isinstance(obj, (int, float)) and math.isfinite(obj):
                pairs.append((prefix, float(obj)))
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    new_prefix = f"{prefix}.{k}" if prefix else str(k)
                    pairs.extend(collect_typed_values(v, new_prefix))
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    new_prefix = f"{prefix}[{i}]"
                    pairs.extend(collect_typed_values(v, new_prefix))
            return pairs
        
        # Collect from statistics and result with field names
        all_pairs = []
        all_pairs.extend(collect_typed_values(stats))
        all_pairs.extend(collect_typed_values(result))
        
        # Filter to relevant fields based on value_type
        relevant_values = []
        for field_path, ev in all_pairs:
            field_name = field_path.split(".")[-1].split("[")[0].lower()
            if value_type == "percentage" and field_name in percentage_fields:
                relevant_values.append(ev)
            elif value_type == "correlation" and field_name in correlation_fields:
                relevant_values.append(ev)
            elif value_type == "dollar" and field_name in dollar_fields:
                relevant_values.append(ev)
            elif value_type not in ("percentage", "correlation", "dollar"):
                # For other types, allow any field (backward compatibility)
                relevant_values.append(ev)
        
        for ev in relevant_values:
            if value_type == "percentage":
                if abs(ev - value) <= self.tolerance * 100:
                    return True
                if abs(ev * 100 - value) <= self.tolerance * 100:
                    return True
                if abs(ev / 100 - value) <= self.tolerance:
                    return True
            elif value_type == "correlation":
                if abs(ev - value) <= self.tolerance:
                    return True
            elif value_type == "dollar":
                if abs(ev - value) <= max(self.tolerance * abs(ev), 0.01):
                    return True
            else:
                if abs(ev - value) <= self.tolerance * max(abs(ev), 1.0):
                    return True
        return False

    def _validate_correlation_claims(
        self,
        claim_text: str,
        evidence: Dict[str, Any],
        report: ValidationReport,
        claim_idx: int,
    ) -> None:
        """Validate correlation claims (r=X.XX format)."""
        import re

        corr_match = re.search(r'r\s*[=:=]\s*([-+]?\d*\.?\d+)', claim_text, re.IGNORECASE)
        if not corr_match:
            return

        claimed_r = float(corr_match.group(1))
        # Use the shared pair extraction so every evidence shape is covered
        # (registry pairs, insight-discovery results, ledger statistics).
        pairs = self._correlation_pairs(evidence)

        if not pairs:
            report.add(
                "unsupported_correlation",
                f"Claim states correlation r={claimed_r:.2f} but evidence has no correlation pairs.",
                severity="error",
                field="finding",
                step_id=f"claim_{claim_idx}",
            )
            return

        # When the claim names specific columns, only pairs involving those
        # columns may satisfy it; otherwise an unrelated pair could validate
        # a claim about different variables.
        claim_words = {w for w in self._words(claim_text) if len(w) > 2 and w not in self._STOPWORDS}
        named_pairs = []
        for pair in pairs:
            sides = {
                w
                for side in (pair.get("left"), pair.get("right"))
                if isinstance(side, str)
                for w in self._words(side)
                if len(w) > 2 and w not in self._STOPWORDS
            }
            if claim_words & sides:
                named_pairs.append(pair)
        column_specific = any(
            isinstance(side, str) and claim_words & {
                w for w in self._words(side) if len(w) > 2 and w not in self._STOPWORDS
            }
            for pair in pairs
            for side in (pair.get("left"), pair.get("right"))
        )
        candidates = named_pairs if column_specific else pairs

        # Check if any pair matches
        matched = False
        for pair in candidates:
            actual_r = pair.get("r")
            if actual_r is not None and abs(actual_r - claimed_r) <= self.tolerance:
                matched = True
                break

        if not matched:
            shown = [p.get("r") for p in candidates if p.get("r") is not None]
            report.add(
                "correlation_mismatch",
                f"Claim states correlation r={claimed_r:.2f} but evidence shows different values: {shown}",
                severity="error",
                field="finding",
                step_id=f"claim_{claim_idx}",
            )

    def _validate_percentage_claims(
        self,
        claim_text: str,
        evidence: Dict[str, Any],
        report: ValidationReport,
        claim_idx: int,
    ) -> None:
        """Validate percentage claims against evidence."""
        import re

        # Match every "<number>%" occurrence, including parenthesised deltas
        # such as "(+11.0%)" and phrasings like "rose 25%" or "25% of".
        # Matching to compatible evidence already happened in
        # _find_matching_evidence; here only the value is checked.
        pct_matches = re.findall(r'([+-]?\d+\.?\d*)\s*%', claim_text)

        # Detect direction from claim text
        claim_lower = claim_text.lower()
        is_decrease = any(kw in claim_lower for kw in ["declined", "decreased", "fell", "dropped", "down"])
        is_increase = any(kw in claim_lower for kw in ["increased", "grew", "rose", "up"])
        
        for pct_str in pct_matches:
            pct = float(pct_str)
            evidence_stats = evidence.get("statistics", {})
            evidence_result = evidence.get("result", {})

            # Check common percentage fields in statistics
            matched = False
            for key in ["top_share_pct", "contribution_pct", "change_pct", "missing_pct", "gap_pct",
                        "difference_pct", "share_pct", "pct_change"]:
                if key in evidence_stats:
                    ev_pct = evidence_stats[key]
                    if isinstance(ev_pct, (int, float)):
                        # Signed comparison first (e.g. claim "-9.7%" vs -9.68).
                        if abs(ev_pct - pct) <= self.tolerance * 100:
                            matched = True
                            break
                        # For change_pct, consider direction
                        if key == "change_pct" and (is_decrease or is_increase):
                            if abs(abs(ev_pct) - abs(pct)) <= self.tolerance * 100:
                                matched = True
                                break
                        elif abs(ev_pct - abs(pct)) <= self.tolerance * 100 and pct < 0:
                            # Claim states a negative delta without direction words.
                            matched = True
                            break
            if matched:
                continue

            # Also check result for kpi_change (change_pct) and contribution_analysis (contribution_pct)
            for key in ["change_pct", "contribution_pct", "top_share_pct", "gap_pct",
                        "difference_pct", "share_pct", "pct_change"]:
                if key in evidence_result:
                    ev_pct = evidence_result[key]
                    if isinstance(ev_pct, (int, float)):
                        if abs(ev_pct - pct) <= self.tolerance * 100:
                            matched = True
                            break
                        if key == "change_pct" and (is_decrease or is_increase):
                            if abs(abs(ev_pct) - abs(pct)) <= self.tolerance * 100:
                                matched = True
                                break
                        elif abs(ev_pct - abs(pct)) <= self.tolerance * 100 and pct < 0:
                            matched = True
                            break
            if matched:
                continue

            # A nested top_contributor (ledger statistics shape) may hold the share.
            top = evidence_stats.get("top_contributor")
            if isinstance(top, dict):
                for key in ["contribution_pct", "top_share_pct", "share_pct"]:
                    ev_pct = top.get(key)
                    if isinstance(ev_pct, (int, float)) and abs(ev_pct - pct) <= self.tolerance * 100:
                        matched = True
                        break
            if matched:
                continue

            # If we found a percentage in claim but no matching field in evidence, report mismatch
            report.add(
                "percentage_mismatch",
                f"Claim states {pct:.1f}% but no matching percentage in evidence.",
                severity="error",
                field="finding",
                step_id=f"claim_{claim_idx}",
            )

    def _validate_ranking_claims(
        self,
        claim_text: str,
        evidence: Dict[str, Any],
        report: ValidationReport,
        claim_idx: int,
    ) -> None:
        """Validate ranking claims (e.g., 'X is the most profitable', 'Y is ranked 1')."""
        import re

        # Look for superlative/ranking claims, including "ranked 1" phrasings.
        if not self._is_ranking_claim(claim_text):
            return
        evidence_stats = evidence.get("statistics", {})
        evidence_result = evidence.get("result", {})

        known_groups = self._known_groups(evidence)

        # Identify which known group the claim asserts as top. A claim that
        # names a group other than the evidence top group contradicts the
        # evidence and fails as an error (not a mere warning).
        claim_lower = claim_text.lower()
        claimed_group = next(
            (group for group in known_groups if group.lower() in claim_lower),
            None,
        )

        # Check if evidence has top_group (InsightEngine stores it in result for concentration/segment_difference)
        top_group = self._evidence_top_group(evidence)

        if top_group is None:
            report.add(
                "unsupported_ranking",
                "Claim makes a ranking statement but the matched evidence has no ranking information.",
                severity="error",
                field="finding",
                step_id=f"claim_{claim_idx}",
            )
            return

        if claimed_group is None:
            # The claim asserts a ranking without naming a verifiable group
            # (e.g. "top category profit is $X"). There is no asserted
            # group to compare against the evidence top group, so the
            # ranking itself cannot be adjudicated and is skipped. A claim
            # that names a wrong group is handled above as a mismatch.
            return
        elif claimed_group.lower() != str(top_group).lower():
            report.add(
                "ranking_mismatch",
                f"Claim asserts '{claimed_group}' is ranked first but evidence top group is '{top_group}'.",
                severity="error",
                field="finding",
                step_id=f"claim_{claim_idx}",
            )

    @staticmethod
    def _evidence_top_group(evidence: Dict[str, Any]) -> Optional[str]:
        stats = evidence.get("statistics", {}) or {}
        result = evidence.get("result", {}) or {}
        top_group = result.get("top_group") if isinstance(result, dict) else None
        if top_group is None:
            top_group = stats.get("top_group")
        if top_group is None and isinstance(result, dict) and result:
            ordered = list(result.items())
            if ordered and isinstance(ordered[0][0], str) and isinstance(ordered[0][1], (int, float)):
                top_group = str(ordered[0][0])
        if top_group is None:
            top = stats.get("top_contributor")
            if isinstance(top, dict):
                top_group = top.get("group") or top.get("top_group")
        return top_group if isinstance(top_group, str) else None

    def _mentions_record_group(self, claim_text: str, record: Dict[str, Any]) -> bool:
        """Whether the claim names one of the record's groups."""
        claim_lower = claim_text.lower()
        return any(group.lower() in claim_lower for group in self._known_groups(record))

    def _candidate_score(self, claim_text: str, record: Dict[str, Any]) -> int:
        """Rank compatible evidence: shared vocabulary wins, and a claim that
        names one of the record's groups outranks a keyword-only overlap, so
        the most specific record adjudicates the claim."""
        claim_words = {w for w in self._words(claim_text) if len(w) > 2 and w not in self._STOPWORDS}
        score = len(claim_words & self._record_identity_words(record))
        claim_lower = claim_text.lower()
        if any(group.lower() in claim_lower for group in self._known_groups(record)):
            score += 2
        return score

    def _best_candidate(self, claim_text: str, records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        best: Optional[Dict[str, Any]] = None
        best_score = -1
        for record in records:
            score = self._candidate_score(claim_text, record)
            if score > best_score:
                best, best_score = record, score
        return best

    @staticmethod
    def _known_groups(evidence: Dict[str, Any]) -> List[str]:
        """All group labels an evidence record can adjudicate between."""
        groups: List[str] = []
        stats = evidence.get("statistics", {}) or {}
        result = evidence.get("result", {}) or {}

        def _add(value: Any) -> None:
            if isinstance(value, str) and value.strip() and value not in groups:
                groups.append(value)

        for source in (result, stats):
            _add(source.get("top_group"))
            _add(source.get("second_group"))
        top = stats.get("top_contributor")
        if isinstance(top, dict):
            _add(top.get("group"))
            _add(top.get("top_group"))
        if isinstance(result, dict):
            for key, value in list(result.items())[:25]:
                if isinstance(key, str) and not isinstance(value, dict):
                    _add(key)
        contributions = result.get("contributions")
        if isinstance(contributions, list):
            for item in contributions[:25]:
                if isinstance(item, dict):
                    _add(item.get("group"))
        return groups
