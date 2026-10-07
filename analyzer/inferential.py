from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

try:  # Keep import-time module loading usable so the engine can report an actionable error.
    from scipy import stats
except ImportError:  # pragma: no cover - exercised by dependency-behavior tests.
    stats = None


class StatisticalDependencyError(ImportError):
    """Raised when inferential analysis cannot use its required SciPy dependency."""


def _require_scipy() -> Any:
    if stats is None:
        raise StatisticalDependencyError(
            "SciPy is required for inferential statistical analysis. "
            "Install project dependencies with: pip install -r requirements.txt"
        )
    return stats


def _validated_group(
    df: pd.DataFrame,
    numeric_col: str,
    group_col: str,
    group_value: Any,
    test_name: str,
) -> pd.Series:
    if numeric_col not in df.columns or group_col not in df.columns:
        raise ValueError("The chosen numeric and grouping columns must exist in the DataFrame.")
    if not pd.api.types.is_numeric_dtype(df[numeric_col]):
        raise ValueError(f"{test_name} requires a numeric metric column: {numeric_col}.")
    values = df.loc[df[group_col] == group_value, numeric_col].dropna()
    if len(values) < 2:
        raise ValueError(f"{test_name} requires at least two valid numeric observations per group.")
    return values.astype(float)


def _cohens_d(group_a: Sequence[float], group_b: Sequence[float]) -> float:
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    if a.size == 0 or b.size == 0:
        return 0.0
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    var_a = float(a.var(ddof=1)) if a.size > 1 else 0.0
    var_b = float(b.var(ddof=1)) if b.size > 1 else 0.0
    pooled = math.sqrt(((a.size - 1) * var_a + (b.size - 1) * var_b) / (a.size + b.size - 2))
    if pooled == 0:
        return 0.0
    return float((mean_a - mean_b) / pooled)


def _practical_significance(effect_size: float, measure: str = "standardized") -> str:
    magnitude = abs(effect_size)
    if measure == "correlation":
        thresholds = ((0.1, "negligible"), (0.3, "small"), (0.5, "moderate"))
    else:
        thresholds = ((0.2, "negligible"), (0.5, "small"), (0.8, "moderate"))
    for threshold, label in thresholds:
        if magnitude < threshold:
            return label
    return "large"


def _welch_confidence_interval(left: pd.Series, right: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    scipy_stats = _require_scipy()
    difference = float(left.mean() - right.mean())
    variance_a = float(left.var(ddof=1)) / len(left)
    variance_b = float(right.var(ddof=1)) / len(right)
    standard_error = math.sqrt(variance_a + variance_b)
    if standard_error == 0:
        return difference, difference
    degrees_of_freedom = (variance_a + variance_b) ** 2 / (
        variance_a**2 / (len(left) - 1) + variance_b**2 / (len(right) - 1)
    )
    critical = float(scipy_stats.t.ppf((1 + confidence) / 2, degrees_of_freedom))
    margin = critical * standard_error
    return difference - margin, difference + margin


def _normality_summary(groups: Dict[str, pd.Series]) -> Dict[str, Any]:
    scipy_stats = _require_scipy()
    summary: Dict[str, Any] = {}
    for name, values in groups.items():
        if len(values) < 3:
            summary[name] = {"tested": False, "reason": "At least three observations are required."}
            continue
        sample = values if len(values) <= 5_000 else values.sample(5_000, random_state=0)
        statistic, p_value = scipy_stats.shapiro(sample)
        summary[name] = {"tested": True, "statistic": float(statistic), "p_value": float(p_value), "approximately_normal": bool(p_value >= 0.05)}
    return summary


def independent_t_test(
    df: pd.DataFrame,
    numeric_col: str,
    group_col: str,
    group_a: Any,
    group_b: Any,
) -> Dict[str, Any]:
    """Compare a numeric metric across two groups and summarize significance."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("independent_t_test expects a pandas DataFrame")
    scipy_stats = _require_scipy()
    left = _validated_group(df, numeric_col, group_col, group_a, "Welch's t-test")
    right = _validated_group(df, numeric_col, group_col, group_b, "Welch's t-test")
    if left.nunique() == 1 and right.nunique() == 1 and left.iloc[0] == right.iloc[0]:
        raise ValueError("Welch's t-test is undefined when both groups have the same constant value.")

    result = scipy_stats.ttest_ind(left, right, equal_var=False)
    t_stat = float(result.statistic)
    p_value = float(result.pvalue)
    degrees_of_freedom = float(result.df) if hasattr(result, "df") else float("nan")

    effect_size = _cohens_d(left.tolist(), right.tolist())
    significant = p_value < 0.05
    mean_difference = float(left.mean() - right.mean())
    confidence_interval = _welch_confidence_interval(left, right)
    assumptions = {"normality": _normality_summary({str(group_a): left, str(group_b): right}), "equal_variance_required": False}
    interpretation = (
        f"The difference between {group_a} and {group_b} is statistically significant (p={p_value:.4f}) and the effect size is {effect_size:.3f}."
        if significant
        else f"The difference between {group_a} and {group_b} is not statistically significant (p={p_value:.4f}); the observed variation may be due to normal sampling noise."
    )
    return {
        "statistic": t_stat,
        "p_value": float(p_value),
        "degrees_of_freedom": degrees_of_freedom,
        "method": "Welch's independent t-test",
        "significant": bool(significant),
        "effect_size": float(effect_size),
        "practical_significance": _practical_significance(effect_size),
        "mean_difference": mean_difference,
        "confidence_interval": confidence_interval,
        "sample_sizes": {str(group_a): int(len(left)), str(group_b): int(len(right))},
        "assumptions": assumptions,
        "limitations": ["Observational group differences do not establish causation.", "Welch's test does not require equal variances."],
        "interpretation": interpretation,
    }


def chi_square_test(df: pd.DataFrame, cat_col_a: str, cat_col_b: str) -> Dict[str, Any]:
    """Evaluate whether two categorical variables are associated."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("chi_square_test expects a pandas DataFrame")
    if cat_col_a not in df.columns or cat_col_b not in df.columns:
        raise ValueError("The categorical columns must exist in the DataFrame.")

    contingency = pd.crosstab(df[cat_col_a], df[cat_col_b])
    if contingency.empty or contingency.shape[0] == 1 or contingency.shape[1] == 1:
        return {"chi_square": 0.0, "p_value": 1.0, "significant": False, "interpretation": "The categories do not produce a meaningful contingency table for a chi-square test."}

    scipy_stats = _require_scipy()
    chi_square, p_value, _, _ = scipy_stats.chi2_contingency(contingency)
    expected = scipy_stats.contingency.expected_freq(contingency)
    expected_count_warning = bool((expected < 5).mean() > 0.2)
    denominator = contingency.to_numpy().sum() * min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = math.sqrt(float(chi_square) / denominator) if denominator else 0.0

    significant = p_value < 0.05
    interpretation = (
        f"There is a statistically significant association between {cat_col_a} and {cat_col_b} (p={p_value:.4f})."
        if significant
        else f"No statistically significant relationship was found between {cat_col_a} and {cat_col_b} (p={p_value:.4f})."
    )
    return {
        "chi_square": float(chi_square),
        "p_value": float(p_value),
        "significant": bool(significant),
        "cramers_v": float(cramers_v),
        "practical_significance": _practical_significance(cramers_v, measure="correlation"),
        "expected_count_warning": expected_count_warning,
        "sample_size": int(contingency.to_numpy().sum()),
        "limitations": ["Association is not causation."] + (["More than 20% of expected cell counts are below 5; interpret the chi-square approximation cautiously."] if expected_count_warning else []),
        "interpretation": interpretation,
    }


def one_way_anova(df: pd.DataFrame, numeric_col: str, group_col: str) -> Dict[str, Any]:
    """Compare a numeric variable across more than two groups."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("one_way_anova expects a pandas DataFrame")
    scipy_stats = _require_scipy()
    if numeric_col not in df.columns or group_col not in df.columns:
        raise ValueError("The numeric and grouping columns must exist in the DataFrame.")
    if not pd.api.types.is_numeric_dtype(df[numeric_col]):
        raise ValueError(f"ANOVA requires a numeric metric column: {numeric_col}.")

    groups = [group.dropna().astype(float) for _, group in df.groupby(group_col, dropna=True)[numeric_col]]
    groups = [group for group in groups if not group.empty]
    if len(groups) < 2:
        raise ValueError("ANOVA requires at least two groups with sufficient numeric observations.")
    if any(len(group) < 2 for group in groups):
        raise ValueError("ANOVA requires at least two valid numeric observations per group.")
    if all(group.nunique() == 1 for group in groups) and len({group.iloc[0] for group in groups}) == 1:
        raise ValueError("ANOVA is undefined when every group has the same constant value.")

    result = scipy_stats.f_oneway(*groups)
    f_statistic = float(result.statistic)
    p_value = float(result.pvalue)

    significant = p_value < 0.05
    grand_mean = float(pd.concat(groups, ignore_index=True).mean())
    group_sizes = [len(group) for group in groups]
    group_means = [float(group.mean()) for group in groups]
    ss_between = sum(size * (mean - grand_mean) ** 2 for size, mean in zip(group_sizes, group_means))
    all_values = pd.concat(groups, ignore_index=True)
    ss_total = float(((all_values - grand_mean) ** 2).sum())
    ss_within = max(0.0, ss_total - ss_between)
    mean_square_within = ss_within / max(1, len(all_values) - len(groups))
    eta_squared = ss_between / ss_total if ss_total else 0.0
    omega_squared = (ss_between - (len(groups) - 1) * mean_square_within) / (ss_total + mean_square_within) if (ss_total + mean_square_within) else 0.0
    assumptions = {"normality": _normality_summary({str(index): group for index, group in enumerate(groups)}), "equal_variance": None}
    if len(groups) >= 2 and all(group.nunique() > 1 for group in groups):
        levene_statistic, levene_p = scipy_stats.levene(*groups, center="median")
        assumptions["equal_variance"] = {"statistic": float(levene_statistic), "p_value": float(levene_p), "approximately_equal": bool(levene_p >= 0.05)}
    interpretation = (
        f"The metric differs significantly across groups (F={f_statistic:.4f}, p={p_value:.4f})."
        if significant
        else f"No statistically significant difference was found across groups (F={f_statistic:.4f}, p={p_value:.4f})."
    )
    return {
        "f_statistic": float(f_statistic), "p_value": float(p_value), "significant": bool(significant), "method": "One-way ANOVA",
        "eta_squared": float(max(0.0, min(1.0, eta_squared))), "omega_squared": float(max(0.0, min(1.0, omega_squared))),
        "practical_significance": _practical_significance(math.sqrt(max(0.0, eta_squared))),
        "sample_sizes": {str(index): size for index, size in enumerate(group_sizes)}, "assumptions": assumptions,
        "limitations": ["A significant omnibus ANOVA does not identify which groups differ; use post-hoc comparisons.", "Observational group differences do not establish causation."],
        "interpretation": interpretation,
    }


def correlation_significance(df: pd.DataFrame, numeric_cols: Sequence[str] | None = None, method: str = "pearson") -> Dict[str, Any]:
    """Test whether the correlation in a numeric frame is statistically significant."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("correlation_significance expects a pandas DataFrame")
    scipy_stats = _require_scipy()
    method = method.lower()
    if method not in {"pearson", "spearman"}:
        raise ValueError("Correlation method must be pearson or spearman.")
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_cols is not None:
        numeric_df = numeric_df[list(numeric_cols)]
    if numeric_df.empty:
        return {"n": 0, "correlations": {}, "significant": False, "method": method, "interpretation": "No numeric columns available for correlation significance testing."}

    if numeric_df.shape[1] == 1:
        series = numeric_df.iloc[:, 0].dropna()
        return {"n": int(series.shape[0]), "correlations": {numeric_df.columns[0]: {numeric_df.columns[0]: {"r": 1.0, "p_value": 1.0, "significant": False}}}, "significant": False, "method": method, "interpretation": "With a single numeric column, the correlation is trivially 1.0 and no inferential relationship is tested."}

    corr = numeric_df.corr()
    significance: Dict[str, Dict[str, Any]] = {}
    sample_size = len(numeric_df.dropna())
    pairwise_sample_sizes: Dict[str, Dict[str, int]] = {column: {} for column in corr.columns}
    raw_p_values: List[tuple[str, str, float]] = []
    for col in corr.columns:
        significance[col] = {}
        for other, value in corr[col].items():
            if col == other:
                significance[col][other] = {"r": float(value), "p_value": 1.0, "significant": False}
                continue
            if pd.isna(value):
                significance[col][other] = {"r": None, "p_value": 1.0, "significant": False}
                continue
            pair = numeric_df[[col, other]].dropna()
            if len(pair) < 3:
                raise ValueError("Correlation significance requires at least three complete observations.")
            correlation_result = scipy_stats.pearsonr(pair[col], pair[other]) if method == "pearson" else scipy_stats.spearmanr(pair[col], pair[other])
            value = float(correlation_result.statistic)
            p_value = float(correlation_result.pvalue)
            pairwise_sample_sizes[col][other] = int(len(pair))
            pairwise_sample_sizes[other][col] = int(len(pair))
            raw_p_values.append((col, other, p_value))
            significance[col][other] = {
                "r": float(value),
                "p_value": float(p_value),
                "raw_p_value": float(p_value),
                "significant": p_value < 0.05,
            }

    comparisons = len(raw_p_values) // 2
    for left, right, raw_p_value in raw_p_values:
        adjusted = min(1.0, raw_p_value * comparisons)
        significance[left][right]["p_value"] = adjusted
        significance[left][right]["significant"] = adjusted < 0.05
        significance[right][left] = dict(significance[left][right])
    significant = any(entry["significant"] for row in significance.values() for entry in row.values() if isinstance(entry, dict))
    return {
        "n": sample_size, "correlations": significance, "significant": bool(significant), "method": method,
        "pairwise_sample_sizes": pairwise_sample_sizes, "multiple_testing": {"method": "Bonferroni", "comparisons": comparisons},
        "limitations": ["Correlation describes association and does not establish causation.", "Pairwise missing values are excluded per variable pair."],
        "interpretation": f"Correlation significance is evaluated with SciPy's {method.title()} correlation test and Bonferroni-adjusted p-values.",
    }


def discover_statistical_opportunities(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Auto-detect the next-best statistical tests to run on a dataset and explain them in business language."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("discover_statistical_opportunities expects a pandas DataFrame")

    from .statistics import identify_id_like_columns

    findings: List[Dict[str, Any]] = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    id_like = set(identify_id_like_columns(df))
    n_rows = len(df)
    categorical_cols = [
        col
        for col in df.columns
        if col not in numeric_cols and not pd.api.types.is_datetime64_any_dtype(df[col])
    ]
    # Identifier-like or near-unique string columns (e.g. "Order ID") are not
    # meaningful grouping dimensions: every group would hold ~1 row, so the
    # resulting test is undefined. Early-missing amounts once discovered this.
    categorical_cols = [
        col
        for col in categorical_cols
        if col not in id_like
        and 1 < int(df[col].nunique(dropna=True)) <= max(2, int(0.5 * n_rows))
    ]

    for group_col in categorical_cols:
        unique_values = sorted(df[group_col].dropna().unique().tolist())
        if len(unique_values) == 2:
            for numeric_col in numeric_cols[: min(2, len(numeric_cols))]:
                test = independent_t_test(df, numeric_col, group_col, unique_values[0], unique_values[1])
                if test["significant"]:
                    findings.append({
                        "test": f"Independent t-test: {numeric_col} by {group_col}",
                        "columns": [numeric_col, group_col],
                        "p_value": test["p_value"],
                        "interpretation": f"The difference in {numeric_col} between {unique_values[0]} and {unique_values[1]} is statistically significant (p < 0.05). {test['interpretation']}",
                    })
        elif len(unique_values) > 2:
            for numeric_col in numeric_cols[: min(2, len(numeric_cols))]:
                anova = one_way_anova(df, numeric_col, group_col)
                if anova["significant"]:
                    findings.append({
                        "test": f"ANOVA: {numeric_col} by {group_col}",
                        "columns": [numeric_col, group_col],
                        "p_value": anova["p_value"],
                        "interpretation": f"The difference in {numeric_col} across {group_col} groups is statistically significant (p < 0.05). {anova['interpretation']}",
                    })

    for left in categorical_cols:
        for right in categorical_cols:
            if left >= right:
                continue
            chi = chi_square_test(df, left, right)
            if chi["significant"]:
                findings.append({
                    "test": f"Chi-square: {left} vs {right}",
                    "columns": [left, right],
                    "p_value": chi["p_value"],
                    "interpretation": f"The relationship between {left} and {right} is statistically significant (p < 0.05). {chi['interpretation']}",
                })

    if not findings:
        if numeric_cols and len(numeric_cols) >= 2:
            corr = correlation_significance(df[numeric_cols])
            findings.append({
                "test": "Correlation significance",
                "columns": numeric_cols[:2],
                "p_value": 0.05,
                "interpretation": f"No strong significance threshold was crossed in the automatic discovery pass, but the relationship between {numeric_cols[0]} and {numeric_cols[1]} should be reviewed for business relevance. {corr['interpretation']}",
            })
        else:
            findings.append({
                "test": "No inferential tests triggered",
                "columns": list(df.columns[:2]),
                "p_value": 1.0,
                "interpretation": "The dataset does not contain enough structure for automatic inferential testing. Collect more rows or additional categorical variables for deeper analysis.",
            })

    return findings
