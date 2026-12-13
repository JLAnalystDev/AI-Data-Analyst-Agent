"""Value-driven column type inference for object/string columns.

Why this module exists
----------------------
Readers (and the loader) may hand us a column full of text that is really a
number or a date: ``"1,234.56"``, ``"$2,000.25"``, ``"16-04-2013"``. Treating
those as categorical hides them from statistics, charts, and the analytics
layer. Forcing them the other way (a global ``astype(str)``) destroys the types
pandas already inferred. Neither is acceptable, so we infer from the *values*.

Rules (documented thresholds — see ``tests/test_phase0_column_types.py``)
---------------------------------------------------------------------------
1. Only columns that are still object/string dtype are considered. Native
   numeric, boolean, datetime and categorical dtypes are never touched.
2. Numeric is tried first, then datetime. A column never becomes a date just
   because a couple of values look like one.
3. A candidate type is accepted only when at least ``*_threshold`` of the
   non-null values parse. The default is 95% for both numeric and datetime,
   measured on a bounded sample (the first ``sample_size`` non-null values, the
   same head-window convention used elsewhere in the analyzer). Columns below
   the threshold stay categorical — a genuinely mixed column such as
   ``ABC / 123 / DEF`` stays text.
4. Numeric parsing is *format-validated before normalisation*. A value is only
   rewritten (currency symbol and thousands separators removed) when it matches
   the strict numeric pattern below, so ordinary categorical text is never
   mangled and mixed text is never coerced by "stripping characters".
5. Nothing is dropped. Rows are never removed, and the number of values that
   fail to convert is always reported for every accepted column, together with
   a bounded sample of the original text that failed. Callers surface those
   numbers (profile + AI context) so a coerced failure is visible rather than
   silently becoming NaN.
6. Inference is purely value-driven. No column name, no allow/deny list, no
   per-dataset mapping.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# --- Documented high-confidence thresholds ---------------------------------
# A candidate type must be parseable for at least this share of the sampled
# non-null values before the column is converted.
NUMERIC_INFERENCE_THRESHOLD = 0.95
DATETIME_INFERENCE_THRESHOLD = 0.95

# Below this many non-null values there is not enough evidence to infer a type
# (a 2-row sample of "High"/"Low" would be noise), so the column stays text.
MIN_VALUES_FOR_INFERENCE = 3

# Inference cost is bounded by scoring at most this many non-null values.
SAMPLE_SIZE = 1000

# How many original failing values are echoed back in the report.
MAX_REPORTED_FAILURE_VALUES = 10

# ``DataFrame.attrs`` key under which a completed inference run stores its
# report on the frame it produced.
INFERENCE_REPORT_ATTR = "type_inference"

# Currency symbols accepted as a prefix/suffix on an otherwise plain number.
_CURRENCY_SYMBOLS = "$€£¥₱₽₹₩₪₺₫฿₴₦₡"

# Strict numeric shape. Optional sign, optional currency symbol, then either
# plain digits with an optional fractional part, or a correctly grouped integer
# part (1 to 3 digits followed by groups of exactly 3), then an optional
# fractional part. ``A123``, ``1,2,3``, ``Hello, World`` and ``1.234,56`` all
# fail this on purpose — they are ambiguous, so they stay text.
_CURRENCY_CLASS = "[" + re.escape(_CURRENCY_SYMBOLS) + "]"
_SPACE_CURRENCY_CLASS = "[\\s" + re.escape(_CURRENCY_SYMBOLS) + "]"
_NUMBER_RE = re.compile(
    r"^[+-]?"
    + _SPACE_CURRENCY_CLASS
    + r"*(?:\d{1,3}(?:[,\s]\d{3})+|\d+)(?:\.\d+)?"
    + _SPACE_CURRENCY_CLASS
    + r"*$"
)
_CURRENCY_RE = re.compile(_CURRENCY_CLASS)
_GROUPING_RE = re.compile(r"[,\s]")

# Date-candidate shape guard. ``pd.to_datetime(..., format="mixed")`` is very
# willing to read a purely numeric string as a date: "1,2,3" becomes
# 2003-02-01, "1.234,56" becomes 2056-01-01 and "1.2.3" becomes 2003-02-01.
# Those values are ambiguous between a number, a version string and a date, so
# they must stay text. A value only becomes a datetime candidate when it carries
# an unambiguous textual date signal: a "-" "/" ":" separator, an alphabetic
# month name, an ISO-basic run of 6/8 digits, or a dot-separated date that
# begins with a 4-digit year ("2024.01.31", but not "1.2.3").
_DATETIME_CANDIDATE_RE = re.compile(
    r"[-/:]"
    r"|[A-Za-z]"
    r"|^\d{6}$"
    r"|^\d{8}$"
    r"|^\d{4}\.\d{1,2}\.\d{1,2}$"
)

# ``dayfirst=True`` matches the repository's existing datetime convention in
# analyzer/cleaner.py, so inferred dates agree with the manual "Date" override
# the UI already offers. It is unambiguous for ISO (``2024-01-31``) and for any
# value whose first component exceeds 12; it only matters for genuinely
# ambiguous values, where the repository has already chosen day-first.
DATETIME_DAYFIRST = True


def _is_inferable(series: pd.Series) -> bool:
    """True for columns that are still object/string text and could hold a
    hidden number or date. Anything pandas already typed is left alone."""
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return False
    if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        return False
    if pd.api.types.is_datetime64_any_dtype(dtype) or isinstance(dtype, pd.DatetimeTZDtype):
        return False
    if pd.api.types.is_timedelta64_dtype(dtype):
        return False
    return pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)


def _sample_text(series: pd.Series, sample_size: int) -> pd.Series:
    """First ``sample_size`` non-null values as text, index-aligned."""
    return series.dropna().astype(str).head(sample_size)


def _normalise_numeric_text(text: pd.Series) -> pd.Series:
    """Strip currency symbols and thousands separators. Only ever applied to
    values that already matched :data:`_NUMBER_RE`."""
    stripped = text.str.replace(_CURRENCY_RE, "", regex=True)
    return stripped.str.replace(_GROUPING_RE, "", regex=True)


def _numeric_candidate(series: pd.Series, sample_size: int) -> Tuple[pd.Series, float]:
    """Coerce the sampled text to numbers; return (numbers, parse rate)."""
    text = _sample_text(series, sample_size)
    if text.empty:
        return pd.Series(dtype="float64"), 0.0
    eligible = text.str.fullmatch(_NUMBER_RE, na=False)
    cleaned = _normalise_numeric_text(text)
    numbers = pd.to_numeric(cleaned.where(eligible), errors="coerce")
    return numbers, float(numbers.notna().mean())


def _datetime_candidate(series: pd.Series, sample_size: int) -> Tuple[pd.Series, float]:
    """Coerce the sampled text to timestamps; return (parsed, parse rate)."""
    text = _sample_text(series, sample_size)
    if text.empty:
        return pd.Series(dtype="datetime64[ns]"), 0.0
    plausible = text.str.contains(_DATETIME_CANDIDATE_RE, na=False)
    if not plausible.any():
        return pd.Series(dtype="datetime64[ns]"), 0.0
    with warnings.catch_warnings():
        # A column that is *mostly* dates can still make pandas guess wrong for
        # a minority of values; coercion handles that without a warning storm.
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(
            text.where(plausible), errors="coerce", dayfirst=DATETIME_DAYFIRST, format="mixed"
        )
    return parsed, float(parsed.notna().mean())


def _full_numeric(series: pd.Series) -> Tuple[pd.Series, int, int, List[Any]]:
    """Convert the whole column. Returns (numbers, checked, failures, samples)."""
    text = series.astype("string")
    eligible = text.str.fullmatch(_NUMBER_RE, na=False)
    cleaned = _normalise_numeric_text(text.astype(str).where(text.notna(), ""))
    numbers = pd.to_numeric(cleaned.where(eligible), errors="coerce")
    checked = int(series.notna().sum())
    failures = checked - int(numbers.notna().sum())
    return numbers, checked, failures, _failure_samples(series, numbers)


# (dayfirst, fallback) explicit-format pairs mirroring what
# ``pd.to_datetime(format="mixed", dayfirst=True)`` does per value: it tries the
# day-first reading first and falls back to the month-first reading when that
# is invalid (e.g. "2023-12-13" stays Dec 13 while "2023-12-01" becomes Jan 12).
# A pair is only used when every plausible value parses under one of the two
# formats AND the coalesced result matches the mixed parser on a verification
# sample, so output is identical; anything ambiguous stays on the reference
# path.
_DATETIME_FORMAT_PAIRS = [
    ("%Y-%d-%m", "%Y-%m-%d"),
    ("%Y-%d-%m %H:%M:%S", "%Y-%m-%d %H:%M:%S"),
    ("%Y-%d-%m %H:%M", "%Y-%m-%d %H:%M"),
    ("%d/%m/%Y", "%m/%d/%Y"),
    ("%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"),
    ("%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M"),
    ("%d-%m-%Y", "%m-%d-%Y"),
    ("%d.%m.%Y", "%m.%d.%Y"),
    ("%Y/%d/%m", "%Y/%m/%d"),
    ("%d/%m/%y", "%m/%d/%y"),
]

# Probe size for the cheap per-family coverage check, and the number of
# evenly-spaced values cross-checked against the reference parser.
_PROBE_SAMPLE = 5000
_EXACT_VERIFY_SAMPLE = 4000


def _to_datetime(values: pd.Series, fmt: str) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(values, format=fmt, errors="coerce")


def _try_exact_datetime(candidate: pd.Series) -> Optional[pd.Series]:
    """Fast path for columns whose values all fit one date-format family.

    Returns ``None`` unless a (dayfirst, fallback) pair covers every plausible
    value *and* its coalesced output reproduces the ``format="mixed"`` +
    ``dayfirst`` reference on a verification sample (values and dtype).
    Otherwise the mixed parser is used unchanged.
    """
    values = candidate.dropna()
    if values.empty:
        return None
    total = len(values)

    probe_step = max(1, total // _PROBE_SAMPLE)
    probe = values.iloc[::probe_step][:_PROBE_SAMPLE]
    verify_step = max(1, total // _EXACT_VERIFY_SAMPLE)
    verify_pos = list(range(0, total, verify_step))[:_EXACT_VERIFY_SAMPLE]
    verify_values = values.iloc[verify_pos]
    positions = candidate.notna().to_numpy().nonzero()[0]

    for day_fmt, fallback_fmt in _DATETIME_FORMAT_PAIRS:
        probe_day = _to_datetime(probe, day_fmt)
        probe_fb = _to_datetime(probe, fallback_fmt)
        if not bool((probe_day.notna() | probe_fb.notna()).all()):
            continue

        day_full = _to_datetime(values, day_fmt)
        fb_full = _to_datetime(values, fallback_fmt)
        covered = day_full.notna() | fb_full.notna()
        if int(covered.sum()) != total:
            continue
        combined = day_full.where(day_full.notna(), fb_full)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = pd.to_datetime(
                verify_values, errors="coerce", dayfirst=DATETIME_DAYFIRST, format="mixed"
            )
        fast_verify = combined.iloc[verify_pos]
        same_values = bool(
            ((fast_verify == reference) | (fast_verify.isna() & reference.isna())).all()
        )
        if not (same_values and str(fast_verify.dtype) == str(reference.dtype)):
            continue

        result = pd.Series(pd.NaT, index=candidate.index, dtype=combined.dtype)
        result.iloc[positions] = combined.to_numpy()
        return result.astype(reference.dtype)
    return None


def _full_datetime(series: pd.Series) -> Tuple[pd.Series, int, int, List[Any]]:
    """Convert the whole column. Returns (parsed, checked, failures, samples)."""
    text = series.astype("string")
    # The same shape guard as the candidate test: a value pandas would read as a
    # date only by guessing ("1,2,3") is counted as a parse failure and reported
    # instead of being silently reinterpreted.
    plausible = text.str.contains(_DATETIME_CANDIDATE_RE, na=False)
    candidate = text.where(plausible)
    parsed = _try_exact_datetime(candidate)
    if parsed is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(
                candidate, errors="coerce", dayfirst=DATETIME_DAYFIRST, format="mixed"
            )
    checked = int(series.notna().sum())
    failures = checked - int(pd.Series(parsed, index=series.index).notna().sum())
    return parsed, checked, failures, _failure_samples(series, parsed)


def _failure_samples(original: pd.Series, converted: pd.Series, limit: int = MAX_REPORTED_FAILURE_VALUES) -> List[Any]:
    """Bounded list of the original values that did not survive conversion.

    This is what keeps the conversion non-destructive in practice: the value
    cannot stay in a numeric column, but its original text is never lost — it
    is reported so the operator can see exactly what failed.
    """
    succeeded = pd.Series(converted, index=original.index).notna()
    failed_mask = original.notna() & ~succeeded
    if not failed_mask.any():
        return []
    return [str(value) for value in original[failed_mask].head(limit).tolist()]


def _entry(
    inferred_type: str,
    threshold: float,
    checked: int,
    failures: int,
    failed_values: List[Any],
    decision_sample_size: int,
    sample_rate: float,
) -> Dict[str, Any]:
    success_pct = round(100.0 * (checked - failures) / checked, 2) if checked else 0.0
    return {
        "inferred_type": inferred_type,
        "threshold": threshold,
        "values_checked": checked,
        "parse_success_pct": success_pct,
        "parse_failures": failures,
        "failed_values": failed_values,
        "decision_sample_size": decision_sample_size,
        "decision_sample_success_pct": round(sample_rate * 100, 2),
    }


def infer_column_types(
    df: pd.DataFrame,
    *,
    numeric_threshold: float = NUMERIC_INFERENCE_THRESHOLD,
    datetime_threshold: float = DATETIME_INFERENCE_THRESHOLD,
    sample_size: int = SAMPLE_SIZE,
    min_values: int = MIN_VALUES_FOR_INFERENCE,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Return ``(dataframe_with_inferred_dtypes, report)``.

    The input frame is never mutated. Columns that do not clear the threshold
    are returned unchanged, so categorical text, mixed columns and identifiers
    stay exactly as they were.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("infer_column_types expects a pandas DataFrame")

    converted: Dict[str, Dict[str, Any]] = {}
    rejected: Dict[str, Dict[str, Any]] = {}
    updates: Dict[Any, pd.Series] = {}

    for column in df.columns:
        series = df[column]
        if not _is_inferable(series):
            continue

        key = str(column)
        non_null = int(series.notna().sum())
        if non_null < min_values:
            rejected[key] = {
                "inferred_type": "categorical",
                "reason": f"only {non_null} non-null value(s); below the minimum of {min_values}",
            }
            continue

        numbers, numeric_rate = _numeric_candidate(series, sample_size)
        if numeric_rate >= numeric_threshold:
            full_numbers, checked, failures, failed_values = _full_numeric(series)
            updates[column] = full_numbers
            converted[key] = _entry(
                "numeric", numeric_threshold, checked, failures, failed_values, sample_size, numeric_rate
            )
            continue

        dates, datetime_rate = _datetime_candidate(series, sample_size)
        if datetime_rate >= datetime_threshold:
            full_dates, checked, failures, failed_values = _full_datetime(series)
            updates[column] = full_dates
            converted[key] = _entry(
                "datetime", datetime_threshold, checked, failures, failed_values, sample_size, datetime_rate
            )
            continue

        rejected[key] = {
            "inferred_type": "categorical",
            "reason": "below the numeric and datetime confidence thresholds",
            "numeric_success_pct": round(numeric_rate * 100, 2),
            "datetime_success_pct": round(datetime_rate * 100, 2),
        }

    result = df
    if updates:
        result = df.copy()
        for column, new_series in updates.items():
            result[column] = new_series

    report: Dict[str, Any] = {
        "numeric_threshold": numeric_threshold,
        "datetime_threshold": datetime_threshold,
        "sample_size": sample_size,
        "converted": converted,
        "rejected": rejected,
    }
    # Carry the report on the frame (pandas' documented ``attrs`` mechanism) so
    # a later profile/prompt pass can report *this* run's decisions and parse
    # failures instead of re-inferring on the already-converted frame.
    result.attrs[INFERENCE_REPORT_ATTR] = report
    return result, report


def get_carried_inference_report(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Return the report a previous inference run stored on ``df``, if still valid.

    Lets a downstream pass (profiling, AI context) reuse the decisions *and the
    parse-failure counts* of an inference that already ran, instead of scoring
    the already-converted frame again and reporting nothing.

    The report is only trusted while it still matches the frame: every column it
    claims to have converted must still carry the dtype that conversion produced.
    A later manual dtype override therefore falls back to a fresh inference
    instead of surfacing a stale claim.
    """
    attrs = getattr(df, "attrs", None)
    if not isinstance(attrs, dict):
        return None

    report = attrs.get(INFERENCE_REPORT_ATTR)
    if not isinstance(report, dict):
        return None

    converted = report.get("converted")
    if not isinstance(converted, dict):
        return None

    dtypes = df.dtypes
    for name, details in converted.items():
        if name not in dtypes.index or not isinstance(details, dict):
            return None
        dtype = dtypes[name]
        if details.get("inferred_type") == "datetime":
            if not (
                isinstance(dtype, pd.DatetimeTZDtype)
                or pd.api.types.is_datetime64_dtype(dtype)
            ):
                return None
        elif not pd.api.types.is_numeric_dtype(dtype):
            return None

    return report


def summarize_inference_report(report: Optional[Dict[str, Any]], limit: int = 40) -> Dict[str, Any]:
    """Compact, JSON-safe view of an inference report for prompts and UI."""
    if not isinstance(report, dict):
        return {}
    converted = report.get("converted", {}) or {}
    return {
        "numeric_threshold": report.get("numeric_threshold"),
        "datetime_threshold": report.get("datetime_threshold"),
        "converted_count": len(converted),
        "converted": [
            {"column": name, **details}
            for name, details in list(converted.items())[:limit]
        ],
    }


__all__ = [
    "NUMERIC_INFERENCE_THRESHOLD",
    "DATETIME_INFERENCE_THRESHOLD",
    "MIN_VALUES_FOR_INFERENCE",
    "SAMPLE_SIZE",
    "MAX_REPORTED_FAILURE_VALUES",
    "INFERENCE_REPORT_ATTR",
    "infer_column_types",
    "get_carried_inference_report",
    "summarize_inference_report",
]