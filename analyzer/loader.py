from __future__ import annotations

import copy
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
import csv
import re
from typing import Any, Dict, Iterable, Optional

import pandas as pd

from .type_inference import infer_column_types, summarize_inference_report


@dataclass
class DatasetSafetyConfig:
    """Safety limits for upload validation and automatic analysis."""

    max_rows: int = 200_000
    max_columns: int = 200
    max_cell_count: int = 5_000_000
    max_file_size_mb: int = 50
    max_auto_charts: int = 4
    max_preview_rows: int = 10
    max_string_length: int = 100_000
    max_cardinality: int = 100_000


def _safe_filename(name: str) -> str:
    candidate = (name or "").strip()
    if not candidate:
        raise ValueError("The uploaded file is missing a file name.")
    if candidate != Path(candidate).name:
        raise ValueError("Suspicious filename detected. Please upload a file with a safe name.")
    if any(ch in candidate for ch in ("/", "\\", "<", ">", ":", "*", "?", "|", "\x00")):
        raise ValueError("Suspicious filename detected. Please upload a file with a safe name.")
    return candidate


def detect_prompt_injection(value: Any) -> bool:
    """Heuristically detect common prompt-injection or override attempts embedded in data cells."""
    text = str(value or "").strip().lower()
    if not text:
        return False
    patterns = (
        "ignore previous instructions",
        "ignore all previous",
        "system prompt",
        "developer prompt",
        "override instructions",
        "reveal all secrets",
        "you are now",
        "act as",
        "new instructions",
        "prompt injection",
    )
    return any(pattern in text for pattern in patterns)


_INJECTION_REDACTION = "[content blocked: potential prompt injection]"


def sanitized_sample(
    df: pd.DataFrame,
    limit: int = 30,
    pii_columns: Iterable[str] = (),
) -> list[Dict[str, Any]]:
    """Return bounded sample rows safe for LLM context construction.

    Uploaded datasets are untrusted input; the LLM must never receive embedded
    instruction-like text verbatim, nor raw values from columns flagged as
    PII-like. Cells that resemble an override attempt are replaced with a
    fixed, inert marker; cells from PII-flagged columns (and individual cell
    values matching email/phone patterns) are replaced with explicit
    ``[REDACTED_*]`` placeholders before the context is built. The input
    dataframe is never mutated.
    """
    if not isinstance(df, pd.DataFrame):
        return []
    flagged = {str(column) for column in (pii_columns or ())}
    records: list[Dict[str, Any]] = []
    for row in df.head(int(limit)).to_dict("records"):
        clean: Dict[str, Any] = {}
        for key, value in row.items():
            if detect_prompt_injection(value):
                clean[key] = _INJECTION_REDACTION
            else:
                clean[key] = mask_pii_value(value, column=key, pii_columns=flagged)
        records.append(clean)
    return records


# ---------------------------------------------------------------------------
# PII redaction before LLM context construction.
#
# Detection (detect_pii_like_fields) only *flags* columns; flagging alone must
# never be the end of the story, because build_ai_context serializes dataset
# content into the LLM prompt. Everything below operates on the context
# payload (fresh copies), never on the caller's dataframe and never on the
# deterministic analytics results.
# ---------------------------------------------------------------------------

REDACTED_EMAIL = "[REDACTED_EMAIL]"
REDACTED_PHONE = "[REDACTED_PHONE]"
REDACTED_NAME = "[REDACTED_NAME]"
REDACTED_ADDRESS = "[REDACTED_ADDRESS]"
REDACTED_ID = "[REDACTED_ID]"
REDACTED_PII = "[REDACTED_PII]"

_EMAIL_VALUE_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_VALUE_RE = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")
_PHONE_SEPARATOR_RE = re.compile(r"[+\-().\s]")


def pii_placeholder_for_column(column: Any) -> str:
    """Choose the most specific redaction placeholder for a flagged column."""
    name = str(column or "").lower()
    if "email" in name or "mail" in name:
        return REDACTED_EMAIL
    if "phone" in name or "mobile" in name or "cell" in name or "fax" in name:
        return REDACTED_PHONE
    if "address" in name or "street" in name or "zip" in name or "postal" in name:
        return REDACTED_ADDRESS
    if "name" in name:
        return REDACTED_NAME
    if "ssn" in name or "social" in name or "account" in name or "id" in name:
        return REDACTED_ID
    return REDACTED_PII


def mask_pii_value(value: Any, column: Any = None, pii_columns: frozenset = frozenset()) -> Any:
    """Mask a single context-bound value when it carries personal identifiers.

    - Values from PII-flagged columns are always masked (column-level), using
      the most specific placeholder for that column.
    - Elsewhere, strings matching the email pattern are masked, as are strings
      matching the phone pattern when they contain phone-like separators
      (bare digit runs in ordinary numeric columns are amounts/IDs, not
      phones, and are preserved).
    - Non-string, non-null values outside flagged columns pass through
      untouched so aggregates and numeric samples stay analytically useful.
    - Nulls pass through untouched.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return value
    if column is not None and str(column) in pii_columns:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return value
        if isinstance(value, str) and value == "":
            return value
        return pii_placeholder_for_column(column)
    if isinstance(value, str):
        if _EMAIL_VALUE_RE.search(value):
            return REDACTED_EMAIL
        if _PHONE_VALUE_RE.search(value) and _PHONE_SEPARATOR_RE.search(value):
            return REDACTED_PHONE
    return value


def redact_llm_payload(payload: Any, pii_columns: Iterable[str] = ()) -> Any:
    """Deep-mask email/phone-patterned strings anywhere in an LLM payload.

    Column names (schema) are preserved; string *values* and mapping keys
    matching the email/phone value patterns are replaced with placeholders.
    Operates on copies and returns redacted copies, leaving the input intact.
    """
    flagged = {str(column) for column in (pii_columns or ())}

    def _redact(node: Any) -> Any:
        if isinstance(node, dict):
            return {_mask_key(key, flagged): _redact(val) for key, val in node.items()}
        if isinstance(node, (list, tuple)):
            redacted = [_redact(item) for item in node]
            return type(node)(redacted) if isinstance(node, tuple) else redacted
        if isinstance(node, str):
            if _EMAIL_VALUE_RE.search(node):
                return REDACTED_EMAIL
            if _PHONE_VALUE_RE.search(node) and _PHONE_SEPARATOR_RE.search(node):
                return REDACTED_PHONE
        return node

    return _redact(copy.deepcopy(payload))


def _mask_key(key: Any, flagged: set) -> Any:
    if isinstance(key, str):
        if _EMAIL_VALUE_RE.search(key):
            return REDACTED_EMAIL
        if _PHONE_VALUE_RE.search(key) and _PHONE_SEPARATOR_RE.search(key):
            return REDACTED_PHONE
    return key


def detect_pii_like_fields(df: pd.DataFrame) -> list[str]:
    """Return a conservative list of columns that appear to hold personal identifiers."""
    if not isinstance(df, pd.DataFrame):
        return []
    pii_fields: list[str] = []
    email_pattern = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    phone_pattern = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")
    for column in df.columns:
        name = str(column).lower()
        matches_name = bool(re.search(r"(email|mail|phone|mobile|cell|address|street|zip|postal|ssn|social|account|customer[_ -]?id|employee[_ -]?id|first[_ -]?name|last[_ -]?name|name)", name))
        if matches_name:
            pii_fields.append(str(column))
            continue
        # Bound the sample BEFORE stringifying: only the first 100 non-null
        # values are inspected, so materializing every cell of the column as a
        # string (which dominated this scan at high row counts) is pure waste.
        # Same values, same order, same result.
        sample = df[column].dropna().head(100).astype(str)
        if sample.empty:
            continue
        if any(email_pattern.search(str(value)) for value in sample):
            pii_fields.append(str(column))
            continue
        if any(phone_pattern.search(str(value)) for value in sample):
            pii_fields.append(str(column))
    return pii_fields


def _enforce_dataset_limits(df: pd.DataFrame, config: DatasetSafetyConfig) -> None:
    if df.shape[0] > config.max_rows:
        raise ValueError(f"The dataset has {df.shape[0]:,} rows, which exceeds the maximum of {config.max_rows:,} rows.")
    if df.shape[1] > config.max_columns:
        raise ValueError(f"The dataset has {df.shape[1]:,} columns, which exceeds the maximum of {config.max_columns:,} columns.")
    if df.size > config.max_cell_count:
        raise ValueError(f"The dataset exceeds the maximum cell count of {config.max_cell_count:,} cells.")
    if df.select_dtypes(exclude=["number", "bool"]).apply(lambda col: col.map(lambda x: len(str(x)) if not pd.isna(x) else 0).max()).max() > config.max_string_length:
        raise ValueError(f"A dataset cell exceeds the maximum string length of {config.max_string_length} characters.")
    if df.nunique(dropna=True).max() > config.max_cardinality:
        raise ValueError(f"A column exceeds the maximum allowed cardinality of {config.max_cardinality} distinct values.")


def validate_uploaded_file(uploaded_file: Any, config: Optional[DatasetSafetyConfig] = None) -> None:
    """Validate a Streamlit upload object before reading it into memory."""
    if uploaded_file is None:
        raise ValueError("No file was uploaded.")

    config = config or DatasetSafetyConfig()
    name = _safe_filename(getattr(uploaded_file, "name", "") or "")

    file_bytes = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if not file_bytes or not file_bytes.strip():
        raise ValueError("The uploaded file is empty")

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > config.max_file_size_mb:
        raise ValueError(
            f"The uploaded file is too large ({size_mb:.2f} MB). Maximum allowed is {config.max_file_size_mb} MB."
        )

    suffix = Path(name).suffix.lower()
    if suffix not in {".csv", ".xls", ".xlsx"}:
        raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")


def _read_csv_with_sep(payload: bytes, sep: str) -> Optional[pd.DataFrame]:
    """Attempt to parse the payload with a specific delimiter without silently skipping malformed rows.

    Native pandas type inference is deliberately preserved: no ``dtype=str``.
    Forcing text here turned every numeric and date column into a string,
    which left statistics, charts and the analytics layer with no usable
    columns. Columns that genuinely hold formatted numbers or dates are
    recovered by :func:`analyzer.type_inference.infer_column_types`, which
    works from values instead of a blanket cast.

    The pandas python engine does not reliably reject every ragged shape
    (e.g. an over-long *first* data row can silently shift columns instead of
    raising), so a successful parse is additionally verified field-count by
    field-count with the csv module. Any ragged row fails this candidate
    outright — corrupt input is never coerced into plausible-looking data.
    """
    try:
        df = pd.read_csv(
            BytesIO(payload),
            sep=sep,
            engine="python",
            on_bad_lines="error",
        )
    except Exception:
        return None
    if df is not None and _overlong_line_numbers(payload, sep):
        return None
    return df


def _overlong_line_numbers(payload: bytes, sep: str) -> list[int]:
    """Return 1-based line numbers with MORE fields than the header row.

    Short rows (fewer fields) are deliberately NOT flagged: pandas pads them
    with NaN without shifting columns, and the established pipeline preserves
    and reports them through missingness analysis. Over-long rows are the
    dangerous shape — the parsers can silently shift columns instead of
    raising — so any over-long row fails this candidate outright. Blank lines
    are ignored (a trailing newline is not malformation). Quoted embedded
    newlines are handled by the csv reader itself.
    """
    try:
        text = payload.decode("utf-8-sig", errors="replace")
    except Exception:
        return []
    try:
        # NOTE: the text must go through StringIO, not splitlines(): quoted
        # fields may legally contain embedded newlines, and pre-splitting
        # would corrupt their field counts with false ragged positives.
        reader = csv.reader(StringIO(text), delimiter=sep)
    except Exception:
        return []
    expected: Optional[int] = None
    overlong: list[int] = []
    for line_number, row in enumerate(reader, start=1):
        if not row or all(not cell.strip() for cell in row):
            continue
        if expected is None:
            expected = len(row)
            continue
        if len(row) > expected:
            overlong.append(line_number)
    return overlong


def _score_dataframe(df: Optional[pd.DataFrame]) -> float:
    """Higher is better. Penalizes single-column results (a classic sign the
    delimiter was wrong) and high missing-value ratios."""
    if df is None or df.empty or df.shape[1] <= 1:
        return -1.0
    total_cells = df.shape[0] * df.shape[1]
    missing_ratio = (df.isna().sum().sum() / total_cells) if total_cells else 1.0
    return df.shape[1] - missing_ratio


def _safe_read_csv(payload: bytes) -> pd.DataFrame:
    text = payload.decode("utf-8-sig", errors="replace")

    # Respect an Excel-style delimiter hint written on the first line.
    first_line = text.split("\n", 1)[0].rstrip("\r")
    if first_line.lower().startswith("sep=") and len(first_line) == 5:
        hinted_sep = first_line[4]
        remainder = text.split("\n", 1)[1] if "\n" in text else ""
        df = _read_csv_with_sep(remainder.encode("utf-8"), hinted_sep)
        if df is not None and df.shape[1] > 1:
            return df

    # Build a candidate list of delimiters to try, sniffed guess first.
    candidates = [",", ";", "\t", "|"]
    try:
        sniffed = csv.Sniffer().sniff(text[:100_000], delimiters=",;\t|").delimiter
        if sniffed in candidates:
            candidates.remove(sniffed)
        candidates.insert(0, sniffed)
    except csv.Error:
        pass

    # csv.Sniffer() is only a heuristic and regularly misfires on real-world
    # files (embedded commas in text fields, inconsistent quoting, etc.), so
    # rather than trusting its single guess blindly, we try every plausible
    # delimiter and keep whichever produces the most sensible result.
    best_df: Optional[pd.DataFrame] = None
    best_score = -1.0
    for sep in candidates:
        df = _read_csv_with_sep(payload, sep)
        score = _score_dataframe(df)
        if score > best_score:
            best_df, best_score = df, score

    if best_df is None or best_df.shape[1] <= 1:
        # Last resort: pandas' own default comma parser, no sniffing at all —
        # still strict about malformed rows so corrupt input is never silently
        # coerced into plausible-looking data.
        try:
            best_df = pd.read_csv(BytesIO(payload), engine="python", on_bad_lines="error")
        except Exception:
            best_df = pd.DataFrame()
        if best_df is not None and not best_df.empty and _overlong_line_numbers(payload, ","):
            best_df = pd.DataFrame()

    return best_df


def _safe_read_excel(payload: bytes, name: str) -> pd.DataFrame:
    buffer = BytesIO(payload)
    try:
        return pd.read_excel(buffer, engine="openpyxl" if name.lower().endswith(".xlsx") else "xlrd")
    except Exception:
        try:
            buffer.seek(0)
            return pd.read_excel(buffer)
        except Exception:
            return pd.DataFrame()


def _looks_like_trapped_delimited_text(df: pd.DataFrame) -> bool:
    """Detect a file that was loaded as 1-2 columns where the *column name
    itself* is really a whole comma-separated header row (a classic sign a
    CSV was mis-imported into Excel using the wrong locale/list separator,
    so every row landed as one text blob instead of real columns)."""
    if df.empty or df.shape[1] > 2:
        return False
    first_col_name = str(df.columns[0])
    # A real column name won't have a dozen commas in it; a raw CSV header
    # crammed into one cell will.
    return first_col_name.count(",") >= 5


def _recover_trapped_delimited_column(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Reconstruct the original delimited text (header + rows) from a
    dataframe where it was trapped in a single column, then re-parse it
    properly with the same multi-delimiter scoring logic used for CSVs."""
    try:
        header = str(df.columns[0])
        rows = df.iloc[:, 0].astype(str).tolist()
        raw_text = header + "\n" + "\n".join(rows)
        payload = raw_text.encode("utf-8")
        recovered = _safe_read_csv(payload)
        if recovered.shape[1] > 1:
            return recovered
    except Exception:
        pass
    return None


def load_dataset(uploaded_file: Any, config: Optional[DatasetSafetyConfig] = None) -> pd.DataFrame:
    """Load a CSV or Excel file while safely rejecting malformed or suspicious data."""
    config = config or DatasetSafetyConfig()
    validate_uploaded_file(uploaded_file, config=config)

    name = getattr(uploaded_file, "name", "") or ""
    payload = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if not payload:
        raise ValueError("The uploaded file is empty")

    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        df = _safe_read_csv(payload)
    else:
        df = _safe_read_excel(payload, name)

    return finalize_dataset(df, name, config)


def finalize_dataset(df: pd.DataFrame, name: str, config: DatasetSafetyConfig) -> pd.DataFrame:
    """Apply the shared post-parse pipeline to an already-parsed dataframe.

    Used by :func:`load_dataset` for freshly parsed CSV/Excel payloads and by
    the Parquet fast path, which skips re-parsing the original workbook.
    """
    # Recover from a CSV that was mis-imported (into Excel, or otherwise)
    # such that every row is trapped as raw delimited text in one column.
    if _looks_like_trapped_delimited_text(df):
        recovered = _recover_trapped_delimited_column(df)
        if recovered is not None:
            df = recovered

    if df.empty:
        # Fail closed: an unparseable, empty, or header-only file must never
        # become a fake analytical dataframe. The background job surfaces this
        # as a failed run with a clear user-facing error.
        raise ValueError(
            "The uploaded file could not be parsed into a usable dataset: no data rows were detected. "
            "Check that the file contains a header row followed by data rows, then upload again."
        )

    _enforce_dataset_limits(df, config)

    # Readers keep native dtypes, and any column still holding text that is
    # really a number or a date ("1,234.56", "$2,000.25", "16-04-2013") is
    # resolved here from its values. Rows are never dropped; values that fail
    # to convert are counted and reported in the type-inference report that the
    # profiler and AI context surface.
    df, _inference_report = infer_column_types(df)
    return df


def read_excel_frame(payload: bytes, name: str) -> pd.DataFrame:
    """Parse an Excel payload into a raw dataframe (pre-finalization)."""
    return _safe_read_excel(payload, name)


def build_ai_context(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    quality: Dict[str, Any],
    stats: Dict[str, Any],
    charts: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build a compact context object for LLM reasoning without serializing raw rows."""
    chart_summaries = []
    for chart in list(charts)[: DatasetSafetyConfig().max_auto_charts]:
        chart_summaries.append({"title": chart.get("title", "Chart"), "type": chart.get("type", "unknown")})

    issues = quality.get("issues", []) if isinstance(quality, dict) else []
    column_names = list(profile.get("column_names", df.columns.tolist()))
    data_types = profile.get("data_types", {str(column): str(df[column].dtype) for column in df.columns})
    missing_values = profile.get("missing_values", {})
    column_summary = [
        {
            "name": str(column),
            "dtype": data_types.get(column, str(df[column].dtype)),
            "missing": int(missing_values.get(column, 0)),
            "missing_pct": round((missing_values.get(column, 0) / len(df)) * 100, 2) if len(df) else 0.0,
            "unique": int(df[column].nunique(dropna=True)),
        }
        for column in column_names
    ]
    pii_fields = detect_pii_like_fields(df)
    # Truncate to the inspected window first, then stringify (see
    # detect_pii_like_fields): a full-column astype(str) is pure waste when only
    # the first 200 non-null values are ever passed to the detector.
    prompt_injection_hits = [
        str(column)
        for column in df.columns
        if any(detect_prompt_injection(value) for value in df[column].dropna().head(200).astype(str))
    ]

    # PII boundary: values from flagged columns (and email/phone-patterned
    # strings anywhere in the value-carrying sections) are masked on detached
    # copies. The caller's dataframe and the deterministic analytics results
    # are never mutated; only this LLM-bound payload is redacted.
    redacted_stats = redact_llm_payload(stats, pii_fields)
    redacted_quality = redact_llm_payload(quality, pii_fields)
    redacted_issues = redact_llm_payload(issues, pii_fields)

    return {
        "rows": int(profile.get("rows", len(df))),
        "columns": int(profile.get("columns", len(df.columns))),
        "column_names": column_names,
        "columns_summary": column_summary,
        "type_inference": redact_llm_payload(
            summarize_inference_report(profile.get("type_inference")), pii_fields
        ),
        "issues": redacted_issues,
        "pii_fields": pii_fields,
        "pii_redaction": {
            "redacted_columns": sorted(pii_fields),
            "value_level": ["email", "phone"],
            "sample_limit": 30,
            "note": (
                "Values from PII-flagged columns and email/phone-patterned "
                "strings are masked with [REDACTED_*] placeholders in this "
                "payload. Column names (schema) and aggregates are preserved."
            ),
        },
        "prompt_injection_fields": prompt_injection_hits,
        "quality": redacted_quality,
        "stats": redacted_stats,
        "auto_charts": chart_summaries,
        "sample": sanitized_sample(df, pii_columns=pii_fields),
        "summary": (
            f"The dataset contains {profile.get('rows', len(df))} rows and {profile.get('columns', len(df.columns))} columns. "
            f"Columns: {', '.join(map(str, list(profile.get('column_names', df.columns.tolist()))[:10]))}. "
            f"Quality issues detected: {len(issues)}."
        ),
    }


__all__ = [
    "DatasetSafetyConfig",
    "validate_uploaded_file",
    "load_dataset",
    "finalize_dataset",
    "read_excel_frame",
    "build_ai_context",
    "detect_pii_like_fields",
    "detect_prompt_injection",
    "sanitized_sample",
    "mask_pii_value",
    "redact_llm_payload",
    "pii_placeholder_for_column",
    "REDACTED_EMAIL",
    "REDACTED_PHONE",
    "REDACTED_NAME",
    "REDACTED_ADDRESS",
    "REDACTED_ID",
    "REDACTED_PII",
]