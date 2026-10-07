"""Algorithm A/B micro-benchmark for the Phase 22 AI-context scans.

Times the PRE-optimization ``build_ai_context`` implementation (kept verbatim
below as the "A" variant) against the current one ("B") on the same in-memory
DataFrame, alternating order (A,B,B,A) so per-process drift and machine load
cannot skew the ratio. Both variants must return equal results, which the
script asserts and records, so the timing is only meaningful if the change is
behaviour-preserving.

The pre-optimization variant materialised every cell of every sampled column as
a string (``dropna().astype(str).head(n)``) before truncating to the first
n values; the current variant truncates first and then stringifies, which is
the same n values in the same order for a fraction of the work.

Output: per-variant best-of-each-adjacent-pair seconds, the ratio, and the
equality check, written to ``<workdir>/phase22_ab_context.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from analyzer.loader import (  # noqa: E402
    DatasetSafetyConfig,
    build_ai_context,
    detect_pii_like_fields,
    detect_prompt_injection,
    sanitized_sample,
)
from benchmarks.datagen import read_csv  # noqa: E402

_EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_PATTERN = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")
_PII_NAME_PATTERN = re.compile(
    r"(email|mail|phone|mobile|cell|address|street|zip|postal|ssn|social|account|"
    r"customer[_ -]?id|employee[_ -]?id|first[_ -]?name|last[_ -]?name|name)"
)


def detect_pii_like_fields_before(df: pd.DataFrame) -> List[str]:
    """Verbatim copy of the pre-Phase-22-optimization PII scan."""
    pii_fields: List[str] = []
    for column in df.columns:
        name = str(column).lower()
        if _PII_NAME_PATTERN.search(name):
            pii_fields.append(str(column))
            continue
        sample = df[column].dropna().astype(str).head(100)
        if sample.empty:
            continue
        if any(_EMAIL_PATTERN.search(str(value)) for value in sample):
            pii_fields.append(str(column))
            continue
        if any(_PHONE_PATTERN.search(str(value)) for value in sample):
            pii_fields.append(str(column))
    return pii_fields


def build_ai_context_before(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    quality: Dict[str, Any],
    stats: Dict[str, Any],
    charts: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verbatim copy of the pre-Phase-22-optimization implementation."""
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
    pii_fields = detect_pii_like_fields_before(df)
    prompt_injection_hits = [
        str(column)
        for column in df.columns
        if any(detect_prompt_injection(value) for value in df[column].dropna().astype(str).head(200))
    ]

    return {
        "rows": int(profile.get("rows", len(df))),
        "columns": int(profile.get("columns", len(df.columns))),
        "column_names": column_names,
        "columns_summary": column_summary,
        "issues": issues,
        "pii_fields": pii_fields,
        "prompt_injection_fields": prompt_injection_hits,
        "quality": quality,
        "stats": stats,
        "auto_charts": chart_summaries,
        "sample": sanitized_sample(df),
        "summary": (
            f"The dataset contains {profile.get('rows', len(df))} rows and {profile.get('columns', len(df.columns))} columns. "
            f"Columns: {', '.join(map(str, list(profile.get('column_names', df.columns.tolist()))[:10]))}. "
            f"Quality issues detected: {len(issues)}."
        ),
    }


def detect_pii_like_fields_now(df: pd.DataFrame) -> List[str]:
    """Current production PII scan, timed separately from the context build."""
    return detect_pii_like_fields(df)


def _seconds(fn, *args) -> float:
    gc.collect()
    started = time.perf_counter()
    fn(*args)
    return time.perf_counter() - started


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A/B for the AI-context build stage")
    parser.add_argument("--scale", type=int, default=1_000_000)
    parser.add_argument("--workdir", type=Path, default=Path("benchmarks/work"))
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)

    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    csv_path = args.csv or (workdir / f"rows_{args.scale}.csv")

    started = time.perf_counter()
    df = read_csv(csv_path)
    print(f"frame rows={len(df):,} load={time.perf_counter() - started:.1f}s", flush=True)

    from analyzer.profiler import profile_dataset
    from analyzer.quality import run_quality_checks
    from analyzer.statistics import describe_numeric_columns, profit_metrics
    from analyzer.visualization import build_visualizations

    profile = profile_dataset(df)
    issues = run_quality_checks(df)
    stats = {**describe_numeric_columns(df), **profit_metrics(df)}
    charts = build_visualizations(df)
    args_tuple = (df, profile, {"issues": issues}, stats, charts)

    before_result = build_ai_context_before(*args_tuple)
    after_result = build_ai_context(*args_tuple)
    identical = before_result == after_result
    print(f"outputs identical: {identical}", flush=True)
    if not identical:
        differing = [k for k in before_result if before_result[k] != after_result.get(k)]
        print(f"  differing keys: {differing}", flush=True)

    a1 = _seconds(build_ai_context_before, *args_tuple)
    b1 = _seconds(build_ai_context, *args_tuple)
    b2 = _seconds(build_ai_context, *args_tuple)
    a2 = _seconds(build_ai_context_before, *args_tuple)
    a_avg = (a1 + a2) / 2
    b_avg = (b1 + b2) / 2
    print(f"context A(before) B(after) B(after) A(before): {[round(x, 3) for x in (a1, b1, b2, a2)]}", flush=True)
    print(
        f"  build_ai_context: before avg {a_avg:.2f}s, after avg {b_avg:.2f}s, "
        f"speedup {a_avg / b_avg:.2f}x, reduction {(a_avg - b_avg) / a_avg * 100:.1f}%",
        flush=True,
    )

    p_a1 = _seconds(detect_pii_like_fields_before, df)
    p_b1 = _seconds(detect_pii_like_fields_now, df)
    p_b2 = _seconds(detect_pii_like_fields_now, df)
    p_a2 = _seconds(detect_pii_like_fields_before, df)
    p_a_avg = (p_a1 + p_a2) / 2
    p_b_avg = (p_b1 + p_b2) / 2
    print(f"  pii scan only: before avg {p_a_avg:.2f}s, after avg {p_b_avg:.2f}s, speedup {p_a_avg / p_b_avg:.2f}x", flush=True)

    payload = {
        "scale": args.scale,
        "csv": str(csv_path),
        "outputs_identical": identical,
        "context": {"order_a_b_b_a": [round(x, 3) for x in (a1, b1, b2, a2)]},
        "pii_scan": {"order_a_b_b_a": [round(x, 3) for x in (p_a1, p_b1, p_b2, p_a2)]},
    }
    out_path = workdir / "phase22_ab_context.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Written to {out_path}", flush=True)
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
