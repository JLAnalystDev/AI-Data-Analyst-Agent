"""Algorithm A/B micro-benchmark for the Phase 22 segment/movement scans.

Times the OLD per-(dimension, metric) implementation vs the NEW shared-groupby
implementation of the exact computation on the same in-memory DataFrame,
alternating order (A,B,B,A) so per-process drift cannot skew the ratio.

Output: per-variant best-of-each-adjacent-pair seconds and the ratio. Only the
scanner math is timed; everything else (loader, fixture) is identical for both
variants, so the result isolates the optimization itself.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analyzer.insights import _categorical_cols, _numeric_cols  # noqa: E402
from analyzer.trends import detect_trend_periods  # noqa: E402
from benchmarks.datagen import read_csv  # noqa: E402

import gc  # noqa: E402
import pandas as pd  # noqa: E402


def _segments_old(df: pd.DataFrame) -> None:
    dimensions = _categorical_cols(df)[:6]
    metrics = _numeric_cols(df)[:4]
    for dimension in dimensions:
        for metric in metrics:
            grouped = df.groupby(dimension, dropna=False)[metric].sum().sort_values(ascending=False)
            total = float(grouped.sum())
            for group, value in grouped.items():
                _ = (group, float(value), (float(value) / total * 100) if total else 0.0)


def _segments_new(df: pd.DataFrame) -> None:
    dimensions = _categorical_cols(df)[:6]
    metrics = _numeric_cols(df)[:4]
    for dimension in dimensions:
        grouped = df.groupby(dimension, dropna=False)[metrics].sum()
        for metric in metrics:
            series = grouped[metric].sort_values(ascending=False)
            total = float(series.sum())
            for group, value in series.items():
                _ = (group, float(value), (float(value) / total * 100) if total else 0.0)


def _movements_old(df: pd.DataFrame) -> None:
    dc = "Order Date"
    for metric in _numeric_cols(df):
        _ = detect_trend_periods(df, dc, metric)


def _movements_new(df: pd.DataFrame) -> None:
    dc = "Order Date"
    parsed_dates = pd.to_datetime(df[dc], errors="coerce")
    for metric in _numeric_cols(df):
        _ = detect_trend_periods(df, dc, metric, parsed_dates=parsed_dates)


def _seconds(fn, df: pd.DataFrame) -> float:
    gc.collect()
    started = time.perf_counter()
    fn(df)
    return time.perf_counter() - started


def _pair(fn_a, fn_b, df: pd.DataFrame) -> Dict[str, float]:
    a1, b1, b2, a2 = _seconds(fn_a, df), _seconds(fn_b, df), _seconds(fn_b, df), _seconds(fn_a, df)
    return {"order_a_b_b_a": [round(a1, 3), round(b1, 3), round(b2, 3), round(a2, 3)]}


def main(argv: List[str] | None = None) -> None:
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--scale", type=int, default=10_000_000)
    parser.add_argument("--workdir", type=Path, default=Path("benchmarks/work"))
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)

    workdir = args.workdir.resolve()
    csv_path = args.csv or (workdir / f"rows_{args.scale}.csv")
    df = read_csv(csv_path)
    print(f"frame rows={len(df):,} cols={list(df.columns)}")

    segments = _pair(_segments_old, _segments_new, df)
    print("segments A(old) B(new) B(new) A(old):", segments["order_a_b_b_a"])
    a_avg = (segments["order_a_b_b_a"][0] + segments["order_a_b_b_a"][3]) / 2
    b_avg = (segments["order_a_b_b_a"][1] + segments["order_a_b_b_a"][2]) / 2
    print(f"  segments: old avg {a_avg:.2f}s, new avg {b_avg:.2f}s, speedup {a_avg / b_avg:.2f}x, reduction {(a_avg - b_avg) / a_avg * 100:.1f}%")

    movements = _pair(_movements_old, _movements_new, df)
    print("movements A(old) B(new) B(new) A(old):", movements["order_a_b_b_a"])
    a_avg = (movements["order_a_b_b_a"][0] + movements["order_a_b_b_a"][3]) / 2
    b_avg = (movements["order_a_b_b_a"][1] + movements["order_a_b_b_a"][2]) / 2
    print(f"  movements: old avg {a_avg:.2f}s, new avg {b_avg:.2f}s, speedup {a_avg / b_avg:.2f}x, reduction {(a_avg - b_avg) / a_avg * 100:.1f}%")

    (workdir / "phase22_ab_segments.json").write_text(
        __import__("json").dumps({"scale": args.scale, "segments": segments, "movements": movements}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())